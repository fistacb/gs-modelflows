"""Test-driven skin weight refinement (基本動作確認セットのポーズでウェイトを詰め直す).

Uses the per-frame bone transforms dumped by `render_basic_motion_set.py`
(`qa/basic_motion_poses.npz`) as a pose set, finds the splats whose local kNN edges tear
(stretch) or collapse in those poses, and re-optimizes only those splats' weights so the edge
lengths are kept across all the selected poses.

  minimize  sum_{poses, edges} huber(log(|e_posed| / |e_rest|))^2           (edge length kept)
          + lam_fid  * sum_i |w_i - w0_i|^2                                     (stay near the procedural weights)
          + lam_smooth * sum_{edges} |w_i - w_j|^2                              (spatially smooth)
  s.t.      w_i on the simplex over a few candidate bones (own + neighbours' bones), <= 4 kept at the end

The posed position is linear blend skinning (an approximation of DQS used only for the gradient);
the accept / reject check uses the real DQS on the selected poses. The rigid cranium (head ~ 1.0)
is never touched, and neither are accessories given by `--lock-labels` (from rigidify_accessories.py);
for those the result is also rejected if the tears on edges touching any one accessory increase.
Numbers only -- no visual judgement.

Inputs : frames/qa_suite_<asset>_anim/{body_base.ply, body_skin.bin}, qa/basic_motion_poses.npz
Outputs: frames/qa_suite_<asset>_anim/body_skin_refined.bin   (same layout as body_skin.bin)
         frames/qa_suite_<asset>_anim/skin_weights_refined.npz (dense W in body_base.ply order)
         qa/skin_refine_report.json
Then:    render_basic_motion_set.py --skin-bin body_skin_refined.bin --tag _refined
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config_loader import load_config
from ply_io import read_ply
from harmonic_dqs import deform_dqs, pack_spark_skin_weights


def load_body(src_dir: Path, skin_bin: str, n_b: int):
    base, _ = read_ply(src_dir / "body_base.ply")
    xyz = np.column_stack([base["x"], base["z"], -base["y"]]).astype(np.float32)
    q_s = np.column_stack([base["rot_0"], base["rot_1"], base["rot_2"], base["rot_3"]]).astype(np.float64)
    q_inv = np.array([math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0), 0.0, 0.0])
    w0, x0, y0, z0 = q_inv; w1, x1, y1, z1 = q_s.T
    rot = np.column_stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ]).astype(np.float32)
    rot /= np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)
    opac = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(base["opacity"], np.float32), -20, 20)))
    packed = np.fromfile(src_dir / skin_bin, dtype=np.uint16).reshape(-1, 4)
    if len(packed) != len(xyz):
        sys.exit("[Refine] skin bin / body_base.ply size mismatch")
    n = len(xyz)
    W = np.zeros((n, n_b), np.float32)
    for k in range(4):
        idx = (packed[:, k] >> 8).astype(np.int64)
        wv = (packed[:, k] & 255).astype(np.float32)
        np.add.at(W, (np.arange(n), np.clip(idx, 0, n_b - 1)), np.where(idx < n_b, wv, 0.0))
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
    return xyz, rot, opac, W


def xforms(R: np.ndarray, t: np.ndarray, skin_bones: list[str]) -> dict:
    return {b: (R[i], None, t[i]) for i, b in enumerate(skin_bones)}


def project_simplex(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean projection onto {w >= 0, sum w = 1, w = 0 where ~mask}."""
    big = np.where(mask, v, -1e9)
    u = -np.sort(-big, axis=1)
    css = np.cumsum(np.where(u > -1e8, u, 0.0), axis=1)
    k = np.arange(1, v.shape[1] + 1)[None, :]
    cond = (u - (css - 1.0) / k > 0) & (u > -1e8)
    rho = np.maximum(cond.sum(axis=1), 1)
    theta = (css[np.arange(len(v)), rho - 1] - 1.0) / rho
    return np.where(mask, np.maximum(v - theta[:, None], 0.0), 0.0)


def edge_ratios(p: np.ndarray, ea: np.ndarray, eb: np.ndarray, l0: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p[ea] - p[eb], axis=1) / l0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spark-dir", required=True)
    ap.add_argument("--poses", default=None, help="default: <work>/qa/basic_motion_poses.npz")
    ap.add_argument("--skin-bin", default="body_skin.bin", help="Starting weights (in frames/qa_suite_<asset>_anim/)")
    ap.add_argument("--out-bin", default="body_skin_refined.bin")
    ap.add_argument("--num-poses", type=int, default=36, help="Hardest poses kept for the optimization")
    ap.add_argument("--bad-hi", type=float, default=1.4, help="Edge ratio above this marks a problem splat")
    ap.add_argument("--bad-lo", type=float, default=0.6, help="Edge ratio below this marks a problem splat")
    ap.add_argument("--dilate", type=int, default=2, help="kNN rings added around problem splats")
    ap.add_argument("--max-cand", type=int, default=6, help="Candidate bones per splat")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--lam-fid", type=float, default=0.02)
    ap.add_argument("--lam-smooth", type=float, default=0.5)
    ap.add_argument("--cache", default=None, help="Optional npz to cache the frame selection / before stats between runs")
    ap.add_argument("--head-lock", type=float, default=0.995, help="Splats with head weight >= this are frozen (rigid cranium)")
    ap.add_argument("--lock-labels", default=None,
                    help="accessory_labels.npy (in frames/qa_suite_<asset>_anim/ or a path): splats with label > 0 are frozen")
    args = ap.parse_args()

    t_all = time.perf_counter()
    cfg = load_config(args.config)
    work = Path(cfg["work_dir"])
    asset_id = cfg["asset_id"]
    src_dir = Path(args.spark_dir) / "frames" / f"qa_suite_{asset_id}_anim"
    pose_path = Path(args.poses) if args.poses else work / "qa" / "basic_motion_poses.npz"
    if not pose_path.exists():
        sys.exit(f"[Refine] missing {pose_path} -- run render_basic_motion_set.py first")
    P = np.load(pose_path)
    skin_bones = [str(b) for b in P["skin_bones"]]
    if any(b.startswith("cage_") for b in skin_bones) or (src_dir / f"{Path(args.skin_bin).stem}_cages.json").exists():
        sys.exit("[Refine] cage poses / cage skin bin given; refine before the cage step "
                 "(rigidify_accessories.py with \"cage\": true is the last weight step)")
    PR, Pt, Pseg = P["R"].astype(np.float32), P["t"].astype(np.float32), P["seg"]
    n_b = len(skin_bones)
    xyz, rot, opac, W0 = load_body(src_dir, args.skin_bin, n_b)
    n = len(xyz)
    head_i = skin_bones.index("head") if "head" in skin_bones else -1
    print(f"[Refine] {n} splats, {n_b} bones, {len(PR)} pose frames", flush=True)

    # --- kNN edge graph on opaque splats (the ones the metrics see) ---
    op = np.where(opac > 0.25)[0]
    xo = xyz[op]
    _, nb = cKDTree(xo).query(xo, k=9)
    ea = np.repeat(np.arange(len(op)), 8); eb = nb[:, 1:].reshape(-1)
    keep = ea < eb
    ea, eb = ea[keep], eb[keep]
    l0 = np.linalg.norm(xo[ea] - xo[eb], axis=1)
    keep = l0 > 1e-5
    ea, eb, l0 = ea[keep], eb[keep], l0[keep]
    Wo0 = W0[op]
    rot_o = rot[op]
    ones = np.ones(len(op), bool)
    lab_o = np.zeros(len(op), np.int64)
    if args.lock_labels:
        lp = Path(args.lock_labels)
        lp = lp if lp.exists() else src_dir / args.lock_labels
        lab_all = np.load(lp)
        if len(lab_all) != n:
            sys.exit("[Refine] lock labels / body_base.ply size mismatch")
        lab_o = lab_all[op].astype(np.int64)
    acc_ids = [int(a) for a in np.unique(lab_o) if a > 0]
    acc_edge = {a: (lab_o[ea] == a) | (lab_o[eb] == a) for a in acc_ids}
    if acc_ids:
        print(f"[Refine] locked accessories {acc_ids}: {int((lab_o > 0).sum())} opaque splats", flush=True)

    def dqs(Wm, fi):
        p, _ = deform_dqs(xo, rot_o, skin_bones, Wm, xforms(PR[fi], Pt[fi], skin_bones), ones)
        return p

    # --- pick the hardest frames (DQS, full opaque set, every 3rd frame for speed) ---
    t0 = time.perf_counter()
    cache = Path(args.cache) if args.cache else None
    if cache is not None and cache.exists():
        C = np.load(cache)
        sel, bad0, torn0, p990, bad_pt = C["sel"], int(C["bad0"]), int(C["torn0"]), float(C["p990"]), C["bad_pt"]
        acc_t0 = {a: int(v) for a, v in zip(C["acc_ids"], C["acc_torn"])} if "acc_ids" in C else None
        if acc_t0 is None or sorted(acc_t0) != acc_ids:
            sys.exit("[Refine] cache was made with other lock labels; delete it")
    def bad_stats(Wm):
        tot_bad, tot_torn, p99 = 0, 0, []
        acc_torn = {a: 0 for a in acc_ids}
        bad_pt = np.zeros(len(op), bool)
        for fi in sel:
            r = edge_ratios(dqs(Wm, fi), ea, eb, l0)
            b = (r > args.bad_hi) | (r < args.bad_lo)
            bad_pt[ea[b]] = True; bad_pt[eb[b]] = True
            torn = r > 1.8
            tot_bad += int(b.sum()); tot_torn += int(torn.sum()); p99.append(float(np.percentile(r, 99)))
            for a in acc_ids:
                acc_torn[a] += int((torn & acc_edge[a]).sum())
        bad_stats.acc_torn = acc_torn
        return tot_bad, tot_torn, float(np.mean(p99)), bad_pt

    if cache is None or not cache.exists():
        score = np.zeros(len(PR))
        for fi in range(0, len(PR), 3):
            r = edge_ratios(dqs(Wo0, fi), ea, eb, l0)
            score[fi] = float(((r > args.bad_hi) | (r < args.bad_lo)).sum())
        order = np.argsort(-score)
        sel = []
        for fi in order:                       # spread across segments: at most 4 frames per segment
            if score[fi] <= 0 or len(sel) >= args.num_poses:
                break
            if sum(1 for s in sel if Pseg[s] == Pseg[fi]) < 4:
                sel.append(int(fi))
        sel = np.array(sorted(sel))
        print(f"[Refine] selected {len(sel)} frames from {sorted(set(str(Pseg[s]) for s in sel))} ({time.perf_counter() - t0:.1f}s)", flush=True)

        bad0, torn0, p990, bad_pt = bad_stats(Wo0)
        acc_t0 = dict(bad_stats.acc_torn)
        if cache is not None:
            np.savez_compressed(cache, sel=sel, bad0=bad0, torn0=torn0, p990=p990, bad_pt=bad_pt,
                                acc_ids=np.array(acc_ids, np.int64), acc_torn=np.array([acc_t0[a] for a in acc_ids], np.int64))
    print(f"[Refine] before: bad edges {bad0}, torn(>1.8) {torn0}, mean p99 {p990:.3f} over {len(sel)} frames", flush=True)

    # --- free set: problem splats + dilation, minus rigid cranium ---
    free = bad_pt.copy()
    for _ in range(args.dilate):
        free[nb[free, 1:].reshape(-1)] = True
    if head_i >= 0:
        free &= Wo0[:, head_i] < args.head_lock
    free &= lab_o == 0
    F = np.where(free)[0]
    if len(F) == 0:
        print("[Refine] nothing to refine", flush=True)
        return
    fpos = -np.ones(len(op), np.int64); fpos[F] = np.arange(len(F))

    # candidate bones: own + kNN neighbours' bones (mass-ranked), capped
    neigh_mass = Wo0[nb[F]].sum(axis=1) + 2.0 * Wo0[F]
    cand = np.argsort(-neigh_mass, axis=1)[:, :args.max_cand]
    cand_ok = np.take_along_axis(neigh_mass, cand, axis=1) > 1e-3
    print(f"[Refine] free splats {len(F)} / {len(op)} opaque", flush=True)

    # --- LBS precompute: A[n, c, p, 3] = R_pc x_n + t_pc for candidate bones ---
    Rs, ts = PR[sel], Pt[sel]                           # (S, B, 3, 3), (S, B, 3)
    xF = xo[F]
    S = len(sel)
    A = np.zeros((len(F), args.max_cand, S, 3), np.float32)                                # (nF, C, S, 3)
    for c in range(args.max_cand):
        Rc, tc = Rs[:, cand[:, c]], ts[:, cand[:, c]]                                      # (S, nF, 3, 3), (S, nF, 3)
        A[:, c] = (np.einsum("snij,nj->nsi", Rc, xF, optimize=True) + tc.transpose(1, 0, 2))
    # fixed splats posed by LBS with their (unchanged) weights
    p_fixed = np.zeros((len(op), S, 3), np.float32)
    for si in range(S):
        for bi in range(n_b):
            wb = Wo0[:, bi]
            nz = wb > 0
            if nz.any():
                p_fixed[nz, si] += wb[nz, None] * (xo[nz] @ Rs[si, bi].T + ts[si, bi])

    e_mask = free[ea] | free[eb]
    Ea, Eb, L0 = ea[e_mask], eb[e_mask], l0[e_mask]
    nE = len(Ea)
    D = csr_matrix((np.r_[np.ones(nE), -np.ones(nE)].astype(np.float32),
                    (np.r_[np.arange(nE), np.arange(nE)], np.r_[Ea, Eb])), shape=(nE, len(op)))
    DT = D.T.tocsr()
    print(f"[Refine] edges in energy {len(Ea)}, poses {len(sel)}", flush=True)

    w0c = np.take_along_axis(Wo0[F], cand, axis=1)
    w0c = project_simplex(w0c, cand_ok)
    wc = w0c.copy()
    n_ef = len(Ea) * len(sel)

    def dense(wcand):
        Wd = Wo0.copy()
        Wf = np.zeros((len(F), n_b), np.float32)
        np.put_along_axis(Wf, cand, wcand.astype(np.float32), axis=1)
        Wd[F] = Wf
        return Wd

    def energy(wcand, need_grad):
        pF = np.einsum("nc,ncsi->nsi", wcand, A, optimize=True)
        pos = p_fixed.copy(); pos[F] = pF
        e = pos[Ea] - pos[Eb]                                    # (E, S, 3)
        le2 = np.maximum((e * e).sum(-1), 1e-14)
        r = 0.5 * np.log(le2 / (L0[:, None] ** 2))               # log ratio
        rc = np.clip(r, -1.0, 1.0)                               # huber-ish
        Wd = dense(wcand)
        DW = D @ Wd
        E_st = float((rc * rc).sum() / n_ef)
        E_sm = float((DW * DW).sum() / len(F))
        E_fd = float(((wcand - w0c) ** 2).sum() / len(F))
        Etot = E_st + args.lam_smooth * E_sm + args.lam_fid * E_fd
        if not need_grad:
            return Etot, E_st, r
        g_e = (2.0 * rc / le2)[..., None] * e / n_ef             # dE/de
        gpos = (DT @ g_e.reshape(nE, -1)).reshape(len(op), len(sel), 3)
        g = np.einsum("nsi,ncsi->nc", gpos[F], A, optimize=True)
        gW = DT @ DW
        g += args.lam_smooth * 2.0 * np.take_along_axis(gW[F], cand, axis=1) / len(F)
        g += args.lam_fid * 2.0 * (wcand - w0c) / len(F)
        g = np.where(cand_ok, g, 0.0)
        return Etot, E_st, r, g

    # projected gradient descent with backtracking (monotone in total energy)
    step = args.lr
    Ecur, E_st, r, g = energy(wc, True)
    for it in range(args.iters):
        gmax = float(np.abs(g).max()) + 1e-20
        accepted = False
        for _ in range(12):
            w_try = project_simplex(wc - (step / gmax) * g, cand_ok)
            E_try = energy(w_try, False)[0]
            if E_try < Ecur:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            print(f"[Refine] it {it}: no descent step, stop", flush=True)
            break
        wc = w_try
        Ecur, E_st, r, g = energy(wc, True)
        step = min(step * 1.5, 0.25)
        if it % 25 == 0 or it == args.iters - 1:
            print(f"[Refine] it {it:3d}  E {Ecur:.5f}  stretch {E_st:.5f}  step {step:.4f}  "
                  f"|dw| mean {np.abs(wc - w0c).sum(1).mean():.4f}  "
                  f"LBS bad {int(((r > math.log(args.bad_hi)) | (r < math.log(args.bad_lo))).sum())}", flush=True)

    # --- keep top-4 like the GPU packer, then measure with real DQS ---
    W_new_o = dense(wc)
    W_new = W0.copy(); W_new[op] = W_new_o
    packed = pack_spark_skin_weights(W_new)
    Wq = np.zeros_like(W_new)
    for k in range(4):
        idx = (packed[:, k] >> 8).astype(np.int64); wv = (packed[:, k] & 255).astype(np.float32)
        np.add.at(Wq, (np.arange(n), np.clip(idx, 0, n_b - 1)), np.where(idx < n_b, wv, 0.0))
    Wq /= np.maximum(Wq.sum(1, keepdims=True), 1e-8)
    bad1, torn1, p991, _ = bad_stats(Wq[op])
    acc_t1 = dict(bad_stats.acc_torn)
    print(f"[Refine] after : bad edges {bad1}, torn(>1.8) {torn1}, mean p99 {p991:.3f}", flush=True)
    if acc_ids:
        print(f"[Refine] accessory torn before {acc_t0} after {acc_t1}", flush=True)

    accepted = (bad1 < bad0) and (torn1 <= torn0) and all(acc_t1[a] <= acc_t0[a] for a in acc_ids)
    report = {
        "asset_id": asset_id, "poses_file": str(pose_path), "start_skin_bin": args.skin_bin,
        "selected_frames": int(len(sel)), "selected_segments": sorted(set(str(Pseg[s]) for s in sel)),
        "free_splats": int(len(F)), "opaque_splats": int(len(op)),
        "params": {k: getattr(args, k) for k in ("num_poses", "bad_hi", "bad_lo", "dilate", "max_cand", "iters", "lr", "lam_fid", "lam_smooth", "head_lock")},
        "dqs_on_selected_frames": {
            "before": {"bad_edges": bad0, "torn_gt1p8": torn0, "mean_p99": round(p990, 4)},
            "after": {"bad_edges": bad1, "torn_gt1p8": torn1, "mean_p99": round(p991, 4)},
        },
        "lock_labels": args.lock_labels,
        "accessory_torn_gt1p8": {str(a): {"before": acc_t0[a], "after": acc_t1[a]} for a in acc_ids},
        "mean_abs_weight_change_free": round(float(np.abs(wc - w0c).sum(1).mean()), 4),
        "accepted": bool(accepted),
        "notes": "Numbers only. Edge = kNN(8) edge on opaque splats; bad = ratio outside [bad_lo, bad_hi]. "
                 "Rejected results are not written as the refined skin.",
    }
    default_out = args.out_bin == "body_skin_refined.bin"
    npz_name = "skin_weights_refined.npz" if default_out else Path(args.out_bin).with_suffix(".npz").name
    rep_name = "skin_refine_report.json" if default_out else f"skin_refine_report_{Path(args.out_bin).stem}.json"
    qa_dir = work / "qa"; qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / rep_name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if accepted:
        packed.tofile(src_dir / args.out_bin)
        np.savez_compressed(src_dir / npz_name, bone_names=np.asarray(skin_bones), weights=Wq.astype(np.float32))
        print(f"[Refine] accepted -> {src_dir / args.out_bin}", flush=True)
    else:
        print("[Refine] not accepted (numbers did not improve); nothing written", flush=True)
    print(f"[Refine] report -> {qa_dir / rep_name} | total {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
