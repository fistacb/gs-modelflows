"""Rigid skin weights for accessories (装飾品の剛体ウェイト).

A bag, lantern, tank, holster ... is a rigid object strapped to the body. Harmonic weights give it a
smooth mix of the bones underneath (e.g. 0.6 spine_lower + 0.2 thigh_R + 0.14 shin_R), so it bends
and tears with the leg. Here every splat of an accessory gets the SAME weight vector, which under DQS
is one rigid transform; only a thin zone where the accessory touches the body blends back to the
body weights.

Config (character_config.json):
  "rig": {"accessories": [
     {"name": "bag_R",
      "box_min": [x, y, z], "box_max": [x, y, z],        # Spark coords: x+ = character's left, y- = front, z up
      "body_colors": [{"hue": [0.5, 0.85], "v_max": 0.40}],  # colours of the body/clothes inside the box (removed)
      "attach_bone": "spine_lower",                      # optional; default = mean body weight at the contact
      "contact_r": 0.02, "blend_width": 0.015,           # optional (0.0 when "cage")
      "blend_compat": 0.4,                               # optional; blend only to body splats with L1(W - w_rigid) < this
      "link": 0.012, "min_comp": 0.05, "vote_k": 24,     # optional segmentation knobs
      "type": "hanging",                                 # recommended: pick a type (accessory_types.py) instead of
                                                         #   the keys below; own keys still override the type
      "cage": true,                                      # optional; own extra bone pushed out of the limbs per frame
      "pivot": [x, y, z],                                # optional cage hanging point (default: top of the accessory,
                                                         #   or the contact centroid when there is no attach_bone)
      "max_deg": 60, "spring_rad": 0.35, "pen_scale": 0.01, "damping": 0.5}  # optional cage solver knobs
  ]}

Cage (accessory_cage.py): every splat of the accessory gets weight 1.0 on a NEW bone "cage_<name>" (index
n_b + k, appended after the skin bones); <out_bin_stem>_cages.json stores the base weights (what the bone
follows), the pivot and ~400 sample points. render_basic_motion_set.py picks the json up next to the skin bin
and solves the bone per frame (rotation about the pivot away from limb capsules).

Segmentation: splats inside the box, minus body-coloured splats (HSV, smoothed by a kNN vote), then
kNN connected components (link distance), keeping components >= min_comp x the largest.

Inputs : frames/qa_suite_<asset>_anim/{body_base.ply, body_skin.bin}
Outputs: frames/qa_suite_<asset>_anim/body_skin_accessory.bin  (same layout as body_skin.bin)
         frames/qa_suite_<asset>_anim/accessory_labels.npy      (int8 per splat, 0 = body, i = accessories[i-1])
         qa/accessory_report.json, qa/accessory_seg.png         (labels drawn in 4 views)
Then:    refine_skin_weights.py --skin-bin body_skin_accessory.bin --lock-labels accessory_labels.npy
         render_basic_motion_set.py --skin-bin <bin> --tag _acc
Numbers only -- no visual judgement.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config_loader import load_config
from ply_io import read_ply
from harmonic_dqs import pack_spark_skin_weights
from refine_skin_weights import load_body
from accessory_types import CAGE_KNOBS, resolve_accessory

SH_C0 = 0.28209479177387814


def hsv(c: np.ndarray) -> np.ndarray:
    mx, mn = c.max(1), c.min(1)
    d = mx - mn + 1e-9
    r, g, b = c.T
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    return np.column_stack([h, np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0), mx])


def segment(xyz, col_hsv, acc: dict, keep=None) -> np.ndarray:
    """Indices of the splats of one accessory."""
    inside = np.all((xyz >= acc["box_min"]) & (xyz <= acc["box_max"]), axis=1)
    if keep is not None:
        inside &= keep
    idx = np.where(inside)[0]
    if len(idx) == 0:
        return idx
    h = col_hsv[idx]
    body = np.zeros(len(idx), bool)
    for bc in acc.get("body_colors", []):
        lo, hi = bc["hue"]
        body |= (h[:, 0] >= lo) & (h[:, 0] <= hi) & (h[:, 2] <= bc.get("v_max", 1.0)) & (h[:, 1] >= bc.get("s_min", 0.0))
    k = min(acc.get("vote_k", 24), len(idx))
    _, nb = cKDTree(xyz[idx]).query(xyz[idx], k)
    s = body.astype(np.float32)
    for _ in range(acc.get("vote_iters", 3)):
        s = s[nb].mean(1)
    sub = idx[s < 0.5]
    if len(sub) == 0:
        return sub
    k = min(8, len(sub))
    _, nb2 = cKDTree(xyz[sub]).query(xyz[sub], k, distance_upper_bound=acc.get("link", 0.012))
    r = np.repeat(np.arange(len(sub)), k); c = nb2.reshape(-1); ok = c < len(sub)
    _, cl = connected_components(coo_matrix((np.ones(ok.sum()), (r[ok], c[ok])), shape=(len(sub),) * 2), directed=False)
    sz = np.bincount(cl)
    return sub[sz[cl] >= acc.get("min_comp", 0.05) * sz.max()]


def draw_views(path: Path, xyz, opac, col, lab):
    from PIL import Image
    pal = np.array([[0, 0, 0], [1, 0, 0], [0, .7, 0], [0, 0, 1], [1, 0, 1], [0, .7, .7], [1, .6, 0]])
    m = opac > 0.25
    p = xyz[m]
    c = np.where(lab[m, None] > 0, pal[np.minimum(lab[m], len(pal) - 1)], col[m] * 0.35 + 0.65)
    zmin, zmax = float(p[:, 2].min()), float(p[:, 2].max())
    half = 0.55 * max(zmax - zmin, float(np.abs(p[:, :2]).max()) * 2)
    zc = 0.5 * (zmin + zmax)

    def view(a0, depth, sign, S=500):
        u = ((p[:, a0] + half) / (2 * half) * S).astype(int).clip(0, S - 1)
        v = ((zc + half - p[:, 2]) / (2 * half) * S).astype(int).clip(0, S - 1)
        o = np.argsort(sign * p[:, depth])
        img = np.ones((S, S, 3)); img[v[o], u[o]] = c[o]
        return (img * 255).astype(np.uint8)
    # front (from -y), back (from +y), left side (from +x), right side (from -x)
    Image.fromarray(np.concatenate([view(0, 1, -1), view(0, 1, 1), view(1, 0, 1), view(1, 0, -1)], 1)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spark-dir", required=True)
    ap.add_argument("--skin-bin", default="body_skin.bin")
    ap.add_argument("--out-bin", default="body_skin_accessory.bin")
    ap.add_argument("--skin-bones", default=None, help="default: skin_bones from qa/basic_motion_poses.npz")
    args = ap.parse_args()

    cfg = load_config(args.config)
    accs = (cfg.get("rig") or {}).get("accessories") or []
    if not accs:
        sys.exit("[Accessory] no rig.accessories in the config")
    accs = [resolve_accessory(a) for a in accs]          # "type" defaults (accessory_types.py) + own keys
    work = Path(cfg["work_dir"]); asset_id = cfg["asset_id"]
    src_dir = Path(args.spark_dir) / "frames" / f"qa_suite_{asset_id}_anim"
    if args.skin_bones:
        skin_bones = args.skin_bones.split(",")
    else:
        skin_bones = [str(b) for b in np.load(work / "qa" / "basic_motion_poses.npz")["skin_bones"] if not str(b).startswith("cage_")]
    n_b = len(skin_bones)
    if (src_dir / f"{Path(args.skin_bin).stem}_cages.json").exists():
        sys.exit(f"[Accessory] {args.skin_bin} already has cage bones; start from the bin before the cage step "
                 "(e.g. body_skin_acc_refined.bin)")
    xyz, _, opac, W = load_body(src_dir, args.skin_bin, n_b)
    base, _ = read_ply(src_dir / "body_base.ply")
    col = np.clip(0.5 + SH_C0 * np.column_stack([base["f_dc_0"], base["f_dc_1"], base["f_dc_2"]]), 0, 1).astype(np.float32)
    col_hsv = hsv(col)

    lab = np.zeros(len(xyz), np.int8)
    for ai, acc in enumerate(accs, 1):
        keep = None
        if acc.get("from_bones"):                         # e.g. tentacles still skinned 1.0 to the head
            keep = W[:, [skin_bones.index(b) for b in acc["from_bones"]]].sum(1) >= acc.get("from_min", 0.5)
        idx = segment(xyz, col_hsv, acc, keep)
        idx = idx[lab[idx] == 0]
        lab[idx] = ai

    body_idx = np.where(lab == 0)[0]
    body_tree = cKDTree(xyz[body_idx])
    cage_accs = [a for a in accs if a.get("cage")]
    W_new = np.zeros((len(W), n_b + len(cage_accs)), np.float32); W_new[:, :n_b] = W
    cages = []
    rng = np.random.default_rng(0)
    rep = {"asset_id": asset_id, "start_skin_bin": args.skin_bin, "out_bin": args.out_bin, "accessories": []}
    for ai, acc in enumerate(accs, 1):
        idx = np.where(lab == ai)[0]
        entry = {"name": acc["name"], "type": acc.get("type"),
                 "settings": {k: acc[k] for k in ("cage", "pivot_mode", "blend_width", *CAGE_KNOBS, "attach_bone") if k in acc},
                 "splats": int(len(idx)), "opaque_splats": int((opac[idx] > 0.25).sum())}
        if len(idx) == 0:
            entry["note"] = "empty -- check box / body_colors"
            rep["accessories"].append(entry); continue
        d, j = body_tree.query(xyz[idx])
        near_body = body_idx[j]
        if acc.get("attach_bone"):
            w_rigid = np.zeros(n_b, np.float32); w_rigid[skin_bones.index(acc["attach_bone"])] = 1.0
            how = f"attach_bone {acc['attach_bone']}"
        else:
            cr = acc.get("contact_r", 0.02)
            contact = np.unique(near_body[d < cr])
            if len(contact) == 0:
                contact = np.unique(near_body[np.argsort(d)[:200]])
            w_rigid = W[contact].mean(0)
            how = f"mean of {len(contact)} body splats within {cr}"
        top = np.argsort(-w_rigid)[:4]                        # exactly representable by the 4-bone packer
        w4 = np.zeros(n_b, np.float32); w4[top] = w_rigid[top]; w_rigid = w4 / w4.sum()
        # blend only toward body splats whose weights are close to the rigid weights (the strap / belt
        # contact); next to a leg or arm the accessory stays fully rigid (seam there is a free gap)
        bw = acc.get("blend_width", 0.0 if acc.get("cage") else 0.015)   # a swinging cage would tear the band
        compat = acc.get("blend_compat", 0.4)               # max L1 distance of body weights to w_rigid
        ok_body = body_idx[np.abs(W[body_idx] - w_rigid[None]).sum(1) < compat]
        w_tgt = np.zeros(W_new.shape[1], np.float32); w_tgt[:n_b] = w_rigid
        if acc.get("cage"):
            k = n_b + len(cages)
            w_tgt[:] = 0; w_tgt[k] = 1.0
            o_idx = idx[opac[idx] > 0.25] if (opac[idx] > 0.25).sum() >= 50 else idx
            if acc.get("pivot"):
                piv = np.asarray(acc["pivot"], float)
            elif acc.get("pivot_mode", "top" if acc.get("attach_bone") else "contact") == "top":
                zs = xyz[o_idx, 2]; top = o_idx[zs >= zs.max() - 0.15 * (zs.max() - zs.min())]
                piv = xyz[top].mean(0)
            else:
                cr = acc.get("contact_r", 0.02)
                piv = xyz[np.unique(near_body[d < cr])].mean(0) if (d < cr).any() else xyz[idx].mean(0)
            smp = xyz[rng.choice(o_idx, min(400, len(o_idx)), replace=False)]
            cages.append({"name": acc["name"], "bone": f"cage_{acc['name']}", "bone_index": k,
                          "base_weights": {skin_bones[b]: float(w_rigid[b]) for b in range(n_b) if w_rigid[b] > 0},
                          "pivot": [float(v) for v in piv], "samples": smp.astype(float).round(5).tolist(),
                          **{kk: (list(acc[kk]) if kk == "collide" else acc[kk]) for kk in CAGE_KNOBS if kk in acc}})
        if acc.get("hang"):
            # weights only: base weights at the top, fading by height into the weights of the body
            # behind/next to the part, so it bends with that body and shares its seam
            o = idx[opac[idx] > 0.25] if (opac[idx] > 0.25).sum() >= 50 else idx
            ztop = np.percentile(xyz[o, 2], 99.5)
            t = np.clip((ztop - xyz[idx, 2]) / acc.get("hang_drop", 0.15), 0.0, 1.0)
            f = (t * t * (3 - 2 * t))[:, None]
            dk, jk = body_tree.query(xyz[idx], k=acc.get("hang_k", 16))
            iw = 1.0 / np.maximum(dk, 1e-4); iw /= iw.sum(1, keepdims=True)
            W_body = (W[body_idx[jk]] * iw[..., None]).sum(1)
            Wh = (1 - f) * w_rigid[None] + f * W_body
            _, ja = cKDTree(xyz[idx]).query(xyz[idx], k=min(8, len(idx)))
            for _ in range(acc.get("hang_smooth", 3)):         # even out neighbouring splats
                Wh = 0.5 * Wh + 0.5 * Wh[ja].mean(1)
            W_new[idx, :n_b] = Wh / Wh.sum(1, keepdims=True)
            a = 1 - f
            entry["hang"] = {"ztop": round(float(ztop), 3), "follow_body_mean": round(float(f.mean()), 3),
                             "body_dist_median": round(float(np.median(dk[:, 0])), 4)}
        elif bw > 0 and len(ok_body):
            dc, jc = cKDTree(xyz[ok_body]).query(xyz[idx])
            a = np.clip(dc / bw, 0.0, 1.0)[:, None]
            W_new[idx] = a * w_tgt[None] + (1 - a) * W_new[ok_body[jc]]
        else:
            a = np.ones((len(idx), 1))
            W_new[idx] = w_tgt[None]
        entry.update({
            "weights_from": how,
            "rigid_weights": {skin_bones[b]: round(float(w_rigid[b]), 3) for b in np.argsort(-w_rigid) if w_rigid[b] > 0},
            "before_mean_weights": {skin_bones[b]: round(float(W[idx, b].mean()), 3) for b in np.argsort(-W[idx].mean(0))[:4]},
            "blend_zone_splats": int((a[:, 0] < 1).sum()),
            "bbox_min": [round(float(v), 3) for v in xyz[idx].min(0)],
            "bbox_max": [round(float(v), 3) for v in xyz[idx].max(0)],
        })
        if acc.get("cage"):
            entry["cage"] = {kk: cages[-1][kk] for kk in ("bone", "bone_index", "pivot")}
        rep["accessories"].append(entry)
        print(f"[Accessory] {acc['name']}: {len(idx)} splats, {how}, rigid {entry['rigid_weights']}", flush=True)

    pack_spark_skin_weights(W_new).tofile(src_dir / args.out_bin)
    np.save(src_dir / "accessory_labels.npy", lab)
    cj = src_dir / f"{Path(args.out_bin).stem}_cages.json"
    if not cages and cj.exists():
        cj.unlink()                                         # stale sidecar of the bin just overwritten
    if cages:
        cj.write_text(json.dumps({"skin_bones": skin_bones, "cages": cages}), encoding="utf-8")
        print(f"[Accessory] cages {[c['bone'] for c in cages]} -> {cj}", flush=True)
    qa = work / "qa"; qa.mkdir(parents=True, exist_ok=True)
    draw_views(qa / "accessory_seg.png", xyz, opac, col, lab)
    (qa / "accessory_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Accessory] -> {src_dir / args.out_bin}, {src_dir / 'accessory_labels.npy'}, {qa / 'accessory_seg.png'}", flush=True)


if __name__ == "__main__":
    main()
