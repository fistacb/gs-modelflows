"""CLI entry point for gs-rig-v3: build layered auto-cage rig, v1/ package, QA sheets, and test movie."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData

import layered_rig as lr
import surface_eyes as se


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("v3_dir", type=Path, help="gs-modeling-v3 output directory (contains final.ply, qa.json, front.*)")
    ap.add_argument("out", type=Path, help="new output directory (must not exist)")
    ap.add_argument("--plan", type=Path, required=True, help="rig_plan.json path")
    ap.add_argument("--movie-frames", type=int, default=0, help="render animated 360-deg test movie MP4 (e.g. 96)")
    ap.add_argument("--movie-fps", type=int, default=10, help="movie frames per second (default 10 for easy inspection)")
    ap.add_argument("--movie-size", type=int, default=384, help="movie square resolution (even, default 384)")
    ap.add_argument("--skip-qa", action="store_true", help="skip PNG QA sheets and only export v1/")
    ap.add_argument("--diagnose-only", action="store_true", help="run render-free geometric self-check and export v1/ only")
    ap.add_argument("--auto-repair", action="store_true", help="automatically repair arm stragglers and center-seam cloth splits before export")
    args = ap.parse_args()

    se.check(not args.out.exists(), f"output directory already exists: {args.out}")
    qa_in = json.loads((args.v3_dir / "qa.json").read_text(encoding="utf-8-sig"))
    ply_in = args.v3_dir / "final.ply"
    se.check(ply_in.is_file(), f"missing final.ply in {args.v3_dir}")
    front_name = qa_in["run"]["front"]
    front_path = args.v3_dir / front_name
    se.check(front_path.is_file(), f"missing {front_name} in {args.v3_dir}")

    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    src_hash = lr.sha256(ply_in)
    if "source_ply_hash" in plan:
        se.check(plan["source_ply_hash"] == src_hash, "source_ply_hash mismatch")

    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.plan, args.out / "rig_plan.json")

    frame = (
        np.array(qa_in["basis"], float),
        float(qa_in["pixels_per_unit"]),
        np.array(qa_in["origin"], float),
    )
    front_rgb = np.asarray(Image.open(front_path).convert("RGBA"), float)[:, :, :3] / 255.0
    v_orig = PlyData.read(str(ply_in))["vertex"].data.copy()

    rig = lr.build_layered_rig(v_orig, frame, plan, args.plan.parent, front_rgb)
    if args.auto_repair:
        rep = lr.auto_repair_weights(rig)
        diag = rep["diagnostics"]
        diag["auto_repair"] = {k: v for k, v in rep.items() if k != "diagnostics"}
        print(f"Auto-repair: arm_pts={rep['repaired_arm_points']}, seam_pts={rep['repaired_seam_points']}, "
              f"bridged={rep['bridged_seam_splats']}, pruned_floaters={rep['pruned_floaters']}, "
              f"tear_ratio {rep['before_worst_tear_ratio']} -> {rep['after_worst_tear_ratio']}")
    else:
        diag = lr.diagnose_rig(rig)
    v1_dir = lr.export_v1_package(
        args.out, rig, frame, front_rgb,
        meta_extra=dict(source_dir=str(args.v3_dir), source_ply_hash=src_hash),
    )
    (v1_dir / "rig_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"Diagnostics: passed={diag['passed']}, worst_tear_ratio={diag['worst_tear_ratio']}, rigid_drift={diag['max_rigid_drift']}, leg_bleed={diag['leg_cross_bleed']}")

    qa_cfg = plan.get("qa", {})
    skip_qa = args.skip_qa or args.diagnose_only or bool(qa_cfg.get("skip_qa", False))
    if not skip_qa:
        tile = int(qa_cfg.get("size", 320))
        vis = rig["op"] > 0.1
        focus = np.array([
            0.5 * (rig["p"][vis, 0].min() + rig["p"][vis, 0].max()),
            0.5 * (rig["p"][vis, 1].min() + rig["p"][vis, 1].max()),
            float(np.median(rig["p"][vis, 2])),
        ])
        span = float(max(np.ptp(rig["p"][vis, 0]), np.ptp(rig["p"][vis, 1])) * 1.25)
        view = (tile, focus, tile / span)
        ls = rig.get("leg_scale", 1.0)
        u = float(rig.get("px_unit", 1.0))
        poses = [
            ("neutral", {}, (0.0, 0.0), 0.0, 0.0),
            ("walk_step", {
                "pelvis": [0, 5, 0], "chest": [2, -7, 0], "head": [0, 4, 0],
                "shoulder_R": [-20, 0, 6], "elbow_R": [-14, 0, 0], "shoulder_L": [18, 0, -6],
                "hip_L": [-24 * ls, 0, 0], "knee_L": [15 * ls, 0, 0], "hip_R": [20 * ls, 0, 0], "knee_R": [12 * ls, 0, 0],
            }, (3.0 * u, 0.0), 0.0, 0.0),
            ("arms_up", {
                "chest": [-4, 0, 0], "head": [-4, 0, 4],
                "shoulder_R": [0, 0, 56], "elbow_R": [0, 0, 14],
                "shoulder_L": [0, 0, -56], "elbow_L": [0, 0, -14],
            }, (3.5 * u, -1.2 * u), 0.0, 0.0),
            ("wink_look", {
                "chest": [14, 0, 0], "head": [8, 0, -6],
                "shoulder_R": [-10, 0, 12], "shoulder_L": [-10, 0, -12],
            }, (0.0, 0.0), 0.0, 1.0),
        ]
        angles = [0, 45, 90, 180]
        canvas = Image.new("RGB", (len(angles) * tile, len(poses) * (tile + 24)), "#203342")
        pen = ImageDraw.Draw(canvas)
        for r_i, (pname, brots, gaze, bl_r, bl_l) in enumerate(poses):
            rots = lr.default_secondary_rots(rig, brots)
            cloud = lr.compose_pose_cloud(rig, frame, front_rgb, rots, gaze=gaze, blink_R=bl_r, blink_L=bl_l)
            for c_i, ang in enumerate(angles):
                left, top = c_i * tile, r_i * (tile + 24)
                pen.text((left + 8, top + 5), f"{pname}  /  {ang:+d} deg", fill="white")
                canvas.paste(lr.render_cloud(cloud, view, ang), (left, top + 24))
        canvas.save(args.out / "rig_qa.png")

        # Eye close-up QA if eyes configured
        if rig["eye_bundle"] is not None:
            etile = int(qa_cfg.get("eye_size", 256))
            specs = rig["eye_bundle"]["specs"]
            mx = float(np.mean([s["iris_center"][0] for s in specs]))
            my = float(np.mean([s["iris_center"][1] for s in specs]))
            mp, _ = rig["eye_bundle"]["surf_fn"](np.array([mx]), np.array([my]))
            e_span = max(abs(specs[-1]["iris_center"][0] - specs[0]["iris_center"][0]) * 2.3, 24.0 * u)
            e_view = (etile, np.array([mx, my + 2.0 * u, float(mp[0, 2]) - 4.0 * u]), etile / e_span)
            e_states = [
                ("neutral", (0.0, 0.0), 0.0, 0.0, 1.0),
                ("look_right", (3.8 * u, 0.0), 0.0, 0.0, 1.0),
                ("look_left", (-3.8 * u, 0.0), 0.0, 0.0, 1.0),
                ("look_up_right", (3.5 * u, -1.2 * u), 0.0, 0.0, 1.0),
                ("wink_L", (0.0, 0.0), 0.0, 1.0, 0.5),
                ("blink_closed", (0.0, 0.0), 1.0, 1.0, 0.0),
            ]
            e_angles = [0, 45, -45]
            ecanvas = Image.new("RGB", (len(e_angles) * etile, len(e_states) * (etile + 24)), "#203342")
            epen = ImageDraw.Draw(ecanvas)
            eye_qa = {}
            for r_i, (sname, gaze, bl_r, bl_l, m_op) in enumerate(e_states):
                effective = se.limit_binocular_gaze(specs, gaze)
                eye_qa[sname] = dict(requested_px=gaze, applied_px=effective, eyes={})
                for sp in specs:
                    n, w = se.iris_visibility(sp, effective)
                    _, w0 = se.iris_visibility(sp)
                    _, iris, _ = se.build_eye_layers(
                        rig["v_base"].dtype, frame, front_rgb, rig["eye_bundle"]["surf_fn"],
                        sp, gaze=effective, blink=bl_r if "R" in sp["name"] else bl_l,
                    )
                    _, _, _, op = se.unpack(iris, *frame)
                    eye_qa[sname]["eyes"][sp["name"]] = dict(
                        samples=n, total_samples=len(se.iris_samples(sp)),
                        aperture_weight=w, neutral_aperture_weight=w0,
                        rendered_opacity_sum=float(op.sum()),
                    )
                cloud = lr.compose_pose_cloud(rig, frame, front_rgb, {}, gaze=gaze, blink_R=bl_r, blink_L=bl_l, mouth_open=m_op)
                for c_i, ang in enumerate(e_angles):
                    left, top = c_i * etile, r_i * (etile + 24)
                    epen.text((left + 8, top + 5), f"{sname}  /  {ang:+d} deg", fill="white")
                    ecanvas.paste(lr.render_cloud(cloud, e_view, ang), (left, top + 24))
            ecanvas.save(args.out / "eyes_qa.png")
            (args.out / "eyes_qa.json").write_text(json.dumps(eye_qa, indent=2), encoding="utf-8")

    if args.movie_frames > 0 and not args.diagnose_only:
        se.check(args.movie_frames >= 4 and args.movie_size % 2 == 0, "invalid movie frames or size")
        lr.render_test_movie(args.out / "rig_test.mp4", rig, frame, front_rgb,
                             frames=args.movie_frames, size=args.movie_size, fps=args.movie_fps)

    print(f"Saved v1 package: {v1_dir} (bones={len(rig['bone_names'])}, cages={len(rig['cages'])})")


if __name__ == "__main__":
    main()
