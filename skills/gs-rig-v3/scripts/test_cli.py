"""Synthetic CLI regression test for gs-rig-v3 (no real IDOL or GPU required)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layered_rig as lr
import surface_eyes as se


def test_binocular_gaze():
    specs = [
        dict(open_center=(0, 0), open_radii=(8, 3.9), iris_center=(-0.3, -0.1),
             iris_radii=(3.7, 3.2), pitch=0.68),
        dict(open_center=(30, 1), open_radii=(8.7, 4.1), iris_center=(29.8, 0.9),
             iris_radii=(3.8, 3.2), pitch=0.68),
    ]
    assert se.limit_binocular_gaze(specs, (0, 0)) == (0, 0)
    assert se.limit_binocular_gaze(specs, (0.25, 0)) == (0.25, 0)
    for request in ((10.25, 0), (-10.25, 0), (9.4, -3.2), (0, 10)):
        assert any(se.iris_visibility(sp, request)[1] < 0.5 * se.iris_visibility(sp)[1]
                   for sp in specs)
        applied = se.limit_binocular_gaze(specs, request)
        assert 0 < np.linalg.norm(applied) < np.linalg.norm(request)
        assert np.dot(request, applied) > 0
        assert np.isclose(request[0] * applied[1], request[1] * applied[0])
        for sp in specs:
            assert np.all(np.asarray(se.iris_visibility(sp, applied))
                          >= 0.95 * np.asarray(se.iris_visibility(sp)))



def make_synthetic_v3(v3_dir: Path):
    v3_dir.mkdir(parents=True)
    img = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.rectangle((24, 10, 56, 70), fill=(245, 215, 195, 255))
    dr.ellipse((32, 15, 38, 21), fill=(70, 40, 35, 255))
    dr.ellipse((42, 15, 48, 21), fill=(70, 40, 35, 255))
    img.save(v3_dir / "front.png")

    # Build synthetic 3D character cloud (body + pack + apron + ribbon + hair)
    rng = np.random.default_rng(42)
    pts = []
    # Body grid (x=25..55, y=10..70, z=-4..4)
    gx, gy = np.meshgrid(np.linspace(26, 54, 8), np.linspace(12, 68, 12))
    body_xyz = np.column_stack([gx.ravel(), gy.ravel(), rng.uniform(-2, 2, gx.size)])
    pts.append(body_xyz)
    # Slung back pack (z=-12..-8)
    pack_xyz = np.column_stack([rng.uniform(46, 58, 20), rng.uniform(25, 45, 20), rng.uniform(-12, -8, 20)])
    pts.append(pack_xyz)
    # Draped front apron (z=3..5, y=44..60)
    apron_xyz = np.column_stack([rng.uniform(32, 48, 20), rng.uniform(44, 60, 20), rng.uniform(3, 5, 20)])
    pts.append(apron_xyz)
    # Cinched waist ribbon (x=18..24, y=44..62)
    ribbon_xyz = np.column_stack([rng.uniform(18, 24, 16), rng.uniform(44, 62, 16), rng.uniform(-1, 2, 16)])
    pts.append(ribbon_xyz)
    # Rooted hair tip (x=16..24, y=12..24)
    hair_xyz = np.column_stack([rng.uniform(16, 24, 16), rng.uniform(12, 24, 16), rng.uniform(-2, 2, 16)])
    pts.append(hair_xyz)

    all_p = np.vstack(pts)
    n = len(all_p)
    keys = list("xyz") + [f"f_dc_{i}" for i in range(3)] + ["opacity"] + [
        f"{name}_{i}" for name, cnt in [("scale", 3), ("rot", 4)] for i in range(cnt)
    ]
    v = np.zeros(n, dtype=[(k, "f4") for k in keys])
    # Identity basis, scale=1, origin=0
    v["x"], v["y"], v["z"] = all_p[:, 0], all_p[:, 1], all_p[:, 2]
    v["rot_0"] = 1.0
    v["opacity"] = 4.0
    for i in range(3):
        v[f"scale_{i}"] = np.log(1.2)
        v[f"f_dc_{i}"] = (0.75 - 0.5) / 0.28209479177
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(v3_dir / "final.ply"))
    rgb = np.full((n, 3), 0.75, float)
    op = np.full(n, 0.98, float)
    np.savez_compressed(v3_dir / "attach.npz", xyz=all_p, rgb=rgb, opacity=op)
    qa = {
        "run": {"front": "front.png"},
        "basis": np.eye(3).tolist(),
        "pixels_per_unit": 1.0,
        "origin": [0.0, 0.0, 0.0],
    }
    (v3_dir / "qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")


def main():
    test_binocular_gaze()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        v3_dir = tmp / "v3_out"
        make_synthetic_v3(v3_dir)

        ids_dir = tmp / "ids"
        ids_dir.mkdir()
        # Test select_parts.py with --box, --poly, --exclude, --out
        def sel(*args):
            res = subprocess.run([sys.executable, "-B", str(HERE / "select_parts.py"),
                                  str(v3_dir / "attach.npz"), *args], capture_output=True, text=True)
            assert res.returncode == 0, res.stderr
            return json.loads(res.stdout)

        s_pack = sel("--box", "45", "24", "-15", "60", "46", "-6", "--out", str(ids_dir / "pack.npy"))
        assert s_pack["total"] == 20 and len(s_pack["sample_ids"]) == 5
        s_apron = sel("--poly", "31", "43", "49", "43", "49", "61", "31", "61",
                      "--z-range", "2.5", "6.0", "--exclude", str(ids_dir / "pack.npy"),
                      "--out", str(ids_dir / "apron.npy"))
        assert s_apron["total"] == 20
        s_rib = sel("--box", "17", "43", "-3", "25", "63", "3", "--out", str(ids_dir / "ribbon.npy"))
        assert s_rib["total"] == 16
        s_hair = sel("--box", "15", "11", "-3", "25", "25", "3", "--out", str(ids_dir / "hair.npy"))
        assert s_hair["total"] == 16

        # Test multi-seed Lab+3D geodesic segmentation (--segment)
        seg_cfg = {
            "k": 6, "color_weight": 4.0, "max_edge": 25.0,
            "exclude": ["ids/pack.npy"],
            "seeds": {
                "body": {"box": [34, 24, -4, 46, 40, 4]},
                "ribbon": {"box": [17, 43, -3, 25, 63, 3]},
            }
        }
        seg_path = tmp / "seg.json"
        seg_path.write_text(json.dumps(seg_cfg), encoding="utf-8")
        seg_res = subprocess.run([sys.executable, "-B", str(HERE / "select_parts.py"),
                                  str(v3_dir / "attach.npz"), "--segment", str(seg_path),
                                  "--out-dir", str(tmp / "seg_out")], capture_output=True, text=True)
        assert seg_res.returncode == 0, seg_res.stderr
        seg_sum = json.loads(seg_res.stdout)
        assert seg_sum["ribbon"]["total"] >= 16 and (tmp / "seg_out" / "body.npy").is_file()

        plan = json.loads((HERE.parent / "references" / "synthetic_rig.json").read_text(encoding="utf-8"))
        plan["source_ply_hash"] = lr.sha256(v3_dir / "final.ply")
        plan_path = tmp / "rig_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        out_dir = tmp / "rig_out"
        res = subprocess.run([
            sys.executable, "-B", str(HERE / "run_rig.py"),
            str(v3_dir), str(out_dir), "--plan", str(plan_path),
            "--auto-repair", "--movie-frames", "6", "--movie-size", "128",
        ], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

        v1 = out_dir / "v1"
        for fname in ("master.ply", "rig_skeleton.json", "skin_weights.npz", "cages.json", "meta.json", "rig_diagnostics.json"):
            assert (v1 / fname).is_file(), f"missing {fname}"
        diag = json.loads((v1 / "rig_diagnostics.json").read_text(encoding="utf-8"))
        assert diag["max_rigid_drift"] < 1e-4 and diag["leg_cross_bleed"] < 1e-4
        assert (v1 / "eyes" / "eye_L_iris.ply").is_file()
        assert (out_dir / "rig_qa.png").is_file() and (out_dir / "eyes_qa.png").is_file()
        assert (out_dir / "rig_test.mp4").stat().st_size > 100
        eyes = json.loads((out_dir / "eyes_qa.json").read_text(encoding="utf-8"))
        for state in ("look_left", "look_right", "look_up_right"):
            for eye in eyes[state]["eyes"].values():
                assert eye["neutral_aperture_weight"] > 0
                assert eye["aperture_weight"] >= 0.95 * eye["neutral_aperture_weight"]
                assert eye["rendered_opacity_sum"] > 0
        for eye in eyes["blink_closed"]["eyes"].values():
            # make_patch_splats encodes every opacity with a 0.001 floor.
            assert eye["rendered_opacity_sum"] <= 0.001001 * eye["total_samples"]

        cages = json.loads((v1 / "cages.json").read_text(encoding="utf-8"))["cages"]
        assert [c["mode"] for c in cages] == ["slung", "draped", "cinched", "rooted"]
        with np.load(v1 / "skin_weights.npz") as sw:
            assert np.allclose(sw["weights"].sum(axis=1), 1.0, atol=1e-5)

        # Verify hand sockets export, twist_free / upright_blend, head clearance, and smile-wink eyelids
        skel = json.loads((v1 / "rig_skeleton.json").read_text(encoding="utf-8"))
        assert "sockets" in skel and "hand_R" in skel["sockets"] and "hand_L" in skel["sockets"]
        assert "forearm_v1" in skel["sockets"]["hand_R"]
        v_orig = PlyData.read(str(v3_dir / "final.ply"))["vertex"].data.copy()
        qa = json.loads((v3_dir / "qa.json").read_text(encoding="utf-8"))
        frame = (np.array(qa["basis"], float), float(qa["pixels_per_unit"]), np.array(qa["origin"], float))
        front_rgb = np.asarray(Image.open(v3_dir / "front.png").convert("RGBA"), float)[:, :, :3] / 255.0
        rig_obj = lr.build_layered_rig(v_orig, frame, plan, plan_path.parent, front_rgb)
        assert "head_bounds" in rig_obj and rig_obj["head_bounds"]["radius_v1"] > 0.0
        pos_tf, R_tf = lr.evaluate_socket_v1(rig_obj, {"shoulder_R": [60, 0, 20]}, "hand_R", twist_free=True)
        assert np.isclose(np.linalg.det(R_tf), 1.0, atol=1e-4) and np.isfinite(pos_tf).all()
        adj_r, w_adj = lr.apply_head_clearance(rig_obj, {"shoulder_L": [20, 0, -55]}, "hand_L", upright_blend=0.88)
        assert len(w_adj) == 3 and "shoulder_L" in adj_r
        p_sm, _, _, _ = lr.compose_pose_cloud(rig_obj, frame, front_rgb, {}, blink_L=1.0, blink_style_L="smile")
        assert len(p_sm) > len(rig_obj["p"])

        # Overwrite guard
        res_dup = subprocess.run([sys.executable, "-B", str(HERE / "run_rig.py"),
                                  str(v3_dir), str(out_dir), "--plan", str(plan_path)], capture_output=True)
        assert res_dup.returncode != 0

        # Source hash guard
        plan["source_ply_hash"] = "badhash"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        res_bad = subprocess.run([sys.executable, "-B", str(HERE / "run_rig.py"),
                                  str(v3_dir), str(tmp / "bad_hash"), "--plan", str(plan_path)], capture_output=True)
        assert res_bad.returncode != 0

        # Verify hide_parts cleanly hides named rigid part splats without altering body splats
        qa_m = json.loads((v3_dir / "qa.json").read_text(encoding="utf-8"))
        frame_t = (np.array(qa_m["basis"], float), float(qa_m["pixels_per_unit"]), np.array(qa_m["origin"], float))
        front_t = np.asarray(Image.open(v3_dir / "front.png").convert("RGBA"), float)[:, :, :3] / 255.0
        v_t = PlyData.read(str(v3_dir / "final.ply"))["vertex"].data.copy()
        plan["source_ply_hash"] = lr.sha256(v3_dir / "final.ply")
        rig_t = lr.build_layered_rig(v_t, frame_t, plan, tmp, front_t)
        part_nm = plan["parts"][0]["name"]
        _, _, _, op_full = lr.compose_pose_cloud(rig_t, frame_t, front_t, {})
        _, _, _, op_hidden = lr.compose_pose_cloud(rig_t, frame_t, front_t, {}, hide_parts=[part_nm])
        assert (op_full > 0.1).sum() > (op_hidden > 0.1).sum(), f"hide_parts did not hide rigid part {part_nm}"

        print("PASS: select_parts, 4-mode cages, surface eyes, v1/ export, QA sheets, MP4, guards, hide_parts")


if __name__ == "__main__":
    main()
