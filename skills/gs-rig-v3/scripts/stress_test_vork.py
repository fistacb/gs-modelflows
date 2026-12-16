"""Reusable 18-second (24fps, 432-frame, 960x720) 6-regime GPU motion stress-test
for any gs-rig-v3 character using vork GPU renderer.

Regimes:
  01 (0.0-3.0s)  FACE & NECK 3-AXIS (nod, yaw, tilt, 4-way gaze, blink, smile-wink, mouth)
  02 (3.0-6.0s)  ARM HIGH / ELBOW / WAVE (one-arm high, T-pose, elbow flex, wave)
  03 (6.0-9.0s)  TRUNK TWIST / BEND / BOW (twist, side-bend, deep bow, arch)
  04 (9.0-12.5s) WALK CYCLE 0->90 deg (opposite arm-leg swing, natural knee swing, pelvis bob)
  05 (12.5-15.5s) SQUAT & ONE-LEG LIFT (deep squat with grounded feet + one-leg balance)
  06 (15.5-18.0s) COMBINED & 360 TURNTABLE (combined pose + full 360 orbit)

Usage:
  python stress_test_vork.py <v3_model_dir> <out_dir> --plan <rig_plan.json> [--auto-repair]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import layered_rig as lr

# Optional workspace helpers for vork batch rendering & fast binary PLY saving
for extra in (
    r"D:\gs-modelflows\skills\gs-modeling-v2\scripts",
    r"D:\3dgs-doll-poc\work\blacksmith_pilot",
):
    if Path(extra).is_dir() and extra not in sys.path:
        sys.path.insert(0, extra)
import vork_render as vr
import build_stage as bs


def smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def evaluate_stress_frame(t: float, ls: float = 1.0, eye_gaze_amp: float = 5.0):
    """Return (seg_name, base_rots, z_offset_v1, gaze, bl_r, bl_l, st_r, st_l, mouth_open, cam_dict)."""
    base_rots = {}
    z_off = 0.0
    gaze = (0.0, 0.0)
    bl_r = bl_l = 0.0
    st_r = st_l = "neutral"
    mouth_open = 1.0
    breath = math.sin(2.0 * math.pi * t * 0.45)

    if t < 3.0:
        # 01: FACE & NECK 3-AXIS
        u = t / 3.0
        seg = "01 FACE & NECK 3-AXIS"
        pull = smoothstep(0.74, 1.0, u)
        cam_target = [0.0, 0.865 * (1.0 - pull) + 0.50 * pull, 0.0]
        cam_dist = 0.60 * (1.0 - pull) + 2.05 * pull
        cam_yaw = 16.0 * math.sin(2.0 * math.pi * u * 0.8)
        cam_pitch = 3.0

        # Neck 3-axis: yaw -> nod -> tilt
        h_yaw = 16.0 * math.sin(2.0 * math.pi * u * 1.0)
        h_pitch = 10.0 * math.sin(2.0 * math.pi * max(0.0, u - 0.25) * 1.3) if u > 0.25 else 0.0
        h_roll = 10.0 * math.sin(2.0 * math.pi * max(0.0, u - 0.50) * 1.5) if u > 0.50 else 0.0
        base_rots = {
            "head": [h_pitch, h_yaw, h_roll],
            "chest": [0.8 * breath, 0.15 * h_yaw, 0.0],
        }
        gaze = (
            eye_gaze_amp * math.sin(2.0 * math.pi * u * 1.4),
            0.35 * eye_gaze_amp * math.sin(2.0 * math.pi * u * 2.0),
        )
        bl_both = math.exp(-((t - 0.85) / 0.08) ** 2)
        wink_l = math.exp(-((t - 1.85) / 0.15) ** 2)
        bl_r = bl_both
        bl_l = max(bl_both, wink_l)
        if wink_l > 0.25:
            st_l = "smile"
        mouth_open = 0.15 + 0.85 * (0.5 + 0.5 * math.cos(2.0 * math.pi * t * 1.3))

    elif t < 6.0:
        # 02: ARM HIGH / ELBOW / WAVE
        u = (t - 3.0) / 3.0
        seg = "02 ARM HIGH / ELBOW / WAVE"
        # Phase A (0..0.45): right arm high + elbow flex; Phase B (0.45..1.0): both arms out + wave
        lift_r = smoothstep(0.0, 0.18, u) * (1.0 - smoothstep(0.86, 1.0, u))
        lift_l = smoothstep(0.32, 0.50, u) * (1.0 - smoothstep(0.86, 1.0, u))
        wave_env = smoothstep(0.42, 0.54, u) * (1.0 - smoothstep(0.80, 0.90, u))
        wv = math.sin(2.0 * math.pi * (t - 3.0) * 2.2) * wave_env
        flex = math.sin(math.pi * max(0.0, min(1.0, (u - 0.12) / 0.30)))
        base_rots = {
            "chest": [-3.0 * lift_r, 6.0 * flex, 2.0 * wv],
            "head": [-2.0 * lift_r, 8.0 * wave_env, 4.0 * wv],
            "shoulder_R": [10.0 * flex, 0.0, 62.0 * lift_r + 12.0 * wv],
            "elbow_R": [-18.0 * flex, 0.0, 16.0 * lift_r + 22.0 * flex + 16.0 * wv],
            "shoulder_L": [6.0 * lift_l, 0.0, -58.0 * lift_l],
            "elbow_L": [-10.0 * lift_l, 0.0, -14.0 * lift_l],
        }
        if wave_env > 0.25:
            gaze = (0.5 * eye_gaze_amp * wv, 0.0)
        cam_target = [0.0, 0.52, 0.0]
        cam_dist = 2.08
        cam_yaw = -18.0 * math.sin(math.pi * u)
        cam_pitch = 4.0

    elif t < 9.0:
        # 03: TRUNK TWIST / BEND / BOW (-X on upward chest/head = forward bow!)
        u = (t - 6.0) / 3.0
        seg = "03 TRUNK TWIST / BEND / BOW"
        tw = math.sin(2.0 * math.pi * min(u / 0.36, 1.0)) if u < 0.36 else 0.0
        sb = math.sin(2.0 * math.pi * max(0.0, min((u - 0.34) / 0.32, 1.0))) if 0.34 <= u < 0.66 else 0.0
        bow = math.sin(math.pi * max(0.0, min((u - 0.64) / 0.34, 1.0))) if u >= 0.64 else 0.0
        base_rots = {
            "chest": [-26.0 * bow, 26.0 * tw, 13.0 * sb],
            "head": [-12.0 * bow, -10.0 * tw, -6.0 * sb],
            "shoulder_R": [14.0 * bow, 0.0, 10.0 * max(0.0, sb) + 6.0 * bow],
            "shoulder_L": [14.0 * bow, 0.0, -10.0 * max(0.0, -sb) - 6.0 * bow],
        }
        if 7.4 <= t < 7.64:
            bl_r = bl_l = math.sin((t - 7.4) / 0.24 * math.pi)
        cam_target = [0.0, 0.50, 0.0]
        cam_dist = 2.05
        cam_yaw = 28.0 * smoothstep(0.55, 0.95, u)
        cam_pitch = 5.0

    elif t < 12.5:
        # 04: WALK CYCLE 0->90 deg (+X on downward limb = forward; -X on knee = natural backward bend!)
        u = (t - 9.0) / 3.5
        seg = "04 WALK CYCLE (0->90 deg)"
        env = smoothstep(0.0, 0.10, u) * (1.0 - smoothstep(0.90, 1.0, u))
        ph = 2.0 * math.pi * (t - 9.0) * 1.25  # ~4.4 natural strides
        s = math.sin(ph) * env
        c = math.cos(ph) * env
        # +X on hip = thigh forward; -X on knee = shin bends backward (anatomical!)
        hip_r = +20.0 * ls * s
        hip_l = -20.0 * ls * s
        # Knee flexes backward (-X) during back-to-front swing (when cos(ph) > 0 for R, < 0 for L), plus soft stance bend
        knee_r = -(34.0 * max(0.0, +c) + 8.0 * env) * ls
        knee_l = -(34.0 * max(0.0, -c) + 8.0 * env) * ls
        # Opposite arm swing: when right leg swings forward (s > 0, hip_r > 0), right arm swings BACK (-X) & left arm FORWARD (+X)
        sh_r = -18.0 * s
        sh_l = +18.0 * s
        el_r = +14.0 * max(0.0, -s) + 6.0 * env
        el_l = +14.0 * max(0.0, +s) + 6.0 * env
        z_off = -0.012 * abs(s)
        base_rots = {
            "pelvis": [-2.0 * env, -5.0 * s, -2.0 * s],
            "chest": [-3.0 * env, +7.0 * s, +2.0 * s],
            "head": [+2.0 * env, -3.0 * s, 0.0],
            "hip_R": [hip_r, 0.0, 0.0],
            "knee_R": [knee_r, 0.0, 0.0],
            "hip_L": [hip_l, 0.0, 0.0],
            "knee_L": [knee_l, 0.0, 0.0],
            "shoulder_R": [sh_r, 0.0, 4.0 * env],
            "elbow_R": [el_r, 0.0, 0.0],
            "shoulder_L": [sh_l, 0.0, -4.0 * env],
            "elbow_L": [el_l, 0.0, 0.0],
        }
        if 10.6 <= t < 10.84:
            bl_r = bl_l = math.sin((t - 10.6) / 0.24 * math.pi)
        cam_target = [0.0, 0.50, 0.0]
        cam_dist = 2.08
        cam_yaw = 28.0 * (1.0 - smoothstep(0.0, 0.15, u)) + 90.0 * smoothstep(0.10, 0.95, u)
        cam_pitch = 4.0

    elif t < 15.5:
        # 05: SQUAT & ONE-LEG LIFT (+X hip forward, -X knee backward, -X chest forward lean!)
        u = (t - 12.5) / 3.0
        seg = "05 SQUAT & ONE-LEG LIFT"
        sq = math.sin(math.pi * min(u / 0.50, 1.0)) if u < 0.50 else 0.0
        lift1 = math.sin(math.pi * max(0.0, min((u - 0.52) / 0.45, 1.0))) if u >= 0.52 else 0.0
        z_off = -0.105 * sq * ls
        base_rots = {
            "pelvis": [-8.0 * sq, 0.0, -4.0 * lift1],
            "chest": [-18.0 * sq, 0.0, 4.0 * lift1],
            "head": [+14.0 * sq, 0.0, 0.0],
            "hip_R": [+44.0 * sq * ls + 42.0 * lift1 * ls, 0.0, 0.0],
            "knee_R": [-66.0 * sq * ls - 58.0 * lift1 * ls, 0.0, 0.0],
            "hip_L": [+44.0 * sq * ls, 0.0, 0.0],
            "knee_L": [-66.0 * sq * ls, 0.0, 0.0],
            "shoulder_R": [+22.0 * sq, 0.0, 12.0 * sq + 28.0 * lift1],
            "elbow_R": [+18.0 * sq, 0.0, 8.0 * lift1],
            "shoulder_L": [+22.0 * sq, 0.0, -12.0 * sq - 28.0 * lift1],
            "elbow_L": [+18.0 * sq, 0.0, -8.0 * lift1],
        }
        cam_target = [0.0, 0.48, 0.0]
        cam_dist = 2.08
        cam_yaw = 90.0 * (1.0 - smoothstep(0.0, 0.25, u)) + 36.0 * smoothstep(0.0, 0.30, u) - 56.0 * smoothstep(0.50, 0.90, u)
        cam_pitch = 6.0

    else:
        # 06: COMBINED & 360 TURNTABLE
        u = (t - 15.5) / 2.5
        seg = "06 COMBINED & 360 TURNTABLE"
        comb = math.sin(math.pi * min(u / 0.35, 1.0)) if u < 0.35 else 0.0
        base_rots = {
            "chest": [-1.0 * breath, -10.0 * comb, 3.0 * comb],
            "head": [-1.5 * breath + 4.0 * comb, 10.0 * comb, 5.0 * comb],
            "shoulder_R": [+8.0 * comb, 0.0, 48.0 * comb],
            "elbow_R": [+12.0 * comb, 0.0, 14.0 * comb],
            "hip_R": [+14.0 * comb * ls, 0.0, 0.0],
            "knee_R": [-12.0 * comb * ls, 0.0, 0.0],
        }
        if comb > 0.3:
            bl_l = comb
            st_l = "smile"
        elif 17.0 <= t < 17.24:
            bl_r = bl_l = math.sin((t - 17.0) / 0.24 * math.pi)
        cam_target = [0.0, 0.50, 0.0]
        cam_dist = 2.08
        cam_yaw = -20.0 + 380.0 * u
        cam_pitch = 4.0

    cam = dict(target=cam_target, distance=cam_dist, yaw=cam_yaw, pitch=cam_pitch, fov=34.0)
    return seg, base_rots, z_off, gaze, bl_r, bl_l, st_r, st_l, mouth_open, cam


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="gs-modeling-v3 output directory (final.ply, qa.json, front.png)")
    ap.add_argument("out", type=Path, help="output directory for stress movie & diagnostics")
    ap.add_argument("--plan", type=Path, required=True, help="rig_plan.json")
    ap.add_argument("--auto-repair", action="store_true", help="apply gs-rig-v3 auto_repair_weights")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    out_dir = args.out
    frames_dir = out_dir / "ply_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    qa = json.loads((args.source / "qa.json").read_text(encoding="utf-8-sig"))
    frame = (np.array(qa["basis"], float), float(qa["pixels_per_unit"]), np.array(qa["origin"], float))
    front_rgb = np.asarray(Image.open(args.source / "front.png").convert("RGBA"), float)[:, :, :3] / 255.0
    v_orig = PlyData.read(str(args.source / "final.ply"))["vertex"].data.copy()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))

    rig = lr.build_layered_rig(v_orig, frame, plan, args.plan.parent, front_rgb)
    rep_info = lr.auto_repair_weights(rig) if args.auto_repair else None
    diag = lr.diagnose_rig(rig)
    print(
        f"Diagnostics: passed={diag.get('passed')}, worst_tear={diag.get('worst_tear_ratio')}, "
        f"rigid_drift={diag.get('max_rigid_drift', diag.get('rigid_drift'))}, "
        f"leg_bleed={diag.get('max_leg_bleed', diag.get('leg_bleed', 0.0))}",
        flush=True,
    )

    vis = rig["op"] > 0.15
    y_top, y_bot = [float(x) for x in np.percentile(rig["p"][vis, 1], [0.5, 99.5])]
    s_v1 = 1.0 / max(y_bot - y_top, 1e-6)
    cx = rig["center_x"]
    cz = float(np.median(rig["p"][vis, 2]))
    M_v1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], float)
    ls = float(rig.get("leg_scale", 1.0))

    eye_gaze_amp = 4.5
    if rig.get("eye_bundle") and rig["eye_bundle"].get("specs"):
        eye_gaze_amp = 0.36 * float(np.median([s["open_radii"][0] for s in rig["eye_bundle"]["specs"]]))

    def to_v1_pts(pts):
        return np.column_stack([(pts[:, 0] - cx) * s_v1, -(pts[:, 2] - cz) * s_v1, (y_bot - pts[:, 1]) * s_v1])

    dur = 18.0
    n_frames = int(args.fps * dur)
    print(f"Generating {n_frames} posed PLY frames ({dur:.1f}s @ {args.fps}fps)...", flush=True)

    shots = []
    hud_labels = []
    for fi in range(n_frames):
        t = fi / args.fps
        seg, base_rots, z_off, gaze, bl_r, bl_l, st_r, st_l, mouth_open, cam = evaluate_stress_frame(t, ls=ls, eye_gaze_amp=eye_gaze_amp)
        ply_path = frames_dir / f"f_{fi:04d}.ply"
        if not ply_path.exists():
            rots = lr.default_secondary_rots(rig, base_rots)
            p_c, cov_c, rgb_c, op_c = lr.compose_pose_cloud(
                rig, frame, front_rgb, rots, gaze=gaze,
                blink_R=bl_r, blink_L=bl_l, blink_style_R=st_r, blink_style_L=st_l,
                mouth_open=mouth_open,
            )
            p_v1 = to_v1_pts(p_c)
            if abs(z_off) > 1e-6:
                p_v1[:, 2] += z_off
            cov_v1 = (s_v1 ** 2) * (M_v1 @ cov_c @ M_v1.T)
            vals, vecs = np.linalg.eigh(cov_v1)
            vals = np.maximum(vals, 1e-10)
            vecs[:, :, 0] *= np.linalg.det(vecs)[:, None]
            sc_v1 = np.sqrt(vals)
            bs.save_ply_arrays(ply_path, p_v1, rgb_c, op_c, sc_v1, vecs)

        shots.append({"is_z_up": True, "plys": [ply_path], **cam})
        hud_labels.append(f"{seg}  |  t={t:5.2f}s  |  yaw={cam['yaw'] % 360:5.1f} deg")

    print(f"Rendering {n_frames} frames ({args.width}x{args.height}) via vork GPU...", flush=True)
    rendered = []
    chunk = 48
    for b in range(0, n_frames, chunk):
        res = vr.render_batch_vork(
            out_dir / f"_vork_b{b // chunk}",
            shots[b:b + chunk],
            width=args.width,
            height=args.height,
            background=[0.93, 0.93, 0.94],
            profile="std/draft",
        )
        rendered.extend(res)
        print(f"  vork chunk {b}..{b + len(res) - 1} done", flush=True)

    mp4_path = out_dir / "stress_test_18s.mp4"
    enc = imageio_ffmpeg.write_frames(
        str(mp4_path), (args.width, args.height), fps=args.fps, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=2,
        output_params=["-movflags", "+faststart", "-crf", "18"],
    )
    enc.send(None)
    try:
        for fi, item in enumerate(rendered):
            img_path = item["color"] if isinstance(item, dict) else item
            im = Image.open(img_path).convert("RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([(0, 0), (args.width, 28)], fill=(32, 51, 66))
            draw.text((12, 7), hud_labels[fi], fill=(255, 255, 255))
            enc.send(im.tobytes())
    finally:
        enc.close()

    # 18-frame contact sheet (3 frames per regime)
    pick_ts = [0.85, 1.85, 2.75, 3.8, 4.9, 5.6, 6.7, 7.6, 8.5, 9.8, 10.9, 11.9, 13.25, 14.3, 14.9, 16.0, 16.9, 17.7]
    tw, th = 320, 240
    sheet = Image.new("RGB", (6 * tw, 3 * th), "#203342")
    for k, ts in enumerate(pick_ts):
        fi = min(n_frames - 1, int(round(ts * args.fps)))
        img_path = rendered[fi]["color"] if isinstance(rendered[fi], dict) else rendered[fi]
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle([(0, 0), (args.width, 36)], fill=(32, 51, 66))
        draw.text((12, 10), hud_labels[fi], fill=(255, 255, 255))
        r_i, c_i = divmod(k, 6)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (c_i * tw, r_i * th))
    sheet_path = out_dir / "stress_contact_sheet.png"
    sheet.save(sheet_path)

    # 6 zoomed-in audit cuts for rapid defect inspection
    audit_picks = [
        (int(round(1.85 * args.fps)),  (240, 28, 720, 508), "01_face_wink_neck"),
        (int(round(4.90 * args.fps)),  (210, 60, 750, 600), "02_arms_high_wave"),
        (int(round(8.50 * args.fps)),  (240, 60, 720, 640), "03_trunk_bow"),
        (int(round(10.90 * args.fps)), (250, 70, 710, 670), "04_walk_stride"),
        (int(round(13.25 * args.fps)), (240, 100, 720, 680), "05_deep_squat"),
        (int(round(16.90 * args.fps)), (250, 60, 710, 680), "06_back_360"),
    ]
    aw, ah = 360, 360
    audit = Image.new("RGB", (3 * aw, 2 * (ah + 22)), "#203342")
    apen = ImageDraw.Draw(audit)
    for k, (fi, box, name) in enumerate(audit_picks):
        fi = min(n_frames - 1, fi)
        img_path = rendered[fi]["color"] if isinstance(rendered[fi], dict) else rendered[fi]
        im = Image.open(img_path).convert("RGB").crop(box).resize((aw, ah), Image.LANCZOS)
        r_i, c_i = divmod(k, 3)
        left, top = c_i * aw, r_i * (ah + 22)
        apen.text((left + 8, top + 4), f"{name} (f={fi})", fill="white")
        audit.paste(im, (left, top + 22))
    audit_path = out_dir / "stress_audit_6cuts.png"
    audit.save(audit_path)

    report = dict(
        source=str(args.source),
        plan=str(args.plan),
        frames=n_frames,
        fps=args.fps,
        resolution=[args.width, args.height],
        auto_repair=rep_info,
        diagnostics=diag,
        mp4=str(mp4_path),
        contact_sheet=str(sheet_path),
        audit_sheet=str(audit_path),
    )
    (out_dir / "stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE -> {mp4_path} ({mp4_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
