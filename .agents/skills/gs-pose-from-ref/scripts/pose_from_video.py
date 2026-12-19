#!/usr/bin/env python3
"""Transfer a full motion clip from a reference video (MP4/WebM/GIF) onto a rigged 3DGS character (`v1/`).

Pipeline:
  1. Extract N frames from the reference video via FFmpeg (supports --start, --duration, --fps, --max-frames).
  2. Run GPU Keypoint R-CNN on every frame (single model load -> ~0.05s/frame) with border-crop rejection.
  3. Apply temporal Gaussian smoothing on 2D keypoints (eliminates frame-to-frame jitter & brief occlusions).
  4. Solve twist-free hierarchical Swing FK + Harmonic DQS per frame with smooth Z=0 grounding.
  5. Render a side-by-side comparison GIF `[Reference Video + Skeleton | Animated 3DGS]` via `vork`.
  6. Optional `--to-sprite`: feed the generated PLY sequence directly into `gs-to-sprite` (`vork` 1-pass RGBA + 16-bit depth/normal)
     to export a game-ready HD-2D transparent spritesheet & animated GIF!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

_HERE = Path(__file__).resolve().parent
_SHARED_DIR = next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file())
_GS_SPRITE_SCRIPTS = _HERE.parent.parent / "gs-to-sprite" / "scripts"
for _p in (_HERE, _SHARED_DIR, _GS_SPRITE_SCRIPTS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ply_io import read_ply, write_ply
from splat_ops import opaque_xyz, xyz_of
from harmonic_dqs import (
    build_fk_hierarchy,
    compute_fk_transforms,
    compute_harmonic_skin_weights,
    deform_dqs,
)
from camera_framing import framing
from vork_render import render_batch_vork, resolve_vork_exe
import pose_from_ref as pfr


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    *,
    fps: float = 10.0,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    max_frames: int = 24,
) -> list[Path]:
    """Extract RGB PNG frames from video using FFmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if duration_sec is not None and duration_sec > 0.0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend([
        "-vf", f"fps={fps:.3f},scale='min(720,iw)':-2",
        "-frames:v", str(int(max_frames)),
        str(out_dir / "frame_%04d.png"),
    ])
    subprocess.run(cmd, check=True)
    frames = sorted(out_dir.glob("frame_*.png"))
    if not frames:
        raise RuntimeError(f"FFmpeg extracted 0 frames from {video_path}")
    return frames


def detect_keypoints_sequence(
    frame_paths: list[Path],
    *,
    mirror: bool = False,
    smooth_sigma: float = 1.0,
) -> tuple[list[dict[str, tuple[float, float, float]]], tuple[int, int]]:
    """Run Keypoint R-CNN once over all extracted frames and apply confidence-weighted temporal smoothing."""
    if "TORCH_HOME" not in os.environ and Path(r"D:\3dgs-doll-poc\models").exists():
        cache_dir = Path(r"D:\3dgs-doll-poc\models\torch_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(cache_dir)

    import torch
    import torchvision
    from torchvision.transforms import functional as TF

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights)
    except Exception:
        model = torchvision.models.detection.keypointrcnn_resnet50_fpn(pretrained=True)
    model.eval().to(device)

    n_f = len(frame_paths)
    im0 = Image.open(frame_paths[0]).convert("RGB")
    w, h = im0.size

    xs = np.zeros((n_f, len(pfr.COCO_NAMES)), dtype=np.float64)
    ys = np.zeros((n_f, len(pfr.COCO_NAMES)), dtype=np.float64)
    cs = np.zeros((n_f, len(pfr.COCO_NAMES)), dtype=np.float64)

    prev_center = None
    for fi, fp in enumerate(frame_paths):
        im = Image.open(fp).convert("RGB")
        tensor = TF.to_tensor(im).to(device)
        with torch.no_grad():
            out = model([tensor])[0]

        scores = out["scores"].detach().cpu().numpy()
        boxes = out["boxes"].detach().cpu().numpy()
        kps = out["keypoints"].detach().cpu().numpy()
        kp_scores = out["keypoints_scores"].detach().cpu().numpy() if "keypoints_scores" in out else np.ones((len(scores), 17))

        if len(scores) == 0:
            if fi > 0:
                xs[fi], ys[fi], cs[fi] = xs[fi - 1], ys[fi - 1], cs[fi - 1] * 0.5
            continue

        # Track the primary subject consistently across frames (score * area * proximity to previous center)
        areas = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1.0)
        centers = np.column_stack([0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])])
        rank = scores * np.sqrt(areas / float(w * h))
        if prev_center is not None:
            dist_pen = np.exp(-np.linalg.norm(centers - prev_center[None, :], axis=1) / max(w * 0.45, 1.0))
            rank *= (0.35 + 0.65 * dist_pen)
        best_i = int(np.argmax(rank))
        prev_center = centers[best_i]

        for ji, name in enumerate(pfr.COCO_NAMES):
            x, y, vis = kps[best_i, ji]
            conf = float(1.0 / (1.0 + math.exp(-float(kp_scores[best_i, ji]) * 0.35))) if vis > 0 else 0.0
            if name.endswith(("_ankle", "_knee", "_wrist")):
                if y > h * 0.975 or y < h * 0.015 or x < w * 0.015 or x > w * 0.985:
                    conf = 0.0
            xs[fi, ji], ys[fi, ji], cs[fi, ji] = float(x), float(y), conf

    # Interpolate brief missing joints & apply temporal Gaussian smoothing
    if smooth_sigma > 0.0 and n_f >= 3:
        for ji in range(len(pfr.COCO_NAMES)):
            valid = cs[:, ji] > 0.25
            if valid.sum() >= 2:
                idx_all = np.arange(n_f, dtype=np.float64)
                x_interp = np.interp(idx_all, idx_all[valid], xs[valid, ji])
                y_interp = np.interp(idx_all, idx_all[valid], ys[valid, ji])
                xs[:, ji] = gaussian_filter1d(x_interp, sigma=smooth_sigma, mode="nearest")
                ys[:, ji] = gaussian_filter1d(y_interp, sigma=smooth_sigma, mode="nearest")
                cs[:, ji] = gaussian_filter1d(cs[:, ji], sigma=smooth_sigma * 0.7, mode="nearest")

    seq: list[dict[str, tuple[float, float, float]]] = []
    for fi in range(n_f):
        d = {name: (float(xs[fi, ji]), float(ys[fi, ji]), float(cs[fi, ji])) for ji, name in enumerate(pfr.COCO_NAMES)}
        if mirror:
            d = pfr.mirror_keypoints(d, w)
        seq.append(d)
    return seq, (w, h)


def main() -> None:
    ap = argparse.ArgumentParser(description="Transfer motion from a video clip onto a rigged 3DGS character.")
    ap.add_argument("--ref-video", type=Path, required=True, help="Input video file (MP4/WebM/MOV/GIF).")
    ap.add_argument("--char-v1", type=Path, required=True, help="Rigged gs-modeling v1/ directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    ap.add_argument("--fps", type=float, default=10.0, help="Frame sampling rate (default 10.0 fps).")
    ap.add_argument("--start", type=float, default=0.0, help="Clip start time in seconds.")
    ap.add_argument("--duration", type=float, default=None, help="Optional clip duration in seconds.")
    ap.add_argument("--max-frames", type=int, default=24, help="Maximum frames to transfer (default 24).")
    ap.add_argument("--strength", type=float, default=1.0, help="Pose rotation scale factor.")
    ap.add_argument("--depth-scale", type=float, default=0.55, help="Foreshortening 3D depth lift scale.")
    ap.add_argument("--smooth-sigma", type=float, default=1.1, help="Temporal keypoint smoothing sigma.")
    ap.add_argument("--mirror", action="store_true", help="Mirror motion left/right.")
    ap.add_argument("--yaw", type=float, default=0.0, help="Preview camera yaw angle in degrees.")
    ap.add_argument("--size", type=int, default=448, help="Preview panel size in px.")
    ap.add_argument("--to-sprite", action="store_true", help="Also export HD-2D transparent spritesheet & GIF via gs-to-sprite.")
    ap.add_argument("--sprite-size", type=int, default=128, help="Sprite tile size when --to-sprite is enabled.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract frames
    frames_dir = args.out_dir / "ref_frames"
    frame_paths = extract_video_frames(
        args.ref_video, frames_dir,
        fps=args.fps, start_sec=args.start, duration_sec=args.duration, max_frames=args.max_frames,
    )
    n_f = len(frame_paths)
    print(f"[pose_from_video] Extracted {n_f} frames from {args.ref_video.name}", flush=True)

    # 2. Detect & temporally smooth 2D keypoints across all frames
    kp_seq, _ = detect_keypoints_sequence(frame_paths, mirror=args.mirror, smooth_sigma=args.smooth_sigma)

    debug_dir = args.out_dir / "ref_skeleton_frames"
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_paths = []
    for fi, (fp, kps) in enumerate(zip(frame_paths, kp_seq)):
        dp = debug_dir / f"skel_{fi:04d}.png"
        pfr.draw_skeleton_debug(fp, kps, dp)
        debug_paths.append(dp)

    # 3. Load character rig & weights once, then deform all N frames
    src_ply = args.char_v1 / "master.ply"
    if not src_ply.exists():
        src_ply = args.char_v1 / "master_open.ply"
    data, _ = read_ply(src_ply)
    rig = json.loads((args.char_v1 / "rig_skeleton.json").read_text(encoding="utf-8"))
    bones = rig["bones"]
    order = build_fk_hierarchy(bones)

    xyz0 = xyz_of(data).astype(np.float64)
    rot0 = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], axis=1).astype(np.float64)
    sw_path = args.char_v1 / "skin_weights.npz"
    if sw_path.exists():
        sw = np.load(sw_path)
        if len(sw["weights"]) == len(xyz0):
            skin_bones = sw["bone_names"].tolist()
            weights = sw["weights"]
        else:
            skin_bones, weights = compute_harmonic_skin_weights(xyz0, bones, np.ones(len(xyz0), dtype=bool))
    else:
        skin_bones, weights = compute_harmonic_skin_weights(xyz0, bones, np.ones(len(xyz0), dtype=bool))

    ply_dir = args.out_dir / "posed_plys"
    ply_dir.mkdir(parents=True, exist_ok=True)
    posed_plys: list[Path] = []
    for fi, kps in enumerate(kp_seq):
        local_rots, _ = pfr.lift_2d_to_3d_pose(kps, bones, strength=args.strength, depth_scale=args.depth_scale)
        fk = compute_fk_transforms(bones, order, local_rots)
        xyz_p, rot_p = deform_dqs(xyz0, rot0, skin_bones, weights, fk, np.ones(len(xyz0), dtype=bool))
        fd = data.copy()
        fd["x"], fd["y"], fd["z"] = xyz_p[:, 0].astype(np.float32), xyz_p[:, 1].astype(np.float32), xyz_p[:, 2].astype(np.float32)
        op_xyz = opaque_xyz(fd)
        z_floor = float(np.percentile(op_xyz[:, 2], 0.5))
        fd["z"] = (fd["z"].astype(np.float64) - z_floor).astype(np.float32)
        fd["rot_0"], fd["rot_1"], fd["rot_2"], fd["rot_3"] = (
            rot_p[:, 0].astype(np.float32), rot_p[:, 1].astype(np.float32),
            rot_p[:, 2].astype(np.float32), rot_p[:, 3].astype(np.float32),
        )
        p = ply_dir / f"pose_{fi:04d}.ply"
        write_ply(p, fd)
        posed_plys.append(p)
    print(f"[pose_from_video] Deformed {n_f} 3DGS PLY frames", flush=True)

    # 4. Render side-by-side comparison GIF via vork (single batch invocation!)
    if resolve_vork_exe() is not None:
        frame_cam = framing(data)["full"]
        tx, ty_s, tz_s = frame_cam["target"]
        target_yup = [tx, -ty_s, -tz_s]
        dist = float(frame_cam["distance"]) * 1.15
        shots = [
            {"plys": [p], "is_z_up": True, "target": target_yup, "distance": dist, "yaw": args.yaw, "pitch": 0.0, "fov": 3.0}
            for p in posed_plys
        ]
        res = render_batch_vork(
            args.out_dir / "_vork_preview",
            shots,
            width=args.size,
            height=args.size,
            background="#1e1c26",
            profile="std/draft",
            channels=("color",),
        )
        gif_frames = []
        s = args.size
        for fi, (dp, r) in enumerate(zip(debug_paths, res)):
            ref_im = Image.open(dp).convert("RGB")
            left = Image.new("RGB", (s, s), (22, 22, 30))
            sc = min(s / ref_im.width, (s - 26) / ref_im.height)
            nw, nh = max(1, int(ref_im.width * sc)), max(1, int(ref_im.height * sc))
            left.paste(ref_im.resize((nw, nh), Image.Resampling.LANCZOS), ((s - nw) // 2, 26 + (s - 26 - nh) // 2))
            dr_l = ImageDraw.Draw(left)
            dr_l.rectangle([0, 0, s, 26], fill=(14, 16, 24))
            dr_l.text((8, 5), f"Reference Video (f{fi:02d})", fill=(255, 240, 200))

            right = Image.open(r["color"]).convert("RGB")
            dr_r = ImageDraw.Draw(right)
            dr_r.rectangle([0, 0, s, 26], fill=(14, 16, 24))
            dr_r.text((8, 5), f"3DGS Motion Transfer ({args.char_v1.parent.parent.name})", fill=(255, 255, 255))

            pair = Image.new("RGB", (s * 2, s))
            pair.paste(left, (0, 0))
            pair.paste(right, (s, 0))
            gif_frames.append(pair.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

        duration_ms = max(30, int(round(1000.0 / max(args.fps, 1.0))))
        gif_out = args.out_dir / "motion_transfer_preview.gif"
        gif_frames[0].save(gif_out, save_all=True, append_images=gif_frames[1:], duration=duration_ms, loop=0, optimize=False)
        print(f"[pose_from_video] Saved preview GIF -> {gif_out}", flush=True)

        # 5. Optional: convert the transferred motion directly into an HD-2D transparent sprite sheet & GIF!
        if args.to_sprite:
            import render_hd2d_sprites as rhs
            sp_shots = [
                {"plys": [p], "is_z_up": True, "target": [0.0, 0.55, 0.0], "distance": 7.1, "yaw": args.yaw, "pitch": 13.0, "fov": 11.0}
                for p in posed_plys
            ]
            sp_res = render_batch_vork(
                args.out_dir / "_vork_sprite",
                sp_shots,
                width=512,
                height=512,
                background="transparent",
                profile="std/draft",
                channels=("color",),
            )
            raw_rgba = [Image.open(r["color"]).convert("RGBA") for r in sp_res]
            bx0, by0, bx1, by1 = rhs.compute_global_bbox(raw_rgba)
            pad = 10
            bx0, by0 = max(0, bx0 - pad), max(0, by0 - pad)
            bx1, by1 = min(512, bx1 + pad), min(512, by1 + pad)
            unquant = [rhs.stylize_hd2d_sprite(im.crop((bx0, by0, bx1, by1)), canvas_size=args.sprite_size, outline=True) for im in raw_rgba]
            quant = rhs.quantize_sprite_sequence(unquant, num_colors=96)
            sheet = Image.new("RGBA", (args.sprite_size * n_f, args.sprite_size), (0, 0, 0, 0))
            for i, sp in enumerate(quant):
                sheet.paste(sp, (i * args.sprite_size, 0))
            sheet.save(args.out_dir / f"motion_spritesheet_{args.sprite_size}px.png")
            vis_scale = 2 if args.sprite_size <= 160 else 1
            rhs.save_transparent_gif(
                [sp.resize((args.sprite_size * vis_scale, args.sprite_size * vis_scale), Image.Resampling.NEAREST) for sp in quant],
                args.out_dir / f"motion_sprite_{args.sprite_size}px_transparent.gif",
                duration_ms=duration_ms,
            )
            print(f"[pose_from_video] Saved HD-2D motion spritesheet & transparent GIF!", flush=True)

    print(json.dumps({
        "ref_video": str(args.ref_video),
        "frames": n_f,
        "out_dir": str(args.out_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
