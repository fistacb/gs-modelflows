#!/usr/bin/env python3
"""Shared headless Vulkan 3DGS rendering helper powered by `vork` (voyager-so/vork).

Replaces browser/Spark and Blender rendering for:
  - gs-modeling (`render_views.py`)
  - gs-to-sprite (`render_hd2d_sprites.py` -- 1-pass transparent RGBA + optional depth map)
  - gs-stage (`assemble_stage.py` / `render_stage_walk.py`)

Uses a single `vork render` invocation per batch via `active: [i, i+1)` frame slicing,
keeping GPU pipeline setup amortized to ~1-2s total per batch.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

DEFAULT_VORK_CANDIDATES = (
    # A vork folder next to this repository.
    Path(__file__).resolve().parents[2] / "vork" / "vork.exe",
    Path(__file__).resolve().parents[2] / "vork" / "vork",
    Path.home() / ".local" / "bin" / "vork.exe",
    Path.home() / ".local" / "bin" / "vork",
)


def resolve_vork_exe(explicit: str | Path | None = None) -> Path | None:
    """Locate the `vork` executable from explicit path, VORK_BIN, known tools dir, or PATH."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    env_bin = os.environ.get("VORK_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    for cand in DEFAULT_VORK_CANDIDATES:
        if cand.exists():
            return cand
    found = shutil.which("vork")
    return Path(found) if found else None


def build_vork_env(vork_exe: Path) -> dict[str, str]:
    """Build environment variables with update-notifier disabled and cache kept alongside tools/vork_cache."""
    env = os.environ.copy()
    env.setdefault("VORK_NO_UPDATE_NOTIFIER", "1")
    if "VORK_CACHE_DIR" not in env:
        cache_dir = vork_exe.parent.parent / "vork_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        env["VORK_CACHE_DIR"] = str(cache_dir)
    return env


def hex_to_linear_rgb(hex_color: str) -> list[float]:
    """Convert `#RRGGBB` sRGB hex string to linear Rec.709 RGB list."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return [0.05, 0.05, 0.07]
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]


def fov_to_lens_mm(fov_deg: float, sensor_height_mm: float = 24.0) -> float:
    """Convert vertical FOV (degrees) to Blender/vork physical lens focal length (mm)."""
    half_rad = math.radians(max(min(fov_deg, 170.0), 0.5) * 0.5)
    return float(sensor_height_mm / (2.0 * math.tan(half_rad)))


def orbit_camera_pos(target_yup: Sequence[float], distance: float, yaw_deg: float, pitch_deg: float) -> list[float]:
    """Compute Y-up right-handed camera position looking at `target_yup` from `(yaw_deg, pitch_deg)`."""
    az = math.radians(yaw_deg)
    el = math.radians(pitch_deg)
    dx = distance * math.sin(az) * math.cos(el)
    dy = distance * math.sin(el)
    dz = distance * math.cos(az) * math.cos(el)
    return [float(target_yup[0] + dx), float(target_yup[1] + dy), float(target_yup[2] + dz)]


def render_batch_vork(
    work_dir: Path,
    shots: list[dict],
    *,
    width: int = 512,
    height: int = 512,
    background: str | list[float] = "transparent",
    profile: str = "std/draft",
    channels: Sequence[str] = ("color",),
    samples: int | None = None,
    denoise: bool | None = None,
    png_depth: int | None = None,
    vork_exe: str | Path | None = None,
) -> list[dict[str, Path]]:
    """Render N shots in a single `vork render` invocation.

    Each shot dict supports:
      - `plys`: list[Path] (3DGS .ply files visible on this frame)
      - `is_z_up`: bool (default True; rotates -90 deg around X to Y-up)
      - `target`: [x, y, z] in Y-up coordinates
      - `distance`: float
      - `yaw`: float (degrees, 0 = front +Z looking toward -Z)
      - `pitch`: float (degrees, positive = looking down from above)
      - `fov`: float (vertical FOV degrees)
      - `clip_end`: float (optional, default 200.0)

    Returns a list of dicts (one per shot) mapping channel name -> output PNG Path.
    """
    exe = resolve_vork_exe(vork_exe)
    if exe is None:
        raise FileNotFoundError("vork executable not found (set VORK_BIN, add vork to PATH, or place a vork folder next to the repository)")

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_frames_dir = work_dir / "frames_out"
    if out_frames_dir.exists():
        shutil.rmtree(out_frames_dir)
    out_frames_dir.mkdir(parents=True, exist_ok=True)

    # Resolve background
    if isinstance(background, str):
        if background == "transparent" or background == "environment":
            bg_val: str | list[float] = background
        else:
            bg_val = hex_to_linear_rgb(background)
    else:
        bg_val = [float(c) for c in background]

    n_shots = len(shots)
    if n_shots == 0:
        return []

    # Cache unique PLY files into work_dir/assets so scene.json uses clean relative paths
    assets_dir = work_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    ply_rel_cache: dict[Path, str] = {}

    def stage_ply(p: Path) -> str:
        rp = Path(p).resolve()
        if rp not in ply_rel_cache:
            # Prefer relative path if on same drive and clean, otherwise symlink/copy into assets/
            try:
                rel = os.path.relpath(rp, work_dir).replace("\\", "/")
                if not rel.startswith("../../../.."):
                    ply_rel_cache[rp] = rel
                    return rel
            except ValueError:
                pass
            dst = assets_dir / f"a{len(ply_rel_cache):04d}_{rp.name}"
            if not dst.exists():
                shutil.copy2(rp, dst)
            ply_rel_cache[rp] = f"assets/{dst.name}"
        return ply_rel_cache[rp]

    # Build camera animation tracks (step-interpolated per frame so 1 camera drives all N shots!)
    # If FOV varies across shots, we can switch cameras via active windows or use lens track;
    # using a single camera with lens track + translation/target via named target node is clean & exact.
    cam_pos_keys = []
    tgt_pos_keys = []
    lens_keys = []
    max_clip_end = 200.0
    for i, sh in enumerate(shots):
        tgt = [float(v) for v in sh["target"]]
        pos = orbit_camera_pos(tgt, float(sh["distance"]), float(sh.get("yaw", 0.0)), float(sh.get("pitch", 0.0)))
        lens = fov_to_lens_mm(float(sh.get("fov", 35.0)), sensor_height_mm=24.0)
        cam_pos_keys.append([float(i), pos])
        tgt_pos_keys.append([float(i), tgt])
        lens_keys.append([float(i), lens])
        max_clip_end = max(max_clip_end, float(sh.get("clip_end", float(sh["distance"]) * 4.0 + 20.0)))

    materials: dict[str, dict] = {
        "cam_mat": {
            "program": "std/camera",
            "inputs": {
                "projection": "persp",
                "fit": "vertical",
                "sensor_width": 36.0,
                "sensor_height": 24.0,
                "lens": lens_keys[0][1],
                "clip_start": 0.05,
                "clip_end": max_clip_end,
                "use_dof": False,
            },
        }
    }
    scene_anim: list[dict] = []
    if any(abs(k[1] - lens_keys[0][1]) > 1e-4 for k in lens_keys):
        scene_anim.append({
            "tracks": [
                {"path": ["materials", "cam_mat", "inputs", "lens"], "interpolation": "STEP", "keys": lens_keys}
            ]
        })

    nodes: list[dict] = [
        {
            "name": "cam_target",
            "type": "node",
            "translation": tgt_pos_keys[0][1],
            "animation": [
                {
                    "tracks": [
                        {"path": ["translation"], "interpolation": "STEP", "keys": tgt_pos_keys}
                    ]
                }
            ],
        },
        {
            "name": "cam",
            "type": "camera",
            "translation": cam_pos_keys[0][1],
            "target": "cam_target",
            "material": "cam_mat",
            "animation": [
                {
                    "tracks": [
                        {"path": ["translation"], "interpolation": "STEP", "keys": cam_pos_keys},
                    ]
                }
            ],
        },
    ]

    # Group identical PLY paths across contiguous frames when possible, or emit active windows per unique PLY
    # For static single-PLY multi-angle batches, this emits just ONE asset node (super fast)!
    ply_windows: dict[tuple[str, bool], list[int]] = {}
    for i, sh in enumerate(shots):
        is_z_up = bool(sh.get("is_z_up", True))
        for p in sh["plys"]:
            rel = stage_ply(Path(p))
            ply_windows.setdefault((rel, is_z_up), []).append(i)

    asset_idx = 0
    for (rel, is_z_up), frame_indices in ply_windows.items():
        # Compress contiguous frame indices into [start, end) ranges
        ranges: list[tuple[int, int]] = []
        for fi in sorted(set(frame_indices)):
            if ranges and fi == ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], fi + 1)
            else:
                ranges.append((fi, fi + 1))

        rot_field = {"euler": [-math.pi * 0.5, 0.0, 0.0]} if is_z_up else [0.0, 0.0, 0.0, 1.0]
        if len(ranges) == 1 and ranges[0] == (0, n_shots):
            nodes.append({
                "name": f"splat_{asset_idx:04d}",
                "type": "asset",
                "file": rel,
                "rotation": rot_field,
            })
            asset_idx += 1
        elif len(ranges) == 1:
            nodes.append({
                "name": f"splat_{asset_idx:04d}",
                "type": "asset",
                "file": rel,
                "rotation": rot_field,
                "active": [float(ranges[0][0]), float(ranges[0][1])],
            })
            asset_idx += 1
        else:
            # Keyable boolean `visible` track on scene.animation (avoids self-clock active keying)
            node_name = f"splat_{asset_idx:04d}"
            active_set = set(frame_indices)
            kf = [[float(i), (i in active_set)] for i in range(n_shots)]
            nodes.append({
                "name": node_name,
                "type": "asset",
                "file": rel,
                "rotation": rot_field,
                "visible": (0 in active_set),
            })
            scene_anim.append({
                "tracks": [
                    {"path": ["nodes", node_name, "visible"], "interpolation": "STEP", "keys": kf}
                ]
            })
            asset_idx += 1

    scene = {
        "version": 2,
        "materials": materials,
        "animation": scene_anim,
        "render": {
            "resolution": [int(width), int(height)],
            "background": bg_val,
            "camera": "cam",
            "fps": 1,
            "duration": float(n_shots),
        },
        "nodes": nodes,
    }
    scene_path = work_dir / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

    cmd = [
        str(exe),
        "render",
        str(scene_path),
        "--out",
        str(out_frames_dir),
        "--frame-start",
        "0",
        "--frame-end",
        str(n_shots - 1),
        "--profile",
        profile,
        "--channels",
        ",".join(channels),
    ]
    if samples is not None:
        cmd.extend(["--set", f"samples={int(samples)}"])
    if denoise is not None:
        cmd.extend(["--set", f"denoise={'true' if denoise else 'false'}"])
    if png_depth in (8, 16):
        cmd.extend(["--png-depth", str(int(png_depth))])

    proc = subprocess.run(cmd, env=build_vork_env(exe), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"vork render failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    results: list[dict[str, Path]] = []
    for i in range(n_shots):
        stem = f"{i:06d}"
        entry: dict[str, Path] = {}
        for ch in channels:
            if ch == "color":
                entry["color"] = out_frames_dir / f"{stem}.png"
            else:
                entry[ch] = out_frames_dir / f"{stem}.{ch}.png"
        results.append(entry)
    return results
