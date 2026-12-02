#!/usr/bin/env python3
"""Attach a beveled rocky circular miniature base to a 3D-printable Z-up STL via Blender Exact Boolean Union.

Preserves 100% of the character's original high-res mesh detail (no global voxel remesh blur)
while producing a single watertight, Z=0-grounded solid STL + preview GLB.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def find_blender() -> Path:
    base = Path(r"C:\Program Files\Blender Foundation")
    if base.exists():
        cands = sorted(base.glob("Blender */blender.exe"), reverse=True)
        if cands:
            return cands[0]
    raise FileNotFoundError("Blender executable not found under C:\\Program Files\\Blender Foundation")


def read_stl_bounds(stl_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read binary STL vertex bounds and foot-level (bottom 6% height) XY center & radius."""
    raw = stl_path.read_bytes()
    n_tri = struct.unpack_from("<I", raw, 80)[0]
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(raw, dtype=dt, offset=84, count=n_tri)
    pts = arr["v"].reshape(-1, 3)
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    h = float(bmax[2] - bmin[2])
    foot_pts = pts[pts[:, 2] <= bmin[2] + 0.06 * h]
    foot_xy_center = 0.5 * (foot_pts[:, :2].min(axis=0) + foot_pts[:, :2].max(axis=0))
    foot_r = float(np.max(np.linalg.norm(foot_pts[:, :2] - foot_xy_center[None, :], axis=1)))
    return bmin, bmax, np.array([foot_xy_center[0], foot_xy_center[1], foot_r], dtype=np.float64)


def build_rocky_plinth_stl(
    out_stl: Path,
    cx: float,
    cy: float,
    radius_mm: float,
    height_mm: float = 6.5,
    bevel_mm: float = 2.0,
    relief_mm: float = 1.4,
    n_ang: int = 96,
    n_rad: int = 24,
) -> None:
    """Build a watertight beveled wargaming circular base with sculpted rocky top relief (Z=0 flat bottom)."""
    r_bot = radius_mm
    r_top = radius_mm - bevel_mm
    angles = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)

    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []

    # 0: bottom center (Z=0)
    verts.append([cx, cy, 0.0])
    # 1..n_ang: bottom outer rim (Z=0)
    bot_ring = len(verts)
    for a in angles:
        verts.append([cx + r_bot * math.cos(a), cy + r_bot * math.sin(a), 0.0])

    # Top concentric rings from outer rim (r_top) inward to center
    def rock_z(x: float, y: float, r_norm: float) -> float:
        # Smooth organic rocky terrain relief that fades cleanly to 0 at the beveled rim edge!
        edge_fade = math.sin(min(max(1.0 - r_norm, 0.0), 1.0) * math.pi * 0.5) ** 1.3
        n1 = math.sin(x * 0.24 + 0.4) * math.cos(y * 0.22 - 0.7)
        n2 = 0.55 * math.sin((x + y) * 0.43 + 1.2)
        n3 = 0.30 * math.cos((x - 1.3 * y) * 0.72)
        h = (0.5 + 0.5 * (0.55 * n1 + 0.30 * n2 + 0.15 * n3))
        return height_mm + relief_mm * h * edge_fade

    ring_starts = []
    for ir in range(n_rad):
        rn = 1.0 - (ir / float(n_rad))  # 1.0 (outer) -> >0
        rad = r_top * rn
        ring_starts.append(len(verts))
        for a in angles:
            x = cx + rad * math.cos(a)
            y = cy + rad * math.sin(a)
            verts.append([x, y, rock_z(x, y, rn)])

    top_center = len(verts)
    verts.append([cx, cy, rock_z(cx, cy, 0.0)])

    # Bottom cap (outward normal = -Z)
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        faces.append((0, bot_ring + ni, bot_ring + i))

    # Beveled side wall (bot_ring -> ring_starts[0], outward normal)
    top0 = ring_starts[0]
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        faces.append((bot_ring + i, bot_ring + ni, top0 + ni))
        faces.append((bot_ring + i, top0 + ni, top0 + i))

    # Top rocky rings (ring_starts[ir] -> ring_starts[ir+1], outward normal = +Z)
    for ir in range(n_rad - 1):
        r0, r1 = ring_starts[ir], ring_starts[ir + 1]
        for i in range(n_ang):
            ni = (i + 1) % n_ang
            faces.append((r0 + i, r0 + ni, r1 + ni))
            faces.append((r0 + i, r1 + ni, r1 + i))

    # Innermost top cap to top_center
    rlast = ring_starts[-1]
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        faces.append((rlast + i, rlast + ni, top_center))

    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    tris = v[f]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)

    dt = np.dtype([("n", "<f4", (3,)), ("v0", "<f4", (3,)), ("v1", "<f4", (3,)), ("v2", "<f4", (3,)), ("attr", "<u2")])
    arr = np.empty(len(f), dtype=dt)
    arr["n"], arr["v0"], arr["v1"], arr["v2"], arr["attr"] = nrm, tris[:, 0], tris[:, 1], tris[:, 2], 0
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    with out_stl.open("wb") as fh:
        fh.write(b"Rocky Miniature Base (gs-to-mesh)".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        fh.write(arr.tobytes())


BLENDER_UNION_SCRIPT = r'''
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
char_stl, base_stl, out_stl, out_glb, z_lift_mm = argv[0], argv[1], argv[2], argv[3], float(argv[4])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.stl_import(filepath=char_stl)
char_obj = bpy.context.active_object
char_obj.name = "Character"
char_obj.location.z += z_lift_mm
bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

bpy.ops.wm.stl_import(filepath=base_stl)
base_obj = bpy.context.active_object
base_obj.name = "Base"

# Exact Boolean Union preserves 100% of character vertices/details outside the foot-base seam!
mod = char_obj.modifiers.new(name="UnionBase", type="BOOLEAN")
mod.operation = "UNION"
mod.solver = "EXACT"
mod.object = base_obj
bpy.context.view_layer.objects.active = char_obj
bpy.ops.object.modifier_apply(modifier=mod.name)

bpy.data.objects.remove(base_obj, do_unlink=True)

# Export Z-up mm STL for 3D printing
bpy.ops.object.select_all(action="DESELECT")
char_obj.select_set(True)
bpy.context.view_layer.objects.active = char_obj
bpy.ops.wm.stl_export(filepath=out_stl, export_selected_objects=True)

# Also export Y-up meter-scaled GLB for vork clay preview (1mm -> 0.001m)
bpy.ops.object.shade_smooth()
char_obj.scale = (0.001, 0.001, 0.001)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
bpy.ops.export_scene.gltf(filepath=out_glb, use_selection=True, export_format="GLB", export_yup=True)
print(f"UNION_OK verts={len(char_obj.data.vertices)} faces={len(char_obj.data.polygons)}")
'''


def attach_base(
    src_stl: Path,
    out_stl: Path,
    out_glb: Path,
    *,
    radius_mm: float = 0.0,
    height_mm: float = 6.5,
    bevel_mm: float = 2.0,
    relief_mm: float = 1.4,
    sink_mm: float = 0.8,
) -> dict:
    bmin, bmax, foot_info = read_stl_bounds(src_stl)
    cx, cy, foot_r = float(foot_info[0]), float(foot_info[1]), float(foot_info[2])
    r_mm = radius_mm if radius_mm > 0.0 else math.ceil(foot_r + 10.0)
    z_lift = height_mm - sink_mm - float(bmin[2])

    blender = find_blender()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_stl = td_p / "base.stl"
        py_p = td_p / "union.py"
        build_rocky_plinth_stl(base_stl, cx, cy, r_mm, height_mm=height_mm, bevel_mm=bevel_mm, relief_mm=relief_mm)
        py_p.write_text(BLENDER_UNION_SCRIPT, encoding="utf-8")
        out_stl.parent.mkdir(parents=True, exist_ok=True)
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [str(blender), "--background", "--python", str(py_p), "--", str(src_stl), str(base_stl), str(out_stl), str(out_glb), str(z_lift)],
            check=True, capture_output=True, text=True,
        )

    nbmin, nbmax, _ = read_stl_bounds(out_stl)
    dims = (nbmax - nbmin).tolist()
    report = {
        "source_stl": str(src_stl),
        "output_stl": str(out_stl),
        "output_glb": str(out_glb),
        "base_radius_mm": r_mm,
        "base_height_mm": height_mm,
        "dims_mm": [round(x, 2) for x in dims],
        "z_min_mm": round(float(nbmin[2]), 4),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach a beveled rocky circular miniature base to a printable STL.")
    ap.add_argument("--stl", type=Path, required=True)
    ap.add_argument("--out-stl", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--radius-mm", type=float, default=0.0, help="Base radius in mm (0 = auto foot_radius + 10mm).")
    ap.add_argument("--height-mm", type=float, default=6.5)
    ap.add_argument("--bevel-mm", type=float, default=2.0)
    ap.add_argument("--relief-mm", type=float, default=1.4)
    ap.add_argument("--sink-mm", type=float, default=0.8)
    args = ap.parse_args()
    attach_base(
        args.stl, args.out_stl, args.out_glb,
        radius_mm=args.radius_mm, height_mm=args.height_mm,
        bevel_mm=args.bevel_mm, relief_mm=args.relief_mm, sink_mm=args.sink_mm,
    )


if __name__ == "__main__":
    main()
