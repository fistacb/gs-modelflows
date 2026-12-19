#!/usr/bin/env python3
"""Extract a sharp, smooth, hole-free surface mesh from a 3DGS .ply via vork 36-view 16-bit depth TSDF Fusion.

Compared to direct 3D Gaussian density-field marching cubes, raytraced multi-view 16-bit depth TSDF Fusion
captures the exact visible front surface (sharper facial features, antlers, armor reliefs, and blades) while
Gaussian TSDF smoothing + volume-preserving Taubin mesh smoothing cleans up cloth/skirt noise and pinholes.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, percentile_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

_HERE = Path(__file__).resolve().parent
_SHARED_DIR = next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file())
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from ply_io import read_ply
from splat_ops import opaque_xyz
from vork_render import orbit_camera_pos, render_batch_vork


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iters: int = 8, lam: float = 0.45, mu: float = -0.47) -> np.ndarray:
    """Volume-preserving Taubin mesh smoothing (eliminates cloth/surface jitter without shrinking thin antlers/blades)."""
    v = verts.astype(np.float64, copy=True)
    n_v = len(v)
    f = faces.astype(np.int64)
    # Build symmetric vertex adjacency matrix
    i_idx = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j_idx = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    A = csr_matrix((np.ones(len(i_idx), dtype=np.float64), (i_idx, j_idx)), shape=(n_v, n_v))
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)

    for _ in range(iters):
        for factor in (lam, mu):
            avg = (A @ v) * inv_deg[:, None]
            v = v + factor * (avg - v)
    return v.astype(np.float32)


def keep_major_components(verts: np.ndarray, faces: np.ndarray, min_ratio: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Remove tiny floating dust islands while keeping main body + valid separate parts."""
    n_v = len(verts)
    f = faces.astype(np.int64)
    i_idx = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    j_idx = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    adj = csr_matrix((np.ones(len(i_idx), dtype=np.int8), (i_idx, j_idx)), shape=(n_v, n_v))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return verts, faces
    counts = np.bincount(labels)
    thresh = max(100, int(counts.max() * min_ratio))
    keep_v = counts[labels] >= thresh
    face_keep = keep_v[f[:, 0]] & keep_v[f[:, 1]] & keep_v[f[:, 2]]
    f_kept = f[face_keep]
    used_v = np.unique(f_kept)
    remap = np.full(n_v, -1, dtype=np.int64)
    remap[used_v] = np.arange(len(used_v), dtype=np.int64)
    return verts[used_v], remap[f_kept].astype(np.uint32)


def write_obj(verts: np.ndarray, faces: np.ndarray, out_obj: Path) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts]
    lines.extend(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    out_obj.write_text("".join(lines), encoding="ascii")


def write_glb_mesh(verts: np.ndarray, faces: np.ndarray, out_glb: Path, name: str = "VorkTSDFMesh") -> None:
    """Write a clean binary glTF 2.0 (.glb) triangle mesh with smooth vertex normals (Y-up)."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v, dtype=np.float32)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    pos_bytes, nrm_bytes, idx_bytes = v.tobytes(), vn.tobytes(), f.tobytes()
    bin_blob = pos_bytes + nrm_bytes + idx_bytes
    bin_blob += b"\x00" * ((4 - (len(bin_blob) % 4)) % 4)

    gltf = {
        "asset": {"version": "2.0", "generator": "gs-to-mesh/vork-tsdf"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "mode": 4}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(nrm_bytes), "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3", "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(vn), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": int(f.size), "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - (len(json_bytes) % 4)) % 4)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    )


def extract_tsdf_mesh(
    src_ply: Path,
    out_dir: Path,
    *,
    grid_res: int = 384,
    render_res: int = 1024,
    tsdf_sigma: float = 0.40,
    taubin_iters: int = 3,
    close_radius: int = 2,
    target_height_mm: float = 0.0,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    data, _ = read_ply(src_ply)
    op_xyz = opaque_xyz(data)
    yup_xyz = np.column_stack([op_xyz[:, 0], op_xyz[:, 2], -op_xyz[:, 1]])
    bmin = np.percentile(yup_xyz, 0.1, axis=0) - 0.04
    bmax = np.percentile(yup_xyz, 99.9, axis=0) + 0.04
    center = 0.5 * (bmin + bmax)
    span = bmax - bmin
    radius = float(np.linalg.norm(span) * 0.5)

    # 36 multi-elevation viewpoints (full 360 coverage + upper/lower rings + top crown)
    fov_deg = 32.0
    dist = radius / math.sin(math.radians(fov_deg * 0.5)) * 1.06
    views = (
        [(k * (360.0 / 16.0), 0.0) for k in range(16)]
        + [(k * (360.0 / 10.0) + 18.0, 32.0) for k in range(10)]
        + [(k * (360.0 / 6.0) + 30.0, -24.0) for k in range(6)]
        + [(k * 90.0 + 45.0, 62.0) for k in range(4)]
    )
    shots = [
        {
            "plys": [src_ply],
            "is_z_up": True,
            "target": center.tolist(),
            "distance": dist,
            "yaw": yaw,
            "pitch": pitch,
            "fov": fov_deg,
            "clip_end": dist + radius * 3.0,
        }
        for yaw, pitch in views
    ]

    vork_dir = out_dir / "_vork_36views"
    t_r0 = time.perf_counter()
    rendered = render_batch_vork(
        vork_dir,
        shots,
        width=render_res,
        height=render_res,
        background="transparent",
        profile="std/draft",
        channels=("color", "depth"),
        png_depth=16,
    )
    render_sec = time.perf_counter() - t_r0

    meta = json.loads((vork_dir / "frames_out" / "meta.json").read_text(encoding="utf-8"))
    depth_units = [float(f["depth_unit_m"]) for f in meta["frames"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = int(grid_res)
    voxel = float(span.max()) / float(N - 6)
    gmin = center - 0.5 * (N - 1) * voxel
    trunc = 3.2 * voxel

    fy = (render_res * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    fx = fy
    cx = (render_res - 1) * 0.5
    cy = (render_res - 1) * 0.5

    cam_data = []
    for i, ((yaw, pitch), rdict) in enumerate(zip(views, rendered)):
        cam_pos = np.array(orbit_camera_pos(center, dist, yaw, pitch), dtype=np.float32)
        fwd = (center - cam_pos).astype(np.float32)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        R = np.stack([right, up, fwd], axis=0).astype(np.float32)

        d_u16 = np.asarray(Image.open(rdict["depth"]), dtype=np.float32)
        d_m = (d_u16 * depth_units[i]).astype(np.float32)
        alpha = (np.asarray(Image.open(rdict["color"]).convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0).astype(np.float32)
        fg = (alpha >= 0.35) & (d_m > 0.05)
        # 25th-percentile 3x3 filter on foreground depth rejects deeper stochastic ray-punchthrough spikes
        # without eroding silhouettes or blurring sharp edges (lips, brow, armor reliefs, blades).
        d_inf = np.where(fg, d_m, 99.0).astype(np.float32)
        d_p25 = percentile_filter(d_inf, percentile=25, size=3)
        d_m = np.where(fg | ((alpha >= 0.50) & (d_p25 < 50.0)), np.where(d_p25 < 50.0, d_p25, d_m), 0.0).astype(np.float32)
        cam_data.append((
            torch.from_numpy(cam_pos).to(device),
            torch.from_numpy(R).to(device),
            torch.from_numpy(d_m).to(device),
            torch.from_numpy(alpha).to(device),
        ))

    t_f0 = time.perf_counter()
    tsdf_vol = np.ones((N, N, N), dtype=np.float32)
    xs = torch.arange(N, device=device, dtype=torch.float32) * voxel + float(gmin[0])
    ys = torch.arange(N, device=device, dtype=torch.float32) * voxel + float(gmin[1])
    zs = torch.arange(N, device=device, dtype=torch.float32) * voxel + float(gmin[2])
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    gx_flat, gy_flat = gx.reshape(-1), gy.reshape(-1)

    with torch.no_grad():
        for kz in range(N):
            pts = torch.stack([gx_flat, gy_flat, torch.full_like(gx_flat, zs[kz])], dim=1)
            acc_tsdf = torch.zeros(len(pts), device=device, dtype=torch.float32)
            acc_w = torch.zeros(len(pts), device=device, dtype=torch.float32)
            empty_votes = torch.zeros(len(pts), device=device, dtype=torch.int16)

            for cam_pos, R, d_img, a_img in cam_data:
                rel = pts - cam_pos[None, :]
                xc, yc, zc = rel @ R[0], rel @ R[1], rel @ R[2]
                in_front = zc > 0.2
                zc_c = torch.clamp(zc, min=0.2)
                u = (fx * (xc / zc_c) + cx).round().long()
                v = (cy - fy * (yc / zc_c)).round().long()
                in_img = in_front & (u >= 0) & (u < render_res) & (v >= 0) & (v < render_res)
                if not in_img.any():
                    continue
                idx = torch.nonzero(in_img, as_tuple=False).squeeze(1)
                ui, vi = u[idx], v[idx]
                dm, am = d_img[vi, ui], a_img[vi, ui]
                empty = am < 0.08
                if empty.any():
                    empty_votes[idx[empty]] += 1
                valid = dm > 0.05
                if valid.any():
                    vidx = idx[valid]
                    sdf = dm[valid] - zc[vidx]
                    in_band = sdf >= -trunc
                    if in_band.any():
                        bidx = vidx[in_band]
                        s_val = sdf[in_band]
                        # Downweight far free-space votes (sdf > trunc) so stochastic ray punchthrough on
                        # layered/mossy splats cannot override solid surface votes and carve micro-pits.
                        w = torch.where(s_val > trunc, torch.full_like(s_val, 0.20), torch.ones_like(s_val))
                        acc_tsdf[bidx] += torch.clamp(s_val / trunc, -1.0, 1.0) * w
                        acc_w[bidx] += w

            # Unobserved interior voxels are sealed inside (-0.5); require >= 3 consistent empty views & weak surface
            # evidence to carve empty space (prevents 1-pixel splat-gap pinholes).
            res_slice = torch.where(
                acc_w > 0.5,
                acc_tsdf / torch.clamp(acc_w, min=1.0),
                torch.full_like(acc_tsdf, -0.5),
            )
            carved_empty = (empty_votes >= 3) & (acc_w < 2.0)
            res_slice = torch.where(carved_empty, torch.ones_like(res_slice), res_slice)
            tsdf_vol[:, :, kz] = res_slice.reshape(N, N).cpu().numpy()

    fusion_sec = time.perf_counter() - t_f0

    # Seal internal cavities and sub-nozzle surface pinholes without melting macro reliefs/features
    inside = binary_fill_holes(tsdf_vol < 0.0)
    if close_radius > 0:
        r = int(close_radius)
        zz, yy, xx = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
        ball = (xx * xx + yy * yy + zz * zz) <= (r * r + 0.5)
        inside = binary_fill_holes(binary_closing(inside, structure=ball))
    tsdf_clean = np.where(inside, np.minimum(tsdf_vol, -0.08), np.maximum(tsdf_vol, 0.02)).astype(np.float32)
    if tsdf_sigma > 0.0:
        tsdf_clean = gaussian_filter(tsdf_clean, sigma=float(tsdf_sigma))

    verts_idx, faces, _, _ = marching_cubes(tsdf_clean, level=0.0)
    verts_yup = (verts_idx * voxel + gmin[None, :]).astype(np.float32)
    faces = faces[:, [0, 2, 1]].astype(np.uint32)

    # Remove dust islands & apply volume-preserving Taubin smoothing (cleans skirt/cloth noise cleanly)
    verts_yup, faces = keep_major_components(verts_yup, faces, min_ratio=0.01)
    if taubin_iters > 0:
        verts_yup = taubin_smooth(verts_yup, faces, iters=int(taubin_iters), lam=0.45, mu=-0.47)

    # Ground feet to Y=0 (glTF Y-up) and optionally scale to target_height_mm
    y_min, y_max = float(verts_yup[:, 1].min()), float(verts_yup[:, 1].max())
    verts_yup[:, 1] -= y_min
    if target_height_mm > 0.0:
        sc = (target_height_mm * 0.001) / max(y_max - y_min, 1e-4)
        verts_yup *= sc

    out_glb = out_dir / f"{src_ply.stem}_vork_tsdf.glb"
    write_glb_mesh(verts_yup, faces, out_glb, name=src_ply.stem)

    # Also save Z-up OBJ for direct handoff to Blender solid/STL finishing
    verts_zup = np.column_stack([verts_yup[:, 0], -verts_yup[:, 2], verts_yup[:, 1]])
    out_obj = out_dir / f"{src_ply.stem}_vork_tsdf_zup.obj"
    write_obj(verts_zup, faces, out_obj)

    report = {
        "source_ply": str(src_ply),
        "output_glb": str(out_glb),
        "output_obj_zup": str(out_obj),
        "verts": int(len(verts_yup)),
        "faces": int(len(faces)),
        "grid_res": N,
        "tsdf_sigma": tsdf_sigma,
        "taubin_iters": taubin_iters,
        "render_sec": round(render_sec, 2),
        "fusion_sec": round(fusion_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract a sharp, smooth mesh from 3DGS .ply via vork 36-view 16-bit depth TSDF Fusion.")
    ap.add_argument("--ply", type=Path, required=True, help="Input Z-up 3DGS .ply file.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    ap.add_argument("--grid-res", type=int, default=384, help="TSDF voxel resolution (default 384).")
    ap.add_argument("--render-res", type=int, default=1024, help="vork depth render resolution (default 1024).")
    ap.add_argument("--tsdf-sigma", type=float, default=0.40, help="Light Gaussian smoothing sigma on TSDF volume (default 0.40).")
    ap.add_argument("--taubin-iters", type=int, default=3, help="Light volume-preserving Taubin smoothing iterations (default 3).")
    ap.add_argument("--close-radius", type=int, default=2, help="Sub-nozzle 3D closing radius in voxels to seal surface pinholes (default 2, 0 to disable).")
    ap.add_argument("--target-height-mm", type=float, default=0.0, help="Optional target height in mm (0 = keep original scale).")
    args = ap.parse_args()
    extract_tsdf_mesh(
        args.ply,
        args.out_dir,
        grid_res=args.grid_res,
        render_res=args.render_res,
        tsdf_sigma=args.tsdf_sigma,
        taubin_iters=args.taubin_iters,
        close_radius=args.close_radius,
        target_height_mm=args.target_height_mm,
    )


if __name__ == "__main__":
    main()
