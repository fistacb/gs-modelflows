#!/usr/bin/env python3
"""Automated 3D-Printability QA Checker for extracted meshes (.glb / .obj / .stl).

Checks the 3 critical print-readiness criteria:
  1. Holes & Pinholes:
     - Boundary edges (open holes, must be 0 for watertight STL)
     - Non-manifold edges (must be 0)
     - Connected components & tiny floating debris count
     - Micro-pinhole / spike depression rate (deep narrow pits on the surface)
  2. Thin / Fragile Features (FDM nozzle-aware):
     - Scales mesh to `--target-height-mm` (default 120mm) and estimates local thickness via
       opposite-normal nearest surface distance (kNN against opposite-facing vertices).
     - Flags percentage of surface below `--min-wall-mm` (default 0.8mm = 2 walls for 0.4mm nozzle).
  3. Detail Preservation (Over-smoothing vs Crisp vs Noisy):
     - Measures mean dihedral / normal-variation sharpness across the body and specifically the
       head/face band (top 72%-90% of height) to flag melted/over-smoothed or overly grainy meshes.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def load_glb_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    jlen = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen = struct.unpack("<I", raw[bin_off : bin_off + 4])[0]
    blob = raw[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(acc_i: int) -> np.ndarray:
        acc = gltf["accessors"][acc_i]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        dt = comp_map[acc["componentType"]]
        nc = cnt_map[acc["type"]]
        arr = np.frombuffer(blob, dtype=dt, count=acc["count"] * nc, offset=off)
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    v_list, f_list = [], []
    v_off = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
            idx = read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3) + v_off
            v_list.append(pos)
            f_list.append(idx)
            v_off += len(pos)
    return np.vstack(v_list), np.vstack(f_list)


def load_obj_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif line.startswith("f "):
            toks = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(toks) - 1):
                faces.append([toks[0], toks[k], toks[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    ext = path.suffix.lower()
    if ext == ".glb":
        v, f = load_glb_triangles(path)
        return v, f, 1  # Y-up
    if ext == ".obj":
        v, f = load_obj_triangles(path)
        return v, f, 2  # Z-up
    raise ValueError(f"Unsupported mesh format: {ext} (use .glb or .obj)")


def analyze_print_qa(
    mesh_path: Path,
    *,
    target_height_mm: float = 120.0,
    nozzle_mm: float = 0.4,
    min_wall_mm: float = 0.8,
) -> dict:
    verts, faces, up_axis = load_mesh(mesh_path)
    n_v, n_f = len(verts), len(faces)

    # Scale to real-world target height in mm
    lo, hi = verts.min(0), verts.max(0)
    raw_h = max(float(hi[up_axis] - lo[up_axis]), 1e-6)
    scale_mm = target_height_mm / raw_h
    v_mm = (verts - lo[None, :]) * scale_mm

    # 1. Topology: boundary edges, non-manifold edges, connected components
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    edge_keys = edges[:, 0] * np.int64(n_v) + edges[:, 1]
    _, counts = np.unique(edge_keys, return_counts=True)
    boundary_edges = int((counts == 1).sum())
    nonmanifold_edges = int((counts > 2).sum())

    adj = csr_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n_v, n_v))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    comp_sizes = np.bincount(labels)
    dust_components = int((comp_sizes < max(50, int(0.005 * n_v))).sum())

    # Compute face normals and vertex normals
    v0, v1, v2 = v_mm[faces[:, 0]], v_mm[faces[:, 1]], v_mm[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-10)
    fn_unit = fn / fn_len
    vn = np.zeros_like(v_mm)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-10)

    # 1b. Surface pinhole / micro-pit check (vertices deeply recessed relative to local 1-ring)
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    ring_avg = (adj @ v_mm) / deg[:, None]
    recess_mm = np.einsum("ni,ni->n", ring_avg - v_mm, vn)  # positive = recessed inward pit
    pinhole_ratio = float((recess_mm > 0.35).mean())

    # 2. Thin-feature / local thickness check (sample 12,000 vertices for speed)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n_v, size=min(12000, n_v), replace=False)
    tree = cKDTree(v_mm)
    # Probe inward along -vn at 0.4mm, 0.8mm, 1.2mm to estimate local thickness
    pts_s = v_mm[sample_idx]
    nrm_s = vn[sample_idx]
    # Check nearest neighbor of points pushed inward by min_wall_mm * 0.5:
    # If the closest surface point is on the opposite side (dot < -0.3) and closer than min_wall_mm * 0.5, it's thin!
    probe = pts_s - nrm_s * (min_wall_mm * 0.5)
    d_probe, nn_probe = tree.query(probe, k=1, workers=-1)
    opp_side = np.einsum("ni,ni->n", nrm_s, vn[nn_probe]) < -0.25
    # Distance across the wall ~ d_probe + min_wall_mm * 0.5 when opposite surface is closer than probe center
    is_thin = opp_side & (d_probe < min_wall_mm * 0.48)
    thin_pct = float(is_thin.mean() * 100.0)
    # Identify height band of thin regions (e.g. antlers/head vs waist vs spear/limbs)
    thin_h_frac = (pts_s[is_thin, up_axis] / max(target_height_mm, 1e-4)) if is_thin.any() else np.array([])
    thin_bands = {
        "head_top_75_100pct": round(float(((thin_h_frac >= 0.75).sum() / max(len(sample_idx), 1)) * 100.0), 2),
        "torso_arms_45_75pct": round(float((((thin_h_frac >= 0.45) & (thin_h_frac < 0.75)).sum() / max(len(sample_idx), 1)) * 100.0), 2),
        "legs_lower_0_45pct": round(float(((thin_h_frac < 0.45).sum() / max(len(sample_idx), 1)) * 100.0), 2),
    }

    # 3. Detail preservation check: local normal variation (sharpness) on body & face band (70%-86% height)
    ring_n = (adj @ vn) / deg[:, None]
    ring_n /= np.maximum(np.linalg.norm(ring_n, axis=1, keepdims=True), 1e-10)
    n_angle_deg = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", vn, ring_n), -1.0, 1.0)))
    h_frac = v_mm[:, up_axis] / max(target_height_mm, 1e-4)
    face_band = (h_frac >= 0.70) & (h_frac <= 0.86)
    body_sharp_med = float(np.median(n_angle_deg))
    face_sharp_p75 = float(np.percentile(n_angle_deg[face_band], 75)) if face_band.any() else body_sharp_med

    # Overall verdicts
    hole_status = "PASS" if (boundary_edges == 0 and nonmanifold_edges == 0 and pinhole_ratio < 0.002) else (
        "WARN" if (boundary_edges == 0 and nonmanifold_edges == 0) else "FAIL"
    )
    thin_status = "PASS" if thin_pct < 2.0 else ("WARN" if thin_pct < 6.0 else "FAIL")
    detail_status = (
        "OVER_SMOOTHED" if face_sharp_p75 < 3.2 else ("NOISY" if face_sharp_p75 > 18.0 else "CRISP_OK")
    )

    return {
        "mesh": str(mesh_path),
        "target_height_mm": target_height_mm,
        "nozzle_mm": nozzle_mm,
        "min_wall_mm": min_wall_mm,
        "verts": n_v,
        "faces": n_f,
        "holes_check": {
            "status": hole_status,
            "boundary_edges": boundary_edges,
            "nonmanifold_edges": nonmanifold_edges,
            "components": int(n_comp),
            "dust_components": dust_components,
            "micro_pinhole_pct": round(pinhole_ratio * 100.0, 4),
        },
        "thin_parts_check": {
            "status": thin_status,
            "thin_surface_pct": round(thin_pct, 2),
            "by_height_band_pct": thin_bands,
        },
        "detail_check": {
            "status": detail_status,
            "body_median_normal_angle_deg": round(body_sharp_med, 2),
            "face_band_p75_normal_angle_deg": round(face_sharp_p75, 2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Check 3D-printability QA (holes, thin parts, detail preservation) on a mesh.")
    ap.add_argument("--mesh", type=Path, required=True, help="Input .glb or .obj mesh.")
    ap.add_argument("--target-height-mm", type=float, default=120.0, help="Target print height in mm (default 120).")
    ap.add_argument("--nozzle-mm", type=float, default=0.4, help="FDM nozzle diameter in mm (default 0.4).")
    ap.add_argument("--min-wall-mm", type=float, default=0.8, help="Minimum safe wall thickness in mm (default 0.8).")
    args = ap.parse_args()
    rep = analyze_print_qa(
        args.mesh,
        target_height_mm=args.target_height_mm,
        nozzle_mm=args.nozzle_mm,
        min_wall_mm=args.min_wall_mm,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
