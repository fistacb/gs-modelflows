"""Generic 3DGS-to-Game Low-Poly GLB Pipeline (Characters & Static Props).

End-to-end automated pipeline:
  1. Extract high-poly watertight Z-up mesh from 3DGS .ply via `extract_vork_tsdf_mesh.py`
     (or reuse an existing `--tsdf-obj` for instant iteration).
  2. Transfer crisp 3DGS colors onto the high-poly mesh vertices (kNN inverse-distance x opacity
     weighting with subtle anime midtone lift) -> `highpoly_colored.ply`.
  3. Launch Blender CLI (`--_blender-worker`) to:
       - Apply volume-preserving smoothing (`CORRECTIVE_SMOOTH` + light `SMOOTH`) before decimation
         so triangles are spent on real silhouettes rather than micro-bumps.
       - Decimate to `--target-tris` (default 10,000) and triangulate.
       - Smart UV unwrap (`angle_limit=66 deg`, `island_margin=0.010`).
       - 2-pass hole-free Albedo bake (Pass 1: self-bake vertex color; Pass 2: high-to-low raycast).
       - Clean Tangent-Space Normal Map bake from smoothed HighPoly.
       - If `--skeleton-json` is provided: build Blender Armature and compute leak-free
         mesh-surface Dijkstra geodesic skin weights (top-4 glTF 2.0 standard, zero arm-to-skirt bleed).
       - If `--skeleton-json` is omitted: export as a clean static prop low-poly `.glb`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

SH_C0 = 0.28209479177387814


def find_blender_bin(explicit: str | None = None) -> Path:
    """Locate Blender executable (explicit path -> GS_BLENDER_BIN -> PATH -> newest Windows install)."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Specified --blender-bin not found: {p}")
        return p

    found = os.environ.get("GS_BLENDER_BIN")
    if found:
        if not Path(found).exists():
            raise FileNotFoundError(f"GS_BLENDER_BIN not found: {found}")
        return Path(found)
    found = shutil.which("blender")
    if found:
        return Path(found)
    root = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    installed = [(tuple(map(int, re.findall(r"\d+", p.parent.name))), p) for p in root.glob("Blender */blender.exe")]
    if installed:
        return max(installed)[1]

    raise FileNotFoundError(
        "Blender executable not found. Set GS_BLENDER_BIN, add blender to PATH, or pass --blender-bin <path>."
    )


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load triangulated vertices and faces from an ASCII Wavefront OBJ."""
    verts = []
    faces = []
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for i in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[i], idx[i + 1]))
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def write_colored_mesh_ply(out_ply: Path, verts: np.ndarray, rgb_u8: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary little-endian vertex-colored triangle mesh PLY for fast Blender import."""
    n_v = len(verts)
    n_f = len(faces)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v_arr = np.empty(n_v, dtype=v_dt)
    v_arr["x"], v_arr["y"], v_arr["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    v_arr["r"], v_arr["g"], v_arr["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]

    f_dt = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(n_f, dtype=f_dt)
    f_arr["cnt"] = 3
    f_arr["i0"], f_arr["i1"], f_arr["i2"] = faces[:, 0], faces[:, 1], faces[:, 2]

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    with open(out_ply, "wb") as f:
        f.write(header)
        f.write(v_arr.tobytes())
        f.write(f_arr.tobytes())


def prep_colored_highpoly(obj_path: Path, ply_path: Path, out_ply: Path) -> None:
    """Transfer 3DGS SH0 colors onto the TSDF high-poly OBJ and write a binary vertex-colored PLY."""
    from scipy.spatial import cKDTree

    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from ply_io import read_ply

    verts, faces = load_obj(obj_path)
    print(f"[PrepColor] Loaded high-poly OBJ: {len(verts)} verts, {len(faces)} faces")

    data, _ = read_ply(ply_path)
    op = 1.0 / (1.0 + np.exp(-np.clip(data["opacity"].astype(np.float32), -20.0, 20.0)))
    keep = op >= 0.22
    if int(keep.sum()) < 100:
        keep = op >= 0.05
    s_xyz = np.column_stack([data["x"][keep], data["y"][keep], data["z"][keep]]).astype(np.float32)
    s_op = op[keep]
    s_rgb = np.clip(
        0.5 + SH_C0 * np.column_stack([
            data["f_dc_0"][keep],
            data["f_dc_1"][keep],
            data["f_dc_2"][keep],
        ]).astype(np.float32),
        0.0,
        1.0,
    )

    # Subtle midtone lift while preserving crisp dark eyes/outlines
    lum = 0.299 * s_rgb[:, 0] + 0.587 * s_rgb[:, 1] + 0.114 * s_rgb[:, 2]
    lifted = np.power(np.clip(s_rgb, 1e-4, 1.0), 0.88)
    s_rgb = np.where((lum < 0.22)[:, None], s_rgb, lifted)

    tree = cKDTree(s_xyz)
    dists, idxs = tree.query(verts, k=min(6, len(s_xyz)), workers=-1)
    if dists.ndim == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    w = s_op[idxs] / (dists + 1e-4) ** 2.2
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    v_rgb = (s_rgb[idxs] * w[:, :, None]).sum(axis=1)
    rgb_u8 = np.clip(v_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

    write_colored_mesh_ply(out_ply, verts, rgb_u8, faces)
    print(f"[PrepColor] Saved vertex-colored high-poly PLY -> {out_ply}")


def _point_to_seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 < 1e-10:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / ab_len2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def compute_mesh_geodesic_skin_weights(mesh, bones_dict: dict) -> tuple[list[str], np.ndarray]:
    """Compute leak-free skin weights via Dijkstra geodesic distance on the low-poly mesh edge graph.

    Because arms/hands and skirt/torso are far apart along the mesh surface even when close in 3D,
    surface geodesic weighting guarantees zero arm-to-skirt bleed and crisp joint bends.
    """
    n_v = len(mesh.vertices)
    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices], dtype=np.float32)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_v)]
    for e in mesh.edges:
        u, v = e.vertices[0], e.vertices[1]
        d = float(np.linalg.norm(verts[u] - verts[v]))
        adj[u].append((v, d))
        adj[v].append((u, d))

    deform_bones = [bn for bn in bones_dict.keys() if bn not in ("root", "eye_L", "eye_R")]
    if not deform_bones:
        deform_bones = list(bones_dict.keys())
    n_b = len(deform_bones)

    euc_d = np.zeros((n_v, n_b), dtype=np.float32)
    for bi, bn in enumerate(deform_bones):
        a = np.array(bones_dict[bn]["head"], dtype=np.float32)
        b = np.array(bones_dict[bn]["tail"], dtype=np.float32)
        euc_d[:, bi] = _point_to_seg_dist(verts, a, b)

    nearest_bone = np.argmin(euc_d, axis=1)
    geo_dists = np.full((n_v, n_b), 1e6, dtype=np.float32)

    for bi, bn in enumerate(deform_bones):
        is_arm = any(k in bn for k in ("upper_arm", "forearm", "hand"))
        seed_rad = 0.042 if is_arm else 0.065
        seeds = np.where((nearest_bone == bi) & (euc_d[:, bi] < seed_rad))[0]
        if len(seeds) == 0:
            seeds = np.argsort(euc_d[:, bi])[: min(12, n_v)]

        dist = np.full(n_v, 1e6, dtype=np.float32)
        pq: list[tuple[float, int]] = []
        for s in seeds:
            d0 = float(euc_d[s, bi]) * 0.35
            dist[s] = d0
            heapq.heappush(pq, (d0, int(s)))

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] + 1e-7:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        geo_dists[:, bi] = dist

    d_min = geo_dists.min(axis=1, keepdims=True)
    sigma = 0.036
    W = np.exp(-((geo_dists - d_min) / sigma) ** 2).astype(np.float32)

    # Light 2-pass neighbor smoothing strictly along mesh edges (never across empty space)
    for _ in range(2):
        W_new = W.copy()
        for u in range(n_v):
            if not adj[u]:
                continue
            nbrs = [v for v, _ in adj[u]]
            W_new[u] = 0.65 * W[u] + 0.35 * W[nbrs].mean(axis=0)
        W = W_new

    # Keep top-4 bones per vertex & normalize (glTF 2.0 standard)
    W_out = np.zeros_like(W)
    for vi in range(n_v):
        k = min(4, n_b)
        top_k = np.argsort(W[vi])[-k:]
        vals = W[vi, top_k]
        s = float(vals.sum())
        if s > 1e-8:
            W_out[vi, top_k] = vals / s
        else:
            W_out[vi, int(nearest_bone[vi])] = 1.0
    return deform_bones, W_out


def run_blender_worker(args: argparse.Namespace) -> None:
    """Execute inside Blender CLI: smooth, decimate, UV, 2-pass Albedo + Normal bake, optional geodesic rig, GLB export."""
    import bpy
    from mathutils import Vector

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name
    tex_res = int(args.tex_res)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Import vertex-colored HighPoly PLY
    bpy.ops.wm.ply_import(filepath=str(args.high_ply))
    high_obj = bpy.context.active_object
    high_obj.name = "HighPoly"
    n_high = len(high_obj.data.polygons)
    col_attr = high_obj.data.color_attributes[0].name if high_obj.data.color_attributes else "Col"

    # Volume-preserving smooth on HighPoly before decimation
    cs = high_obj.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
    cs.factor = 0.55
    cs.iterations = 14
    cs.smooth_type = "LENGTH_WEIGHTED"
    bpy.ops.object.modifier_apply(modifier="CorrectiveSmooth")

    sm = high_obj.modifiers.new("LightSmooth", "SMOOTH")
    sm.factor = 0.35
    sm.iterations = 3
    bpy.ops.object.modifier_apply(modifier="LightSmooth")
    bpy.ops.object.shade_smooth()

    # HighPoly Emission material for Albedo baking
    hmat = bpy.data.materials.new("HighEmit")
    hmat.use_nodes = True
    nt = hmat.node_tree
    nt.nodes.clear()
    n_attr = nt.nodes.new("ShaderNodeAttribute")
    n_attr.attribute_name = col_attr
    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_attr.outputs["Color"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
    high_obj.data.materials.append(hmat)

    # 2. Duplicate smoothed HighPoly -> Decimate -> Triangulate
    low_obj = high_obj.copy()
    low_obj.data = high_obj.data.copy()
    low_obj.name = f"{stem}_LowPoly"
    bpy.context.collection.objects.link(low_obj)
    low_obj.data.materials.clear()

    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    ratio = min(1.0, float(args.target_tris) / max(1, n_high))
    if ratio < 0.999:
        dec = low_obj.modifiers.new("Decimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier="Decimate")

    tri = low_obj.modifiers.new("Triangulate", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier="Triangulate")
    bpy.ops.object.shade_smooth()

    n_low_verts = len(low_obj.data.vertices)
    n_low_tris = len(low_obj.data.polygons)
    print(f"[BlenderWorker] LowPoly: {n_low_verts} verts, {n_low_tris} tris (from {n_high} high tris)")

    # 3. Smart UV Project
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.010)
    bpy.ops.object.mode_set(mode="OBJECT")

    # 4. Cycles CPU Bake: 2-pass hole-free Albedo + Clean Tangent-Space Normal Map
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False

    img_alb = bpy.data.images.new(f"{stem}_Albedo", width=tex_res, height=tex_res, alpha=False)
    img_nrm = bpy.data.images.new(f"{stem}_Normal", width=tex_res, height=tex_res, alpha=False)
    img_nrm.colorspace_settings.name = "Non-Color"

    bmat = bpy.data.materials.new("BakeMat")
    bmat.use_nodes = True
    bnt = bmat.node_tree
    bnt.nodes.clear()
    b_out = bnt.nodes.new("ShaderNodeOutputMaterial")
    b_emit = bnt.nodes.new("ShaderNodeEmission")
    b_vcol = bnt.nodes.new("ShaderNodeAttribute")
    b_vcol.attribute_name = col_attr
    b_tex = bnt.nodes.new("ShaderNodeTexImage")
    bnt.nodes.active = b_tex
    bnt.links.new(b_vcol.outputs["Color"], b_emit.inputs["Color"])
    bnt.links.new(b_emit.outputs["Emission"], b_out.inputs["Surface"])
    low_obj.data.materials.append(bmat)

    # Pass 1: Self-bake low-poly vertex colors (guarantees zero black raycast holes)
    scene.cycles.samples = 8
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.use_clear = True
    scene.render.bake.margin = 10
    b_tex.image = img_alb
    bpy.ops.object.bake(type="EMIT")

    # Pass 2: High-to-Low raycast bake on top without clearing
    scene.cycles.samples = 16
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.use_clear = False
    scene.render.bake.cage_extrusion = 0.007
    scene.render.bake.max_ray_distance = 0.022
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.bake(type="EMIT")

    alb_path = out_dir / f"{stem}_albedo_{tex_res}.png"
    img_alb.filepath_raw = str(alb_path)
    img_alb.file_format = "PNG"
    img_alb.save()

    # Pass 3: Clean Tangent-Space Normal Map from smoothed HighPoly
    scene.render.bake.use_clear = True
    b_tex.image = img_nrm
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")

    nrm_path = out_dir / f"{stem}_normal_{tex_res}.png"
    img_nrm.filepath_raw = str(nrm_path)
    img_nrm.file_format = "PNG"
    img_nrm.save()

    # Remove HighPoly before rigging/export
    bpy.data.objects.remove(high_obj, do_unlink=True)

    # 5. Build clean game PBR material and pack baked textures
    low_obj.data.materials.clear()
    pmat = bpy.data.materials.new(f"{stem}_PBR")
    pmat.use_nodes = True
    pnt = pmat.node_tree
    bsdf = pnt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.06

    img_alb_final = bpy.data.images.load(str(alb_path))
    img_nrm_final = bpy.data.images.load(str(nrm_path))
    img_nrm_final.colorspace_settings.name = "Non-Color"

    n_alb = pnt.nodes.new("ShaderNodeTexImage")
    n_alb.image = img_alb_final
    n_nrm = pnt.nodes.new("ShaderNodeTexImage")
    n_nrm.image = img_nrm_final
    n_nmap = pnt.nodes.new("ShaderNodeNormalMap")
    n_nmap.inputs["Strength"].default_value = 0.28

    pnt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
    pnt.links.new(n_nrm.outputs["Color"], n_nmap.inputs["Color"])
    pnt.links.new(n_nmap.outputs["Normal"], bsdf.inputs["Normal"])
    low_obj.data.materials.append(pmat)

    img_alb_final.pack()
    img_nrm_final.pack()

    # 6. Optional Armature + Mesh-Surface Geodesic Skinning
    rigged = False
    num_bones = 0
    arm_obj = None

    if args.skeleton_json is not None:
        sk = json.loads(Path(args.skeleton_json).read_text(encoding="utf-8"))
        bones_dict = sk.get("bones", sk)
        num_bones = len(bones_dict)

        arm_data = bpy.data.armatures.new(f"{stem}_Rig")
        arm_obj = bpy.data.objects.new(f"{stem}_Rig", arm_data)
        bpy.context.collection.objects.link(arm_obj)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")

        ebones = {}
        for bname, binfo in bones_dict.items():
            eb = arm_data.edit_bones.new(bname)
            head = Vector(binfo["head"])
            tail = Vector(binfo["tail"])
            if (tail - head).length < 1e-4:
                tail = head + Vector((0.0, 0.0, 0.03))
            eb.head = head
            eb.tail = tail
            ebones[bname] = eb

        for bname, binfo in bones_dict.items():
            p = binfo.get("parent")
            if p and p in ebones:
                ebones[bname].parent = ebones[p]
        bpy.ops.object.mode_set(mode="OBJECT")

        deform_bones, W = compute_mesh_geodesic_skin_weights(low_obj.data, bones_dict)
        vgroups = {bn: low_obj.vertex_groups.new(name=bn) for bn in deform_bones}
        for vi in range(W.shape[0]):
            for bi in np.where(W[vi] > 0.004)[0]:
                vgroups[deform_bones[int(bi)]].add([vi], float(W[vi, bi]), "REPLACE")

        low_obj.parent = arm_obj
        mod = low_obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        rigged = True
        print(f"[BlenderWorker] Built Armature ({num_bones} bones) + Geodesic Skinning ({len(deform_bones)} deform groups)")

    # 7. Export GLB (Y-up glTF 2.0 standard)
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    if arm_obj is not None:
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
    else:
        bpy.context.view_layer.objects.active = low_obj

    suffix = "rigged" if rigged else "static"
    glb_path = out_dir / f"{stem}_lowpoly_{suffix}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=rigged,
        export_yup=True,
    )

    stats = {
        "name": stem,
        "rigged": rigged,
        "num_bones": num_bones,
        "high_tris": n_high,
        "low_verts": n_low_verts,
        "low_tris": n_low_tris,
        "tex_res": tex_res,
        "albedo_png": str(alb_path),
        "normal_png": str(nrm_path),
        "glb_path": str(glb_path),
        "glb_size_bytes": glb_path.stat().st_size,
    }
    (out_dir / "lowpoly_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[BlenderWorker] Exported GLB ({glb_path.stat().st_size / 1e6:.2f} MB) -> {glb_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Convert 3DGS .ply to lightweight game-ready low-poly .glb (rigged or static).")
    ap.add_argument("--ply", type=Path, required=False, help="Input 3DGS .ply file (required in CLI mode)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--target-tris", type=int, default=10000, help="Target triangle count (default: 10000)")
    ap.add_argument("--tex-res", type=int, default=1024, help="Baked Albedo & Normal texture resolution (default: 1024)")
    ap.add_argument("--skeleton-json", type=Path, default=None, help="Optional rig_skeleton.json; when provided, builds Armature + geodesic skinning")
    ap.add_argument("--blender-bin", type=str, default=None, help="Path to Blender executable (auto-detects Blender 5.2/5.1 on Windows)")
    ap.add_argument("--tsdf-obj", type=Path, default=None, help="Optional existing Z-up TSDF OBJ to reuse and skip TSDF extraction")
    ap.add_argument("--name", type=str, default=None, help="Output asset stem (defaults to input PLY stem)")
    ap.add_argument("--grid-res", type=int, default=320, help="TSDF grid resolution when running extract_vork_tsdf_mesh.py (default: 320)")
    # Internal worker arguments
    ap.add_argument("--_blender-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--high-ply", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args._blender_worker:
        run_blender_worker(args)
        return

    if args.ply is None:
        ap.error("--ply is required")
    ply_path = args.ply.resolve()
    if not ply_path.exists():
        raise FileNotFoundError(f"Input 3DGS PLY not found: {ply_path}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or ply_path.stem

    # Step 1: Resolve or extract Z-up TSDF high-poly OBJ
    if args.tsdf_obj is not None:
        tsdf_obj = args.tsdf_obj.resolve()
        if not tsdf_obj.exists():
            raise FileNotFoundError(f"Specified --tsdf-obj not found: {tsdf_obj}")
        print(f"[Step 1] Reusing existing TSDF OBJ -> {tsdf_obj}")
    else:
        tsdf_dir = out_dir / "tsdf_high"
        tsdf_script = Path(__file__).resolve().parent / "extract_vork_tsdf_mesh.py"
        if not tsdf_script.exists():
            raise FileNotFoundError(f"TSDF extractor not found: {tsdf_script}")
        cmd_tsdf = [
            sys.executable,
            str(tsdf_script),
            "--ply", str(ply_path),
            "--out-dir", str(tsdf_dir),
            "--grid-res", str(args.grid_res),
            "--tsdf-sigma", "0.35",
            "--taubin-iters", "2",
        ]
        print(f"[Step 1] Extracting TSDF high-poly mesh: {' '.join(cmd_tsdf)}")
        subprocess.run(cmd_tsdf, check=True)
        objs = sorted(tsdf_dir.glob("*_vork_tsdf_zup.obj"))
        if not objs:
            raise RuntimeError(f"extract_vork_tsdf_mesh.py did not produce *_vork_tsdf_zup.obj in {tsdf_dir}")
        tsdf_obj = objs[0]

    # Step 2: Transfer 3DGS colors onto HighPoly OBJ -> binary vertex-colored PLY
    high_ply = out_dir / "highpoly_colored.ply"
    prep_colored_highpoly(tsdf_obj, ply_path, high_ply)

    # Step 3: Run Blender CLI worker for smoothing, decimation, UV, 2-pass bake, optional geodesic rig & GLB export
    blender_bin = find_blender_bin(args.blender_bin)
    cmd_bl = [
        str(blender_bin),
        "-b",
        "--python", str(Path(__file__).resolve()),
        "--",
        "--_blender-worker",
        "--high-ply", str(high_ply),
        "--out-dir", str(out_dir),
        "--target-tris", str(args.target_tris),
        "--tex-res", str(args.tex_res),
        "--name", stem,
    ]
    if args.skeleton_json is not None:
        skel_path = args.skeleton_json.resolve()
        if not skel_path.exists():
            raise FileNotFoundError(f"Specified --skeleton-json not found: {skel_path}")
        cmd_bl.extend(["--skeleton-json", str(skel_path)])

    print(f"[Step 3] Running Blender low-poly GLB worker: {blender_bin}")
    subprocess.run(cmd_bl, check=True)
    print(f"[Done] Game low-poly GLB pipeline finished in {out_dir}")


if __name__ == "__main__":
    main()
