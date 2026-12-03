"""General Eye-Seating Audit & Auto-Fix for any rigged v1/ 3DGS package (gs-modeling).

Detects oblique/side-view eye protrusion by comparing each eyeball's front pole Y
against the surrounding cheek-ring skin surface Y (`p35`). When `eye_front_y < cheek_y + target_recess`,
shifts both eyeball splats (and any proud eyelid/lash splats immediately in front of the eye)
plus `rig_skeleton.json` (`head`, `tail`, `eyeball_center`) cleanly deeper (`+Y`) into the socket
so the eyes sit flush from -70° to +70° without ever floating!
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np

from ply_io import read_ply, write_ply


def measure_and_fix_v1_eyes(
    v1_dir: Path,
    *,
    target_recess_mm: float = 2.2,
    lens_depth_ratio: float = 0.40,
    dry_run: bool = False,
) -> dict:
    ply_path = v1_dir / "master.ply"
    skel_path = v1_dir / "rig_skeleton.json"
    d, hdr = read_ply(ply_path)
    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    bones = skel["bones"]
    is_list = isinstance(bones, list)
    bmap = {b["name"]: b for b in bones} if is_list else bones

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    op = d["opacity"].astype(np.float32)

    shifts = {}
    masks_ball = {}
    masks_lid = {}
    report = {}

    for k in ("eye_L", "eye_R"):
        if k not in bmap or "meta" not in bmap[k]:
            continue
        meta = bmap[k]["meta"]
        ctr = np.array(meta["eyeball_center"], dtype=np.float32)
        r = float(meta["eyeball_radius"])
        rx, _, rz = meta.get("exclusion_radius", [r * 0.95, r * 1.2, r * 0.85])

        dist = np.linalg.norm(xyz - ctr[None, :], axis=1)
        m_ball = (np.abs(dist - r) < 0.0018) & (np.abs(op - 7.5) < 0.5)
        if m_ball.sum() < 50:
            continue

        # Surrounding cheek ring (outside eye opening, excluding eyeball splats)
        dx = np.abs(xyz[:, 0] - ctr[0])
        dz = np.abs(xyz[:, 2] - ctr[2])
        m_ring = (
            (~m_ball)
            & (dx > rx * 0.95)
            & (dx < rx * 1.90)
            & (dz < rz * 1.60)
            & (np.abs(xyz[:, 1] - (ctr[1] - r)) < 0.030)
        )
        if m_ring.sum() < 10:
            continue

        cheek_y = float(np.percentile(xyz[m_ring, 1], 35.0))
        eye_front_y = float(xyz[m_ball, 1].min())
        protrusion_mm = (cheek_y - eye_front_y) * 1000.0

        # Also identify proud eyelid/eyelash splats sitting directly in front of the eye opening
        m_lid = (
            (~m_ball)
            & (dx < rx * 1.15)
            & (dz < rz * 1.25)
            & (xyz[:, 1] < cheek_y + 0.001)
            & (xyz[:, 1] > eye_front_y - 0.012)
        )

        needed_shift = max(0.0, (cheek_y + target_recess_mm / 1000.0) - eye_front_y)
        shifts[k] = needed_shift
        masks_ball[k] = m_ball
        masks_lid[k] = m_lid
        report[k] = {
            "ball_splats": int(m_ball.sum()),
            "lid_splats": int(m_lid.sum()),
            "protrusion_before_mm": round(protrusion_mm, 2),
            "needed_shift_mm": round(needed_shift * 1000.0, 2),
        }

    if not shifts:
        return {"changed": False, "report": report}

    max_shift = max(shifts.values())
    sym_shift = 0.0
    if max_shift >= 0.0008:
        sym_shift = float(np.mean(list(shifts.values()))) if len(shifts) == 2 else max_shift
        sym_shift = max(sym_shift, max_shift * 0.92)

    do_flatten = (0.15 <= lens_depth_ratio < 0.95)
    if sym_shift < 0.0008 and not do_flatten:
        return {"changed": False, "report": report}

    if not dry_run:
        d_new = d.copy()
        for k in shifts:
            b = bmap[k]
            meta = b["meta"]
            ctr = np.array(meta["eyeball_center"], dtype=np.float32)

            if do_flatten:
                # Flatten spherical marble dome into a sleek anime lens + follow cheek_yaw_deg
                y_vals = d_new["y"][masks_ball[k]].copy()
                y_rim = float(np.percentile(y_vals, 85.0))
                bulge_before = (y_rim - float(y_vals.min())) * 1000.0
                if bulge_before > 8.5:  # only flatten if still a thick sphere (>8.5mm dome)
                    y_flat = y_rim + (y_vals - y_rim) * float(lens_depth_ratio)
                    cyaw = float(meta.get("cheek_yaw_deg", 10.0 if k == "eye_L" else -10.0))
                    dx_b = d_new["x"][masks_ball[k]] - ctr[0]
                    y_flat = y_flat + dx_b * float(np.tan(np.radians(cyaw * 0.65)))
                    d_new["y"][masks_ball[k]] = y_flat
                    report[k]["dome_bulge_mm"] = f"{bulge_before:.1f} -> {(y_rim - float(y_flat.min())) * 1000.0:.1f}"

            if sym_shift >= 0.0008:
                d_new["y"][masks_ball[k]] += sym_shift
                if masks_lid[k].sum() > 0:
                    d_new["y"][masks_lid[k]] += sym_shift * 0.82
                if "head" in b:
                    b["head"][1] = float(b["head"][1]) + sym_shift
                if "tail" in b:
                    b["tail"][1] = float(b["tail"][1]) + sym_shift
                meta["eyeball_center"][1] = float(meta["eyeball_center"][1]) + sym_shift
                if "surface_center" in meta:
                    meta["surface_center"][1] = float(meta["surface_center"][1]) + sym_shift
                report[k]["applied_shift_mm"] = round(sym_shift * 1000.0, 2)
                report[k]["protrusion_after_mm"] = round(report[k]["protrusion_before_mm"] - sym_shift * 1000.0, 2)

        write_ply(ply_path, d_new)
        skel_path.write_text(json.dumps(skel, indent=2), encoding="utf-8")

    return {"changed": True, "applied_shift_mm": round(sym_shift * 1000.0, 2), "report": report}


def main():
    ap = argparse.ArgumentParser(description="Check and fix oblique-view eye protrusion on a rigged v1/ 3DGS package.")
    ap.add_argument("--v1-dir", required=True, help="Path to rigged v1/ directory (containing master.ply & rig_skeleton.json)")
    ap.add_argument("--target-recess-mm", type=float, default=2.2, help="Target recess behind cheek surface in mm (default 2.2)")
    ap.add_argument("--dry-run", action="store_true", help="Measure protrusion without modifying files")
    args = ap.parse_args()

    res = measure_and_fix_v1_eyes(Path(args.v1_dir), target_recess_mm=args.target_recess_mm, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
