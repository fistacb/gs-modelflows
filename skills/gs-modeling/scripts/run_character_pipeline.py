"""Token-Saving One-Shot Quiet Pipeline Runner for gs-modeling (Stages 1 -> 7 + Eye/Face Polish + Single QA Sheet).

Designed for Claude Code / Codex / Antigravity to dramatically reduce token consumption:
  - Runs step1_normalize -> step2_fit_skeleton -> step3_carve_sockets -> step4_generate_eyeballs
    -> step4b_eyelid_shell_test -> step5_merge_ply -> step5b_polish_splats -> step7_build_v1_package
    -> fix_eye_seating (--polish-face --denoise-face) in ONE single command.
  - Captures verbose substep stdout/stderr into `<work_dir>/logs/pipeline_run.log` so tool output
    stays under ~20 compact lines (only dumps the last 25 lines of a step if it fails).
  - Optionally renders ONE combined 5-angle QA sheet (`v1/qa_oneshot_sheet.png`) via `vork`
    so the agent only needs to visually inspect a single image at the end!
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config_loader import load_config


def run_quiet(label: str, cmd: list[str], log_file: Path) -> float:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write(f"\n{'=' * 60}\n[{label}] rc={proc.returncode} ({dt:.1f}s)\nCMD: {' '.join(cmd)}\n")
        if proc.stdout:
            lf.write("--- STDOUT ---\n" + proc.stdout)
        if proc.stderr:
            lf.write("--- STDERR ---\n" + proc.stderr)

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").splitlines()[-25:]
        print(f"[FAIL] {label} (rc={proc.returncode}, {dt:.1f}s) — see {log_file}")
        print("\n".join(tail))
        sys.exit(proc.returncode)

    print(f"[OK]   {label:<28s} ({dt:5.1f}s)")
    return dt


def render_single_qa_sheet(v1_dir: Path, out_png: Path):
    """Render a compact 5-angle (-65, -35, 0, +35, +65) full-body + face close-up QA sheet via vork."""
    import vork_render as vr
    from PIL import Image, ImageDraw

    ply_p = v1_dir / "master.ply"
    skel = json.loads((v1_dir / "rig_skeleton.json").read_text(encoding="utf-8"))
    bmap = skel["bones"] if isinstance(skel["bones"], dict) else {b["name"]: b for b in skel["bones"]}
    el = bmap.get("eye_L", {}).get("head", [0.04, -0.05, 0.80])
    er = bmap.get("eye_R", {}).get("head", [-0.04, -0.05, 0.80])
    head_target = [0.5 * (el[0] + er[0]), 0.5 * (el[2] + er[2]) - 0.01, -0.5 * (el[1] + er[1])]
    body_target = [0.0, 0.50, 0.0]

    yaws = [-65, -35, 0, 35, 65]
    shots = []
    # Row 0: Full-body 5 angles
    for y in yaws:
        shots.append({"plys": [ply_p], "is_z_up": True, "target": body_target, "distance": 2.35, "yaw": float(y), "pitch": 6.0, "fov": 32.0})
    # Row 1: Tight face/eye close-up 5 angles
    for y in yaws:
        shots.append({"plys": [ply_p], "is_z_up": True, "target": head_target, "distance": 0.52, "yaw": float(y), "pitch": 2.0, "fov": 30.0})

    res = vr.render_batch_vork(v1_dir / "_qa_vork_tmp", shots, width=224, height=224, background="#1a1e2e", profile="std/draft")
    sheet = Image.new("RGB", (224 * 5, 224 * 2 + 24), (18, 20, 30))
    dr = ImageDraw.Draw(sheet)
    for c_i, y in enumerate(yaws):
        dr.text((c_i * 224 + 8, 5), f"yaw {y:+d} deg", fill=(230, 238, 255))
        sheet.paste(Image.open(res[c_i]["color"]).convert("RGB"), (c_i * 224, 24))
        sheet.paste(Image.open(res[5 + c_i]["color"]).convert("RGB"), (c_i * 224, 24 + 224))
    sheet.save(out_png)


def main():
    ap = argparse.ArgumentParser(
        description="Token-saving quiet one-shot runner for gs-modeling (Stages 1 -> 7 + Eye/Face Polish + QA Sheet)."
    )
    ap.add_argument("--config", required=True, help="Path to character pipeline config JSON")
    ap.add_argument("--raw-ply", default="", help="Optional raw PLY path for step1_normalize (defaults to config/outputs/raw.ply)")
    ap.add_argument("--from-step", type=int, default=1, help="Start step number (1..9, default 1)")
    ap.add_argument("--to-step", type=int, default=9, help="End step number (1..9, default 9)")
    ap.add_argument("--no-pitch", action="store_true", help="Pass --no-pitch to step1_normalize.py")
    ap.add_argument("--source", choices=["triposplat", "idol"], default=None,
                    help="Generator of the raw PLY for step1_normalize (default: config 'generator').")
    ap.add_argument("--skip-eye-polish", action="store_true", help="Skip step 9 (fix_eye_seating --polish-face --denoise-face)")
    ap.add_argument("--render-qa", action="store_true", help="Render single compact 5-angle body+face QA sheet at end")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = load_config(str(cfg_path))
    work_dir = Path(cfg["work_dir"]).resolve()
    out_dir = work_dir / "outputs"
    v1_dir = work_dir / "v1"
    log_dir = work_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline_run.log"
    log_file.write_text(f"gs-modeling one-shot run | config={cfg_path}\n", encoding="utf-8")

    py = sys.executable
    raw_ply = Path(args.raw_ply).resolve() if args.raw_ply else Path(cfg.get("raw_ply", out_dir / "step0_raw.ply"))
    norm_ply = out_dir / "step1_normalized.ply"
    source = args.source or cfg.get("generator", "idol")
    skel_json = out_dir / "step2_skeleton.json"
    carved_ply = out_dir / "step3_carved.ply"
    eye_l_ply = out_dir / "step4_eye_L_local.ply"
    eye_r_ply = out_dir / "step4_eye_R_local.ply"
    merged_ply = out_dir / "step5_merged.ply"
    polished_ply = out_dir / "step5_polished.ply"

    steps = [
        (1, "step1_normalize", [py, str(SCRIPTS_DIR / "step1_normalize.py"), str(raw_ply), str(norm_ply), "--source", source] + (["--no-pitch"] if args.no_pitch else [])),
        (2, "step2_fit_skeleton", [py, str(SCRIPTS_DIR / "step2_fit_skeleton.py"), "--config", str(cfg_path)]),
        (3, "step3_carve_sockets", [py, str(SCRIPTS_DIR / "step3_carve_sockets.py"), str(norm_ply), str(skel_json), str(carved_ply)]),
        (4, "step4_generate_eyeballs", [py, str(SCRIPTS_DIR / "step4_generate_eyeballs.py"), "--config", str(cfg_path)]),
        (5, "step4b_eyelid_shells", [py, str(SCRIPTS_DIR / "step4b_eyelid_shell_test.py"), "--config", str(cfg_path)]),
        (6, "step5_merge_ply", [py, str(SCRIPTS_DIR / "step5_merge_ply.py"), "--head", str(carved_ply), "--eye-L", str(eye_l_ply), "--eye-R", str(eye_r_ply), "--skeleton", str(skel_json), "--out", str(merged_ply)]),
        (7, "step5b_polish_splats", [py, str(SCRIPTS_DIR / "step5b_polish_splats.py"), "--config", str(cfg_path), "--src", str(merged_ply), "--dst", str(polished_ply)]),
        (8, "step7_build_v1_package", [py, str(SCRIPTS_DIR / "step7_build_v1_package.py"), "--config", str(cfg_path)]),
    ]
    if not args.skip_eye_polish:
        steps.append((9, "fix_eye_seating_polish", [py, str(SCRIPTS_DIR / "fix_eye_seating.py"), "--v1-dir", str(v1_dir), "--polish-face", "--denoise-face"]))

    t_all = time.perf_counter()
    for num, label, cmd in steps:
        if args.from_step <= num <= args.to_step:
            run_quiet(f"{num}. {label}", cmd, log_file)

    qa_png = v1_dir / "qa_oneshot_sheet.png"
    if args.render_qa and (v1_dir / "master.ply").exists():
        t_q = time.perf_counter()
        render_single_qa_sheet(v1_dir, qa_png)
        print(f"[OK]   render_single_qa_sheet       ({time.perf_counter() - t_q:5.1f}s) -> {qa_png}")

    print(f"[DONE] Total elapsed: {time.perf_counter() - t_all:.1f}s | v1={v1_dir} | full log={log_file}")


if __name__ == "__main__":
    main()
