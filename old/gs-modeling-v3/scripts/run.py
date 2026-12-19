"""One fresh generation (IDOL and TripoSplat, closest front view kept), or an explicit measurement pass bound to that run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _soften_outer_outline(rgba):
    """Soften dark 2D ink outline strictly on the outermost silhouette rim (~0.5% of character height)
    toward adjacent interior fill colors so IDOL doesn't bake a vertical dark seam onto the 90-deg side meridian.
    """
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt

    fg = rgba[:, :, 3] > 128
    ys = np.where(fg)[0]
    if len(ys) < 64:
        return rgba, 0
    char_h = max(int(ys.max() - ys.min()), 1)
    rim_px = max(2, int(round(0.0054 * char_h)))
    inner = binary_erosion(fg, iterations=rim_px)
    if not inner.any():
        return rgba, 0
    rim = fg & (~inner)
    rgb = rgba[:, :, :3].astype(float) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    dark_rim = rim & (luma < 0.48)
    fill_src = inner & (luma >= 0.38)
    if not dark_rim.any() or not fill_src.any():
        return rgba, 0
    _, idx = distance_transform_edt(~fill_src, return_indices=True)
    nbr_rgb = rgb[idx[0], idx[1]]
    out_rgb = rgb.copy()
    out_rgb[dark_rim] = rgb[dark_rim] * 0.15 + nbr_rgb[dark_rim] * 0.85
    out = rgba.copy()
    out[:, :, :3] = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
    return out, int(dark_rim.sum())


ENGINES = {"idol": "speridlabs/idol", "triposplat": "triposplat"}


def run_idol(args, image, cand, seed, log):
    cmd = [args.idol_python, str(HERE / "idol_runner.py"), "--image", str(image),
           "--out_dir", str(cand), "--seeds", str(seed), "--num_gaussians",
           str(args.points), "--steps", str(args.steps), "--no_optimize"]
    log.flush()
    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                   env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"))
    stem = f"step0_raw_{args.points}_idol_s{seed}"
    for suffix, name in [(".ply", "raw.ply"), ("_camera.json", "camera.json")]:
        (cand / (stem + suffix)).rename(cand / name)


def run_triposplat(args, image, cand, seed, log):
    import triposplat_client
    with triposplat_client.comfy(args.comfy_url, args.comfy_python, args.comfy_main, args.comfy_model_paths, log):
        triposplat_client.generate(args.comfy_url, image, cand, seed, args.points, log)


def generate(args):
    from PIL import Image
    import numpy as np
    from scipy.ndimage import binary_fill_holes
    from plyfile import PlyData
    with Image.open(args.source) as img:
        img.verify()
    with Image.open(args.source) as img:
        rgba = np.asarray(img.convert("RGBA"))
    opaque = rgba[:, :, 3] > 128
    holes = binary_fill_holes(opaque) & (~opaque)
    if int(holes.sum()) > 64:
        print(f"WARNING: input cutout has {int(holes.sum())} interior transparent hole pixels (e.g. white goggle/eye highlight eaten by cutout)!", file=sys.stderr)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    front = out / ("front" + args.source.suffix.lower())
    shutil.copyfile(args.source, front)
    engine_in = front
    softened_px = 0
    if not getattr(args, "no_soften_outline", False):
        soft_rgba, softened_px = _soften_outer_outline(rgba)
        if softened_px > 0:
            engine_in = out / "front_engine_input.png"
            Image.fromarray(soft_rgba, "RGBA").save(engine_in)
    seed = args.seed if args.seed is not None else secrets.randbits(31)
    meta = dict(engines=args.engines, seed=seed, points=args.points, idol_steps=args.steps,
                started=datetime.now(timezone.utc).isoformat(), front=front.name,
                softened_outline_px=softened_px, source_hash=digest(front),
                runner=digest(HERE / "idol_runner.py"), triposplat_client=digest(HERE / "triposplat_client.py"))
    record(out / "request.json", meta)
    from stages import image as load
    from score import front_view, agreement, choose, sheet
    design = load(front)
    candidates, renders = {}, []
    for engine in args.engines:
        cand = out / "candidates" / engine
        cand.mkdir(parents=True)
        info = dict(engine=ENGINES[engine])
        try:
            with (cand / "generation.log").open("x", encoding="utf-8") as log:
                (run_idol if engine == "idol" else run_triposplat)(args, engine_in, cand, seed, log)
            if len(PlyData.read(cand / "raw.ply")["vertex"].data) != args.points:
                raise ValueError(f"{engine} point count mismatch")
            v = PlyData.read(cand / "raw.ply")["vertex"].data
            color, cover, drawn = front_view(v, design, json.loads((cand / "camera.json").read_text(encoding="utf-8")))
            info.update(raw_hash=digest(cand / "raw.ply"), camera_hash=digest(cand / "camera.json"),
                        front_agreement=agreement(color, cover, drawn))
            renders.append((f"{engine}  " + "  ".join(f"{k} {x}" for k, x in info["front_agreement"].items()), color))
        except Exception as exc:
            info.update(failed=f"{type(exc).__name__}: {exc}")
            candidates[engine] = info
            record(out / "selection.json", dict(candidates=candidates, chosen=None))
            raise SystemExit(f"{engine} failed, see {cand / 'generation.log'}: {exc}")
        candidates[engine] = info
    scored = {k: c["front_agreement"] for k, c in candidates.items()}
    chosen, wins = choose(scored)
    if renders:
        sheet(drawn, renders, out / "selection.png")
    record(out / "selection.json", dict(rule="front view vs drawing; best on most of iou (max), delta_e (min), ssim (max); iou breaks ties",
                                        candidates=candidates, wins=wins, chosen=chosen))
    for name in ("raw.ply", "camera.json"):
        shutil.copyfile(out / "candidates" / chosen / name, out / name)
    meta.update(engine=ENGINES[chosen], chosen=chosen, raw_hash=digest(out / "raw.ply"),
                camera_hash=digest(out / "camera.json"))
    record(out / "run.json", meta)
    print(f"Chose {chosen}: " + ", ".join(f"{k} {v}" for k, v in scored.items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="front image or, only with --refine, current run directory")
    ap.add_argument("out", type=Path, help="new output directory")
    ap.add_argument("--idol-python", default=os.environ.get("GS_IDOL_PYTHON", sys.executable))
    ap.add_argument("--points", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=50, help="IDOL steps (TripoSplat uses its workflow's)")
    ap.add_argument("--engines", default="idol,triposplat",
                    help="comma list from idol,triposplat; every engine is generated and the front view closest to the drawing is kept")
    ap.add_argument("--comfy-url", default=os.environ.get("GS_COMFY_URL", "http://127.0.0.1:8193"),
                    help="ComfyUI with the core TripoSplat nodes; started for this run if nothing answers there")
    ap.add_argument("--comfy-python", default=os.environ.get("GS_COMFY_PYTHON"), help="python of the ComfyUI install")
    ap.add_argument("--comfy-main", default=os.environ.get("GS_COMFY_MAIN"), help="ComfyUI main.py")
    ap.add_argument("--comfy-model-paths", default=os.environ.get("GS_COMFY_MODEL_PATHS"),
                    help="extra_model_paths yaml holding the TripoSplat, DINOv3 and Flux2 VAE weights")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--refine", action="store_true", help="explicitly continue the named current run")
    ap.add_argument("--no-soften-outline", action="store_true", help="skip automatic outer-silhouette dark-outline softening before IDOL")
    ap.add_argument("--generate-only", action="store_true", help="stop after generation, no QA")
    args = ap.parse_args()
    args.engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if not args.engines or set(args.engines)-set(ENGINES) or len(set(args.engines)) != len(args.engines):
        ap.error("--engines takes distinct names from: " + ",".join(ENGINES))
    if args.points % 32 or not 32768 <= args.points <= 1048576 or args.steps < 1:
        ap.error("points must be a multiple of 32 in [32768,1048576], steps positive")
    if not args.refine and args.config and any(
        key in json.loads(args.config.read_text(encoding="utf-8-sig"))
        for key in ("align","prune","attach","contour","face","hair","fringe")
    ):
        ap.error("generate first, then bind measurements to this run with --refine")
    if args.generate_only and (args.config or args.refine):
        ap.error("--generate-only cannot be combined with measurements")
    if args.refine:
        run = args.source
        args.out.mkdir(parents=True, exist_ok=False)
    else:
        run = generate(args)
    if args.generate_only:
        shutil.copyfile(run / "raw.ply", args.out / "final.ply")
        print("Fresh generation, QA skipped:", args.out)
        return
    from stages import process
    process(run, args.out, args.config)


if __name__ == "__main__":
    main()
