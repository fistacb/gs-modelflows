"""Idol runner: executed by the Idol venv's python (NOT the gs-modeling python).

Loads speridlabs Idol once and generates one raw PLY per seed:
  <out_dir>/step0_raw_{points}_idol_s{seed}.ply
  <out_dir>/step0_raw_{points}_idol_s{seed}_camera.json   (predicted input camera, used by step1_normalize --source idol)
  <out_dir>/step0_raw_{points}_idol_s{seed}_input.png     (image Idol saw after background removal / crop)

Called from step0_generate_ply.py --generator idol. Keep this file free of gs-modeling imports.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", required=True, help="comma separated")
    ap.add_argument("--num_gaussians", type=int, default=262144)
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg_strength", type=float, default=3.0)
    ap.add_argument("--rescale_t", type=float, default=3.0)
    ap.add_argument("--weights", default="speridlabs/idol")
    ap.add_argument("--dinov3_dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no_optimize", action="store_true")
    args = ap.parse_args()

    from idol import IdolPipeline
    from idol.conditioning import EncoderAccessError

    if args.num_gaussians % 32 != 0 or not (32768 <= args.num_gaussians <= 1048576):
        raise SystemExit(f"num_gaussians must be a multiple of 32 in [32768, 1048576]: {args.num_gaussians}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        pipe = IdolPipeline.from_pretrained(args.weights, device=args.device, dinov3_dtype=args.dinov3_dtype,
                                            optimize=not args.no_optimize)
    except EncoderAccessError as e:
        raise SystemExit(
            f"error: {e}\n"
            "Idol needs gated access to facebook/dinov3-vith16plus-pretrain-lvd1689m and "
            "black-forest-labs/FLUX.2-dev. Accept both on Hugging Face, then run `hf auth login`."
        )

    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        stem = f"step0_raw_{args.num_gaussians}_idol_s{seed}"
        t0 = time.time()
        out = pipe(args.image, mode=args.mode, seed=seed, steps=args.steps, cfg_strength=args.cfg_strength,
                   rescale_t=args.rescale_t, num_gaussians=args.num_gaussians, verbose=True)
        out.gaussian.save_ply(str(out_dir / f"{stem}.ply"))
        out.preprocessed_image.save(str(out_dir / f"{stem}_input.png"))
        (out_dir / f"{stem}_camera.json").write_text(json.dumps(out.camera, indent=2), encoding="utf-8")
        print(f"[idol] seed={seed} done in {time.time() - t0:.1f}s -> {out_dir / (stem + '.ply')}", flush=True)


if __name__ == "__main__":
    main()
