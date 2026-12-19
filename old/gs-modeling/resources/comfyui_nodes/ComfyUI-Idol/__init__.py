"""ComfyUI node for speridlabs Idol (single image -> 3D Gaussian Splatting PLY).

https://github.com/speridlabs/idol-sdk  (pip install -e idol-sdk into ComfyUI's venv)

IdolImageToSplat writes, per seed, into output/<filename_prefix dir>:
  <name>_s<seed>.ply          Idol gaussians (SH0, logit opacity, log scale)
  <name>_s<seed>_camera.json  Idol's estimated camera (yaw, pitch, radius, fov)
  <name>_s<seed>_input.png    the preprocessed image Idol saw
and lists all three in the node's UI output so API clients can download them via /view.
HF cache / token: see prestartup_script.py (idol_env.json).
"""
import gc
import json
import os
import time

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import folder_paths

_PIPE = {"key": None, "pipe": None}


def _to_pil(image, alpha):
    rgb = (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)  # H,W,3
    if alpha is None:
        return Image.fromarray(rgb, "RGB")
    a = alpha[0] if alpha.dim() == 3 else alpha
    a = a.clamp(0, 1).cpu().numpy()
    if a.shape != rgb.shape[:2] or a.min() > 0.999:  # no real alpha -> let Idol's BiRefNet cut it out
        return Image.fromarray(rgb, "RGB")
    return Image.fromarray(np.dstack([rgb, (a * 255).round().astype(np.uint8)]), "RGBA")


def _get_pipe(weights, dinov3_dtype, optimize, device):
    from idol import IdolPipeline
    from idol.conditioning import EncoderAccessError

    if optimize:
        import importlib.util
        if importlib.util.find_spec("triton") is None:  # torch.compile (inductor) needs Triton; not on stock Windows
            print("[Idol] triton not found -> optimize=False (no torch.compile)", flush=True)
            optimize = False
    key = (weights, dinov3_dtype, optimize, device)
    if _PIPE["key"] == key:
        return _PIPE["pipe"]
    _free_pipe()
    try:
        pipe = IdolPipeline.from_pretrained(weights, device=device or None, dinov3_dtype=dinov3_dtype,
                                            optimize=optimize)
    except EncoderAccessError as e:
        raise RuntimeError(
            f"{e}\nIdol needs gated access to facebook/dinov3-vith16plus-pretrain-lvd1689m and "
            "black-forest-labs/FLUX.2-dev (accept on Hugging Face, then `hf auth login`).") from e
    _PIPE.update(key=key, pipe=pipe)
    return pipe


def _free_pipe():
    if _PIPE["pipe"] is not None:
        _PIPE.update(key=None, pipe=None)
        gc.collect()
        mm.soft_empty_cache()


class IdolImageToSplat:
    CATEGORY = "3d/idol"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ply_paths",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seeds": ("STRING", {"default": "46", "tooltip": "Comma separated, e.g. 46,102,7"}),
                "num_gaussians": ("INT", {"default": 262144, "min": 32768, "max": 1048576, "step": 32}),
                "mode": (["synthetic", "real"], {"default": "synthetic"}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 200}),
                "cfg_strength": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "rescale_t": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "filename_prefix": ("STRING", {"default": "3d/step0_raw_262144"}),
            },
            "optional": {
                "alpha": ("MASK", {"tooltip": "Object alpha (1 = object). LoadImage's MASK is inverted: use InvertMask."}),
                "weights": ("STRING", {"default": "speridlabs/idol"}),
                "dinov3_dtype": (["bf16", "fp32"], {"default": "bf16"}),
                "optimize": ("BOOLEAN", {"default": True}),
                "keep_loaded": ("BOOLEAN", {"default": False}),
                "device": ("STRING", {"default": ""}),
            },
        }

    def run(self, image, seeds, num_gaussians, mode, steps, cfg_strength, rescale_t, filename_prefix,
            alpha=None, weights="speridlabs/idol", dinov3_dtype="bf16", optimize=True, keep_loaded=False,
            device=""):
        num_gaussians = (int(num_gaussians) // 32) * 32
        seed_list = [int(s) for s in str(seeds).replace(" ", "").split(",") if s]
        if not seed_list:
            raise ValueError("seeds is empty")
        pil = _to_pil(image, alpha)

        # Idol peaks ~7 GB; give it the GPU.
        mm.unload_all_models()
        mm.soft_empty_cache()

        out_root = folder_paths.get_output_directory()
        full_dir, base, _, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_root)
        os.makedirs(full_dir, exist_ok=True)
        items, paths = [], []
        try:
            pipe = _get_pipe(weights, dinov3_dtype, bool(optimize), device)
            for seed in seed_list:
                stem = f"{base}_s{seed}"
                t0 = time.time()
                with torch.inference_mode(False):
                    out = pipe(pil, mode=mode, seed=seed, steps=steps, cfg_strength=cfg_strength,
                               rescale_t=rescale_t, num_gaussians=num_gaussians, verbose=True)
                ply = os.path.join(full_dir, f"{stem}.ply")
                out.gaussian.save_ply(ply)
                out.preprocessed_image.save(os.path.join(full_dir, f"{stem}_input.png"))
                with open(os.path.join(full_dir, f"{stem}_camera.json"), "w", encoding="utf-8") as f:
                    json.dump(out.camera, f, indent=2)
                for suffix in (".ply", "_camera.json", "_input.png"):
                    items.append({"filename": stem + suffix, "subfolder": subfolder, "type": "output"})
                paths.append(ply)
                print(f"[Idol] seed={seed} done in {time.time() - t0:.1f}s -> {ply}", flush=True)
                del out
        finally:
            if not keep_loaded:
                _free_pipe()
        return {"ui": {"idol_files": items}, "result": ("\n".join(paths),)}


NODE_CLASS_MAPPINGS = {"IdolImageToSplat": IdolImageToSplat}
NODE_DISPLAY_NAME_MAPPINGS = {"IdolImageToSplat": "Idol Image to Splat (PLY)"}
