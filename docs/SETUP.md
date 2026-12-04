English | [日本語](SETUP.ja.md)

# Environment Setup Guide (`gs-modelflows`)

This guide helps humans and coding agents (Antigravity, Claude Code, Codex) set up all dependencies from scratch.
Run `python check_env.py` at any time to verify which flows are ready.

---

## 1. Python Environment (Required for all flows)

Python 3.10+ is required.

```bash
pip install -e ".[all]"
```

This installs `numpy`, `scipy`, `pillow`, `opencv-python`, `imageio`, `imageio-ffmpeg`, `scikit-image`, and `torch`.
For GPU acceleration in `gs-to-mesh`, install a CUDA-enabled PyTorch wheel matching your driver if `torch_cuda` is `false`.

---

## 2. Spark GPU Renderer (Required for `gs-modeling` QA & `gs-to-sprite`)

Requires **Node.js 18+** and **Google Chrome / Chromium**.

```bash
cd renderer/spark_demo
npm install
npm run sync-vendor
```

If you install skills globally (`python install_skills.py --target all`), set `GS_SPARK_DIR` to the absolute path of `renderer/spark_demo` so skills can locate `capture.mjs` from any workspace:

```bash
# Example (Linux/macOS)
export GS_SPARK_DIR="/path/to/gs-modelflows/renderer/spark_demo"

# Example (PowerShell)
$env:GS_SPARK_DIR = "C:\path\to\gs-modelflows\renderer\spark_demo"
```

`render_views.py` (Spark backend) finds the three/spark `vendor/` files via `--vendor`, then `SPARK_VENDOR`, then `$GS_SPARK_DIR/vendor` (or `renderer/spark_demo/vendor` next to the skill). Global installs don't copy `vendor/`, so keep `GS_SPARK_DIR` pointed at the synced repo renderer.

---

## 3. Blender CLI (Required for `gs-to-mesh` & `gs-modeling` rig previews)

Install **Blender 4.2+** (tested on Blender 5.1) and ensure `blender` is on `PATH` or set `GS_BLENDER_BIN`.

---

## 4. Local ComfyUI for image-to-3DGS generation

`gs-to-sprite` and `gs-to-mesh` work **without** ComfyUI (using any existing `.ply` file).
To generate new 3DGS `.ply` models from a 2D image via `step0_generate_ply.py`:

Install ComfyUI (`>= 0.41.0`) and start it on port `8188` (or set `GS_COMFYUI_URL` to match your port).

**New setup? Start with IDOL (4a).** TripoSplat is optional: you do not need its nodes or weights to run IDOL. A clone or skill install does not install the IDOL SDK, ComfyUI node, or model weights.

### 4a. IDOL (default)

`step0_generate_ply.py` uses **speridlabs Idol** by default (`"generator": "idol"`; switch with `"generator": "triposplat"` or `--generator triposplat`). Idol runs inside the same ComfyUI through the bundled custom node `IdolImageToSplat`:

1. Install [idol-sdk](https://github.com/speridlabs/idol-sdk) into ComfyUI's Python environment (`<venv>/python -m pip install -e <idol-sdk>`). Record `pip freeze` first: it can change the diffusers / huggingface_hub versions.
2. Copy `skills/gs-modeling/resources/comfyui_nodes/ComfyUI-Idol` into ComfyUI's `custom_nodes` (`<base-directory>/custom_nodes` when ComfyUI is started with `--base-directory`).
3. Accept the gated model terms for `facebook/dinov3-vith16plus-pretrain-lvd1689m` and `black-forest-labs/FLUX.2-dev` on Hugging Face and run `hf auth login`. The Idol weights (`speridlabs/idol`) and these models are downloaded at first run and are subject to their own licenses — check each model card before use.
4. (Optional) To keep the Hugging Face cache elsewhere, write `{"hf_home": "<path>"}` to the copied node's `idol_env.json`.
5. Restart ComfyUI and confirm `/object_info/IdolImageToSplat` is not empty.

Idol needs up to ~7.2 GB VRAM; without Triton (typical on Windows) `torch.compile` is disabled automatically. `step1_normalize.py` detects Idol output by the `<stem>_camera.json` written next to the PLY. Details: [IDOL generation reference](../skills/gs-modeling/references/stage2_generate.md).

For a smoke test from the repository root, copy the [config template](../skills/gs-modeling/resources/character_config.template.json) to `character_config.json` and save a prepared transparent input as `front_rgba.png`. With no override this uses IDOL:

```bash
python skills/gs-modeling/scripts/step0_generate_ply.py --config character_config.json --image front_rgba.png --seed 46
```

### 4b. TripoSplat (optional)

To opt in to TripoSplat, use `"generator": "triposplat"` in the config or add `--generator triposplat` to the smoke-test command above. Precedence is `--generator`, then `GS_GENERATOR`, then the config, then IDOL.

Following the official ComfyUI TripoSplat tutorial ([https://docs.comfy.org/tutorials/3d/triposplat](https://docs.comfy.org/tutorials/3d/triposplat)), install the **TripoSplat** nodes and place the weights referenced by `skills/gs-modeling/resources/triposplat_api_workflow.template.json` under `ComfyUI/models/`:

| File | Save Path (under `ComfyUI/models/`) | Role | Download | License Reference | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `triposplat_fp16.safetensors` | `diffusion_models/` | TripoSplat UNet (diffusion model) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/diffusion_models/triposplat_fp16.safetensors) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |
| `triposplat_vae_decoder_fp16.safetensors` | `vae/` | TripoSplat VAE Decoder | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/vae/triposplat_vae_decoder_fp16.safetensors) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |
| `dino_v3_vit_h.safetensors` | `clip_vision/` | CLIP Vision encoder | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/clip_vision/dino_v3_vit_h.safetensors) | Meta official ([facebook/dinov3-vith16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) / [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)) | DINOv3 License (Meta custom license: commercial use allowed, military use prohibited, license must be included on redistribution) |
| `flux2-vae.safetensors` | `vae/` | VAE (latent conditioning) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/vae/flux2-vae.safetensors) | Black Forest Labs official ([bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2) / [black-forest-labs/flux2](https://github.com/black-forest-labs/flux2)) | Apache 2.0 (BFL official). Note: some mirrors list a non-commercial license (e.g. derived from FLUX.2-klein-9B) — **obtain from the official release or a source explicitly stating Apache 2.0** |
| `birefnet.safetensors` *(optional)* | `background_removal/` | Background removal | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/background_removal/birefnet.safetensors) | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT |

*Please check the original license text for the latest terms.*

- (Optional) Install **BiRefNet** in ComfyUI if you prefer neural background removal over `step0_prep_image.py`.
- (Optional) Set `GS_COMFYUI_DIR` to your ComfyUI root so `gs-to-mesh/scripts/extract_density_mesh.py` can use ComfyUI's GPU `_splat_density` kernel instead of the built-in PyTorch fallback.

---

## 5. Verify Setup

```bash
python check_env.py
```

Check `flow_readiness` in the JSON output to see which of `gs-modeling`, `gs-to-sprite`, and `gs-to-mesh` are ready to run.
