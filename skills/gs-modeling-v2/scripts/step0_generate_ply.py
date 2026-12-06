"""Step 0b: Generate raw 3DGS PLY(s) from the input image with a selectable generator. Both run inside local ComfyUI.

  --generator idol       : speridlabs Idol via the ComfyUI custom node IdolImageToSplat (custom_nodes/ComfyUI-Idol,
                           resources/idol_api_workflow.template.json). All seeds in one prompt (model loaded once).
                           idol.runner "standalone" instead runs scripts/idol_runner.py in idol.python's venv.
  --generator triposplat : the native TripoSplat API workflow (resources/triposplat_api_workflow.template.json).

TripoSplat writes <work_dir>/outputs/step0_raw_{points}_s{seed}.ply, Idol step0_raw_{points}_idol_s{seed}.ply (so both can share a work dir). Idol also writes *_camera.json and *_input.png;
step1_normalize.py --source idol uses the camera to turn the model to face -Y.
"""
import argparse
import json
import mimetypes
import os
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from config_loader import load_config

RES = Path(__file__).resolve().parent.parent / "resources"
BUNDLED_TEMPLATE = RES / "triposplat_api_workflow.template.json"
IDOL_TEMPLATE = RES / "idol_api_workflow.template.json"


def http_json(url: str, data: dict | None = None):
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_image_to_comfyui(api_url: str, image_path: Path) -> str:
    """Upload a local PNG/JPG to ComfyUI /upload/image so LoadImage can read it regardless of work_dir."""
    boundary = f"----gsmodelflows-{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    file_bytes = image_path.read_bytes()
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'.encode("utf-8"),
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8"),
        file_bytes,
        b"\r\n",
        f"--{boundary}\r\n".encode("utf-8"),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{api_url}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    name = res.get("name", image_path.name)
    subfolder = res.get("subfolder", "")
    return f"{subfolder}/{name}" if subfolder else name


# ---------------------------------------------------------------- ComfyUI helpers
def wait_ready(api: str) -> None:
    for _ in range(60):
        try:
            http_json(f"{api}/system_stats")
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"ComfyUI server did not become ready at {api} within 120s")


def resolve_input_image(root: Path, args) -> Path:
    if args.image:
        return Path(args.image)
    cand = root / "01_input" / "front_rgba.png"
    if cand.exists():
        return cand
    return root / "input" / "front_refined.png"


def upload_input(api: str, root: Path, args) -> str:
    local_img = resolve_input_image(root, args)
    if local_img.exists():
        name = upload_image_to_comfyui(api, local_img)
        print(f"Uploaded {local_img} -> ComfyUI input '{name}'", flush=True)
        return name
    print(f"Warning: local image {local_img} not found; assuming '{local_img.name}' already exists in ComfyUI input.",
          flush=True)
    return local_img.name


def run_prompt(api: str, graph: dict, root: Path, stem: str, timeout_s: int) -> list[dict]:
    """Queue graph, wait, save workflow/job JSON, return the output file items."""
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    (root / "outputs").mkdir(parents=True, exist_ok=True)
    (root / "workflows" / f"{stem}_prompt.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
    queued = http_json(f"{api}/prompt", {"prompt": graph})
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Failed to queue prompt: {queued}")
    print(f"Queued prompt_id={prompt_id} ({stem}, api={api})", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        result = http_json(f"{api}/history/{prompt_id}").get(prompt_id)
        if result:
            (root / "workflows" / f"{stem}_job.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            status = result.get("status", {})
            if status.get("status_str") != "success":
                raise RuntimeError(f"ComfyUI job failed: {status}")
            items = []
            for node_out in result.get("outputs", {}).values():
                for v in node_out.values():
                    if isinstance(v, list):
                        items.extend(x for x in v if isinstance(x, dict) and x.get("filename"))
            print(f"Job done in {time.time() - t0:.1f}s", flush=True)
            return items
        time.sleep(3)
    raise RuntimeError(f"Timed out waiting for ComfyUI job {prompt_id} ({timeout_s}s)")


def download(api: str, item: dict, dst: Path) -> None:
    qs = urllib.parse.urlencode({k: item.get(k, "") for k in ("filename", "subfolder", "type")})
    with urllib.request.urlopen(f"{api}/view?{qs}", timeout=120) as r:
        dst.write_bytes(r.read())
    print(f"  -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)


# ---------------------------------------------------------------- Idol
def idol_points(cfg: dict, args) -> int:
    points = args.points or int(cfg.get("idol", {}).get("num_gaussians", 262144))
    if points % 32 != 0:
        points = (points // 32) * 32
        print(f"[idol] num_gaussians rounded down to a multiple of 32: {points}", flush=True)
    if not 32768 <= points <= 1048576:
        raise ValueError(f"Idol num_gaussians must be in [32768, 1048576]: {points}")
    return points


def run_idol_comfyui(cfg: dict, args, seeds: list[int]) -> None:
    i_cfg = cfg.get("idol", {})
    root = Path(cfg["work_dir"])
    api = cfg["comfyui"]["api_url"].rstrip("/")
    points = idol_points(cfg, args)
    template = Path(args.template or i_cfg.get("template_prompt_json") or IDOL_TEMPLATE)
    if not template.exists():
        raise FileNotFoundError(f"Idol ComfyUI API prompt JSON not found: {template}")
    wait_ready(api)
    if "IdolImageToSplat" not in http_json(f"{api}/object_info/IdolImageToSplat"):
        raise RuntimeError("ComfyUI has no IdolImageToSplat node. Install custom_nodes/ComfyUI-Idol and idol-sdk "
                           "into ComfyUI's venv, then restart ComfyUI (see references/stage2_generate.md).")
    graph = json.loads(template.read_text(encoding="utf-8"))
    graph["99"]["inputs"]["image"] = upload_input(api, root, args)
    node = graph["200"]["inputs"]
    node.update(
        seeds=",".join(str(s) for s in seeds), num_gaussians=points,
        mode=str(i_cfg.get("mode", "synthetic")), steps=int(i_cfg.get("steps", 50)),
        cfg_strength=float(i_cfg.get("cfg_strength", 3.0)), rescale_t=float(i_cfg.get("rescale_t", 3.0)),
        weights=str(i_cfg.get("weights", "speridlabs/idol")), dinov3_dtype=str(i_cfg.get("dinov3_dtype", "bf16")),
        optimize=bool(i_cfg.get("optimize", True)), device=str(i_cfg.get("device", "")),
        filename_prefix=f"3d/step0_raw_{points}_idol",
    )
    stem = f"step0_raw_{points}_idol_s{'-'.join(str(s) for s in seeds)}"
    items = run_prompt(api, graph, root, stem, timeout_s=int(i_cfg.get("timeout_s", 1800)) * len(seeds))
    # ComfyUI may add a counter to the prefix; rename to step0_raw_{points}_idol_s{seed}{suffix} locally.
    for seed in seeds:
        for suffix in (".ply", "_camera.json", "_input.png"):
            tail = f"_s{seed}{suffix}"
            item = next((x for x in items if str(x["filename"]).endswith(tail)), None)
            if item is None:
                raise RuntimeError(f"Idol output *{tail} not in job outputs: {[x['filename'] for x in items]}")
            download(api, item, root / "outputs" / f"step0_raw_{points}_idol{tail}")


def resolve_idol_python(i_cfg: dict) -> str:
    py = os.environ.get("GS_IDOL_PYTHON") or i_cfg.get("python") or ""
    if not py:
        raise RuntimeError("idol.runner=standalone needs idol.python (or env GS_IDOL_PYTHON): the python.exe of a "
                           "venv with idol-sdk installed.")
    if not Path(py).exists():
        raise FileNotFoundError(f"Idol python not found: {py}")
    return py


def run_idol_standalone(cfg: dict, args, seeds: list[int]) -> None:
    """Fallback without ComfyUI: scripts/idol_runner.py in idol.python's venv."""
    i_cfg = cfg.get("idol", {})
    root = Path(cfg["work_dir"])
    points = idol_points(cfg, args)
    image = resolve_input_image(root, args)
    if not image.exists():
        raise FileNotFoundError(f"Input image not found: {image}")
    cmd = [
        resolve_idol_python(i_cfg), str(Path(__file__).resolve().parent / "idol_runner.py"),
        "--image", str(image), "--out_dir", str(root / "outputs"),
        "--seeds", ",".join(str(s) for s in seeds),
        "--num_gaussians", str(points),
        "--mode", str(i_cfg.get("mode", "synthetic")),
        "--steps", str(i_cfg.get("steps", 50)),
        "--cfg_strength", str(i_cfg.get("cfg_strength", 3.0)),
        "--rescale_t", str(i_cfg.get("rescale_t", 3.0)),
        "--weights", str(i_cfg.get("weights", "speridlabs/idol")),
        "--dinov3_dtype", str(i_cfg.get("dinov3_dtype", "bf16")),
    ]
    if i_cfg.get("device"):
        cmd += ["--device", str(i_cfg["device"])]
    if not i_cfg.get("optimize", True):
        cmd.append("--no_optimize")
    env = os.environ.copy()
    if i_cfg.get("hf_home"):
        env["HF_HOME"] = str(i_cfg["hf_home"])
        # Moving HF_HOME also moves the token lookup; keep using an existing `hf auth login` token.
        default_token = Path.home() / ".cache" / "huggingface" / "token"
        if ("HF_TOKEN" not in env and "HF_TOKEN_PATH" not in env
                and not (Path(i_cfg["hf_home"]) / "token").exists() and default_token.exists()):
            env["HF_TOKEN_PATH"] = str(default_token)
    print("[idol] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


# ---------------------------------------------------------------- TripoSplat
def run_triposplat(cfg: dict, args, seed: int) -> None:
    root = Path(cfg["work_dir"])
    c_cfg = cfg["comfyui"]
    api = c_cfg["api_url"].rstrip("/")
    points = args.points or int(c_cfg["num_gaussians"])
    tmpl_raw = args.template or c_cfg.get("template_prompt_json") or ""
    template = Path(tmpl_raw) if tmpl_raw else BUNDLED_TEMPLATE
    if not template.exists():
        raise FileNotFoundError(f"ComfyUI TripoSplat API prompt JSON not found: {template} "
                                f"(bundled default: {BUNDLED_TEMPLATE})")
    stem = f"step0_raw_{points}_s{seed}"
    wait_ready(api)
    graph = json.loads(template.read_text(encoding="utf-8"))
    graph["6"]["inputs"]["seed"] = seed
    graph["55"]["inputs"]["num_gaussians"] = points
    graph["99"]["inputs"]["image"] = upload_input(api, root, args)
    graph["51"]["inputs"]["filename_prefix"] = f"3d/{stem}"
    items = run_prompt(api, graph, root, stem, timeout_s=1080)
    ply_item = next((x for x in items if str(x["filename"]).endswith(".ply")), None)
    if not ply_item:
        raise RuntimeError(f"No .ply found in outputs: {items}")
    download(api, ply_item, root / "outputs" / f"{stem}.ply")


def main():
    ap = argparse.ArgumentParser(description="Generate raw 3DGS PLY(s) with Idol or TripoSplat in ComfyUI.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--generator", choices=["idol", "triposplat"], default=None,
                    help="Override config 'generator' (default: config value, else idol; env GS_GENERATOR).")
    ap.add_argument("--image", default=None, help="Local input PNG (default: work_dir/input/front_refined.png).")
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default=None, help="Comma separated seeds, e.g. 46,102,7 (overrides --seed).")
    ap.add_argument("--template", default=None, help="ComfyUI API prompt JSON (default: the bundled one for the generator).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    generator = args.generator or os.environ.get("GS_GENERATOR") or cfg.get("generator", "idol")
    c_cfg = cfg["comfyui"]
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [args.seed if args.seed is not None else int(c_cfg["seed"])]

    if generator == "idol":
        if cfg.get("idol", {}).get("runner", "comfyui") == "standalone":
            run_idol_standalone(cfg, args, seeds)
        else:
            run_idol_comfyui(cfg, args, seeds)
    elif generator == "triposplat":
        for seed in seeds:
            run_triposplat(cfg, args, seed)
    else:
        raise ValueError(f"Unknown generator: {generator}")


if __name__ == "__main__":
    main()
