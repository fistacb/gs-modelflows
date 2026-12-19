#!/usr/bin/env python3
"""Environment diagnostics for gs-modelflows (designed for both humans and coding agents)."""
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def check_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def find_chrome() -> str | None:
    if os.environ.get("SPARK_CHROME"):
        return os.environ["SPARK_CHROME"]
    candidates = [
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return shutil.which("google-chrome") or shutil.which("chromium")


def check_comfyui(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/system_stats", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def check_idol_python(idol_python: str | None) -> tuple[str, bool]:
    """Check whether speridlabs/idol can be imported in GS_IDOL_PYTHON (or current Python)."""
    py_exe = idol_python or sys.executable
    if idol_python and not Path(idol_python).is_file():
        return py_exe, False
    if py_exe == sys.executable:
        return py_exe, importlib.util.find_spec("idol") is not None
    try:
        res = subprocess.run(
            [py_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('idol') else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return py_exe, res.returncode == 0
    except Exception:
        return py_exe, False


def main() -> None:
    spark_dir = Path(os.environ.get("GS_SPARK_DIR") or (REPO_ROOT / "renderer" / "spark_demo"))
    vendor_files = ["three.module.js", "three.core.js", "Pass.js", "spark.module.min.js"]
    vendor_ok = all((spark_dir / "vendor" / f).exists() for f in vendor_files)

    comfy_url = os.environ.get("GS_COMFYUI_URL", "http://127.0.0.1:8188")
    blender_bin = os.environ.get("GS_BLENDER_BIN") or shutil.which("blender")

    np_ok = check_module("numpy")
    sp_ok = check_module("scipy")
    pil_ok = check_module("PIL")
    cv2_ok = check_module("cv2")
    ply_ok = check_module("plyfile")
    imgio_ok = check_module("imageio")
    ffmpeg_ok = check_module("imageio_ffmpeg")
    skimg_ok = check_module("skimage")
    torch_ok = check_module("torch")
    cuda_ok = False
    if torch_ok:
        import torch

        cuda_ok = bool(torch.cuda.is_available())

    idol_py, idol_ok = check_idol_python(os.environ.get("GS_IDOL_PYTHON"))
    v3_base_ok = bool(np_ok and sp_ok and pil_ok and ply_ok)

    report = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "python_modules": {
            "numpy": np_ok,
            "scipy": sp_ok,
            "PIL": pil_ok,
            "cv2": cv2_ok,
            "plyfile": ply_ok,
            "imageio": imgio_ok,
            "imageio_ffmpeg": ffmpeg_ok,
            "skimage": skimg_ok,
            "torch": torch_ok,
            "torch_cuda": cuda_ok,
        },
        "tools": {
            "node": shutil.which("node"),
            "npm": shutil.which("npm"),
            "chrome": find_chrome(),
            "blender": blender_bin,
        },
        "idol_sdk": {
            "python": idol_py,
            "env_var": os.environ.get("GS_IDOL_PYTHON"),
            "importable": idol_ok,
            "hf_home": os.environ.get("HF_HOME"),
        },
        "spark_renderer": {
            "dir": str(spark_dir),
            "capture_mjs": (spark_dir / "capture.mjs").exists(),
            "vendor_synced": vendor_ok,
        },
        "comfyui": {
            "url": comfy_url,
            "dir": os.environ.get("GS_COMFYUI_DIR"),
            "reachable": check_comfyui(comfy_url),
        },
        "legacy_flow_readiness": {
            "gs-modeling-v3": bool(v3_base_ok and idol_ok),
            "gs-modeling-v3-refine-only": v3_base_ok,
            "gs-rig-v3": v3_base_ok,
            "gs-modeling": bool(np_ok and sp_ok and pil_ok and cv2_ok and shutil.which("node") and find_chrome() and vendor_ok),
        },
        "flow_readiness": {
            "gs-character-modeling": bool(np_ok and sp_ok and pil_ok),
            "gs-mascot-modeling": bool(np_ok and sp_ok and pil_ok and cv2_ok),
            "gs-prop-modeling": bool(np_ok and sp_ok and pil_ok),
            "gs-to-sprite": bool(np_ok and pil_ok and shutil.which("node") and find_chrome() and vendor_ok),
            "gs-to-mesh": bool(np_ok and sp_ok and skimg_ok and torch_ok and blender_bin),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
