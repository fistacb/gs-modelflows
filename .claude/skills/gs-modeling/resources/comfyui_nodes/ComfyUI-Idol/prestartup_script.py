"""Runs before ComfyUI imports anything: point the Hugging Face cache used by Idol at idol_env.json's hf_home.

idol_env.json (next to this file): {"hf_home": "D:/path/to/hf-home"}
Existing HF_HOME / HF_TOKEN / HF_TOKEN_PATH in the environment win. When HF_HOME moves, the token lookup moves
with it, so an existing `hf auth login` token in ~/.cache/huggingface/token is kept via HF_TOKEN_PATH.
"""
import json
import os
from pathlib import Path

_cfg = Path(__file__).with_name("idol_env.json")
if _cfg.exists() and "HF_HOME" not in os.environ:
    hf_home = json.loads(_cfg.read_text(encoding="utf-8")).get("hf_home")
    if hf_home:
        os.environ["HF_HOME"] = hf_home
        default_token = Path.home() / ".cache" / "huggingface" / "token"
        if ("HF_TOKEN" not in os.environ and "HF_TOKEN_PATH" not in os.environ
                and not (Path(hf_home) / "token").exists() and default_token.exists()):
            os.environ["HF_TOKEN_PATH"] = str(default_token)
        print(f"[ComfyUI-Idol] HF_HOME={hf_home}", flush=True)
