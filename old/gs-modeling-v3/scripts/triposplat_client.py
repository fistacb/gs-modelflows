"""TripoSplat through ComfyUI (core TripoSplat nodes); comfy() starts one for the run if none answers. Standard library only."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import uuid

WORKFLOW = Path(__file__).resolve().parent.parent/"resources"/"triposplat_workflow.json"
# TripoSplat writes Up = -Y and the figure faces +X; rows are side, down, toward as register() expects.
# Measured on two designs: +X front beats -X by 2.6-2.8 dE, +Z side matches the drawing's left-right.
FRAME = [[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]]


def _get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url, body, headers, timeout=60):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8")
    return json.loads(body) if body.strip() else None


def generate(api, image, out, seed, points, log, timeout=1800):
    api = api.rstrip("/")
    _get(f"{api}/system_stats", timeout=10)
    boundary = f"----gsv3-{uuid.uuid4().hex}"
    body = b"".join([f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
                     f"filename=\"gsv3_{uuid.uuid4().hex[:8]}.png\"\r\nContent-Type: image/png\r\n\r\n".encode(),
                     Path(image).read_bytes(), f"\r\n--{boundary}--\r\n".encode()])
    up = _post(f"{api}/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    name = f"{up['subfolder']}/{up['name']}" if up.get("subfolder") else up["name"]
    graph = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    graph["99"]["inputs"]["image"] = name
    graph["6"]["inputs"]["seed"] = seed
    graph["55"]["inputs"]["num_gaussians"] = points
    graph["51"]["inputs"]["filename_prefix"] = f"3d/gsv3_triposplat_{points}_s{seed}"
    (out/"workflow.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
    pid = _post(f"{api}/prompt", json.dumps({"prompt": graph}).encode(), {"Content-Type": "application/json"})["prompt_id"]
    log.write(f"[triposplat] {api} prompt_id={pid} seed={seed} points={points} input={name}\n")
    t0 = time.time()
    while time.time()-t0 < timeout:
        job = _get(f"{api}/history/{pid}").get(pid)
        if job:
            status = job.get("status", {})
            log.write(json.dumps(status)+"\n")
            if status.get("status_str") != "success":
                raise RuntimeError(f"ComfyUI job failed: {status.get('status_str')}")
            items = [x for node in job.get("outputs", {}).values() for vals in node.values()
                     if isinstance(vals, list) for x in vals if isinstance(x, dict) and str(x.get("filename", "")).endswith(".ply")]
            if not items:
                raise RuntimeError("TripoSplat job produced no PLY")
            qs = urllib.parse.urlencode({k: items[0].get(k, "") for k in ("filename", "subfolder", "type")})
            with urllib.request.urlopen(f"{api}/view?{qs}", timeout=300) as r:
                (out/"raw.ply").write_bytes(r.read())
            log.write(f"[triposplat] done in {time.time()-t0:.1f}s\n")
            try:  # hand the VRAM back for the other engine
                _post(f"{api}/free", json.dumps(dict(unload_models=True, free_memory=True)).encode(),
                      {"Content-Type": "application/json"}, timeout=30)
            except Exception as exc:
                log.write(f"[triposplat] /free failed: {exc}\n")
            (out/"camera.json").write_text(json.dumps(dict(engine="triposplat", guess=FRAME), indent=2), encoding="utf-8")
            return
        time.sleep(3)
    raise RuntimeError(f"TripoSplat timed out after {timeout}s")


def reachable(api):
    try:
        _get(f"{api.rstrip('/')}/system_stats", timeout=5)
        return True
    except Exception:
        return False


@contextlib.contextmanager
def comfy(api, python, main, model_paths, log, ready_timeout=300):
    """Use the ComfyUI at api if it answers; otherwise start one for this run and stop it afterwards."""
    if reachable(api):
        log.write(f"[triposplat] using running ComfyUI at {api}\n")
        yield
        return
    if not (python and main):
        raise RuntimeError("ComfyUI is not running and GS_COMFY_PYTHON / GS_COMFY_MAIN are not set, so it cannot be started")
    port = urllib.parse.urlparse(api).port or 8188
    with tempfile.TemporaryDirectory(prefix="gsv3-comfy-") as base:
        cmd = [python, main, "--base-directory", base, "--listen", "127.0.0.1", "--port", str(port),
               "--disable-all-custom-nodes", "--disable-auto-launch"]
        if model_paths:
            cmd += ["--extra-model-paths-config", model_paths]
        log.write("[triposplat] starting ComfyUI: " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"))
        try:
            t0 = time.time()
            while not reachable(api):
                if proc.poll() is not None:
                    raise RuntimeError(f"ComfyUI exited with code {proc.returncode} before it was ready")
                if time.time()-t0 > ready_timeout:
                    raise RuntimeError(f"ComfyUI not ready after {ready_timeout}s")
                time.sleep(3)
            log.write(f"[triposplat] ComfyUI ready in {time.time()-t0:.1f}s\n")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.write("[triposplat] ComfyUI stopped\n")
