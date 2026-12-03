"""Run from the repo root (no GPU needed)."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

skill = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(skill.parent / "gs-to-sprite" / "scripts"))
import render_hd2d_sprites as renderer
from ply_io import write_ply
from view_correct import load_profile, resolve

profile = skill / "assets" / "head-turn.json"
keys = load_profile(profile)
assert resolve(keys, 0) == resolve(keys, 360) == {}
assert resolve(keys, -45) == resolve(keys, 315) == {"head": (0., 0., -10.)}
assert resolve(keys, 22.5) == {"head": (0., 0., 5.)}
assert resolve(keys, 337.5) == {"head": (0., 0., -5.)}

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    model = tmp / "v1"
    model.mkdir()
    rng = np.random.default_rng(41)
    data = np.zeros(240, dtype=[(k, "<f4") for k in
                                ("x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3")])
    data["x"] = rng.normal(0.03, 0.018, len(data))
    data["y"] = rng.normal(0, 0.015, len(data))
    data["z"] = np.repeat([0.15, 0.85], 120) + rng.normal(0, 0.03, len(data))
    data["rot_0"] = 1
    master = model / "master.ply"
    write_ply(master, data)
    source_hash = hashlib.sha256(master.read_bytes()).digest()
    rig = model / "rig_skeleton.json"
    rig.write_text(json.dumps({"bones": {
        "root": {"parent": None, "head": [0, 0, 0.1], "tail": [0, 0, 0.4]},
        "head": {"parent": "root", "head": [0, 0, 0.7], "tail": [0, 0, 0.95]},
    }}))
    invalid = tmp / "invalid.json"
    for raw in ('{"version":1,"keys":[{"yaw_deg":0,"rot_deg":{}},{"yaw_deg":360,"rot_deg":{}}]}',
                '{"version":1,"keys":[{"yaw_deg":0,"rot_deg":{}},{"yaw_deg":NaN,"rot_deg":{}}]}'):
        invalid.write_text(raw)
        try:
            load_profile(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid profile was accepted")

    # Substitute only the renderer: capture the actual caller's PLYs and give it
    # simple color outputs so the CLI continues through spritesheet generation.
    batches = []
    def fake_render(work, shots, **kwargs):
        batches.append(shots)
        result = []
        for i, shot in enumerate(shots):
            assert shot["plys"][0].is_file()
            color = work / f"mock_{i}.png"
            bitmap = Image.new("RGBA", (kwargs["width"], kwargs["height"]))
            bitmap.paste((255, 60, 110, 255), (18, 20, 45, 49))
            bitmap.save(color)
            result.append({"color": color})
        return result

    renderer.render_batch_vork = fake_render
    renderer.resolve_vork_exe = lambda: Path("/not-used-by-mock")
    for prefix, extra in (("base", []), ("on", ["--view-correct-profile", str(profile)])):
        sys.argv = ["render_hd2d_sprites.py", "--char-v1", str(model),
                    "--spark-dir", str(tmp / "spark"), "--out-dir", str(tmp / prefix),
                    "--backend", "vork", "--num-frames", "2", "--render-res", "64",
                    "--size", "48", "--directions", "front:0,diag:45,side:90",
                    "--job-name", prefix, *extra]
        renderer.main()
        assert list((tmp / prefix).glob("spritesheet*.png"))

    base, on = batches
    assert len(base) == len(on) == 6
    for i, (a, b) in enumerate(zip(base, on)):
        assert a["yaw"] == b["yaw"]
        geo_same = a["plys"][0].read_bytes() == b["plys"][0].read_bytes()
        assert geo_same == (b["yaw"] != 45), (i, b["yaw"])
    assert on[0]["plys"] == on[4]["plys"], "Neutral views should reuse the same generated frames"
    assert hashlib.sha256(master.read_bytes()).digest() == source_hash
print("PASS: cyclic interpolation, profile validation, baseline equality, 45° deformation, neutral geometry reuse; rendering stubbed")
