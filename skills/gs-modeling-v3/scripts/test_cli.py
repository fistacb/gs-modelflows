"""Temporary synthetic IDOL-format fixture for exercising the CLI, never a production generator."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
import numpy as np
from stages import sha, read, write

here = Path(__file__).resolve().parent
root = Path("work")
root.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root) as folder:
    tmp = Path(folder)
    run = tmp/"synthetic"
    run.mkdir()
    img = Image.new("RGBA", (80,80))
    ImageDraw.Draw(img).rectangle((18,18,62,62), fill=(255,180,140,255))
    img.save(run/"front.png")
    img.save(tmp/"side.png")
    write(run/"camera.json",dict(yaw=np.pi,pitch=0.))
    keys = list("xyz") + [f"f_dc_{i}" for i in range(3)] + ["opacity"] + [
        f"{name}_{i}" for name,n in [("scale",3),("rot",4)] for i in range(n)]
    v = np.zeros(25, dtype=[(key,"f4") for key in keys])
    v["x"] = np.tile(np.linspace(-.5,.5,5),5)
    v["y"] = np.repeat(np.linspace(-.5,.5,5),5)
    v["rot_0"] = 1
    v["opacity"] = 4
    for i in range(3):
        v[f"scale_{i}"] = -2.8
    PlyData([PlyElement.describe(v,"vertex")]).write(run/"raw.ply")
    write(run/"run.json",dict(engine="speridlabs/idol",synthetic=True,front="front.png",
          raw_hash=sha(run/"raw.ply"),camera_hash=sha(run/"camera.json"),source_hash=sha(run/"front.png")))
    cfg = read(here.parent/"references"/"synthetic.json")
    cfg.update(front_hash=sha(run/"front.png"),raw_hash=sha(run/"raw.ply"))
    cfg["face"]["profile_hash"] = sha(tmp/"side.png")

    def invoke(name, expect=True):
        write(tmp/"cfg.json",cfg)
        out = tmp/name
        result = subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run),str(out),
                                 "--refine","--config",str(tmp/"cfg.json")],capture_output=True,text=True)
        assert (result.returncode==0)==expect, result.stderr
        return out

    out = invoke("all")
    assert [s["stage"] for s in read(out/"qa.json")["stages"]]==["contour","face","hair","fringe"]
    assert sha(out/"raw.ply")==sha(run/"raw.ply") and sha(out/"fringe.ply")==sha(out/"final.ply")
    assert (out/"turn.mp4").stat().st_size>100
    assert Image.open(out/"face-check.png").size==(512,304)
    with np.load(out/"surface.npz") as mesh:
        assert np.allclose(np.linalg.norm(mesh["normals"],axis=2),1)
    assert Image.open(out/"qa.png").size==(512,760)
    assert PlyData.read(out/"final.ply")["vertex"].data[0].tobytes()==v[0].tobytes()
    invoke("all",False)
    cfg["qa"]["frames"]=0
    cfg["face"]["profile_hash"]="invalid"
    invoke("wrong_side",False)
    cfg["face"]["approved"]=False
    cfg.pop("hair")
    cfg.pop("fringe")
    out = invoke("skip")
    assert not (out/"face.ply").exists() and "skipped" in read(out/"qa.json")["stages"][1]
    cfg["raw_hash"]="wrong"
    invoke("wrong",False)
    bad=subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run/"front.png"),
                        str(tmp/"no_engine"),"--idol-python",str(tmp/"absent")],capture_output=True)
    assert bad.returncode and not (tmp/"no_engine"/"final.ply").exists()
    print("PASS: stages, frozen vertex, MP4, skip, overwrite guard, hashes, missing IDOL")
