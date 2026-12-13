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

    # select_points --out compact summary + external ID files + qa.stages filter
    sel_out = tmp/"ids"/"box.npy"
    sel = subprocess.run([sys.executable,"-B",str(here/"select_points.py"),str(out/"raw.npz"),
                          "0","0","-10","80","80","10","--out",str(sel_out)],capture_output=True,text=True)
    assert sel.returncode==0, sel.stderr
    sel_summary = json.loads(sel.stdout)
    assert sel_summary["total"]==25 and len(sel_summary["sample_ids"])==5 and sel_summary["sha256"]==sha(sel_out)
    assert len(np.load(sel_out, allow_pickle=False))==25

    ids_dir = tmp/"ids"
    np.save(ids_dir/"freeze.npy", np.array([0], dtype=np.int64))
    (ids_dir/"replace.txt").write_text("# face replace\n12\n", encoding="utf-8")
    (ids_dir/"hair_start.json").write_text(json.dumps({"ids":[1,2]}), encoding="utf-8")
    np.save(ids_dir/"fringe.npy", np.array([1,2,3], dtype=np.int64))
    cfg_ext = json.loads(json.dumps(cfg))
    cfg_ext["freeze"] = "ids/freeze.npy"
    cfg_ext["face"]["observed"]["replace"] = "ids/replace.txt"
    cfg_ext["hair"][0]["observed"]["start"] = "ids/hair_start.json"
    cfg_ext["fringe"]["observed"]["ids"] = "ids/fringe.npy"
    cfg_ext["qa"] = dict(size=128, frames=0, stages=["raw","final"])
    write(tmp/"cfg_ext.json", cfg_ext)
    out_ext = tmp/"ext_ids"
    res_ext = subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run),str(out_ext),
                              "--refine","--config",str(tmp/"cfg_ext.json")],capture_output=True,text=True)
    assert res_ext.returncode==0, res_ext.stderr
    qa_ext = read(out_ext/"qa.json")
    assert qa_ext["qa"]["stages"]==["raw","fringe"]
    assert Image.open(out_ext/"qa.png").size==(512,304)
    assert set(qa_ext["id_files"].keys())=={"ids/freeze.npy","ids/replace.txt","ids/hair_start.json","ids/fringe.npy"}
    assert qa_ext["id_files"]["ids/freeze.npy"]==sha(ids_dir/"freeze.npy")
    assert PlyData.read(out_ext/"final.ply")["vertex"].data[0].tobytes()==v[0].tobytes()

    cfg_ext["qa"]["stages"] = ["raw","nonexistent"]
    write(tmp/"cfg_ext_bad.json", cfg_ext)
    res_bad_stage = subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run),str(tmp/"ext_bad_stage"),
                                    "--refine","--config",str(tmp/"cfg_ext_bad.json")],capture_output=True,text=True)
    assert res_bad_stage.returncode!=0

    # align + prune + attach test (with frozen point protection and index remapping)
    np.save(ids_dir/"prune.npy", np.array([24], dtype=np.int64))
    np.save(ids_dir/"attach_part.npy", np.array([20,21,22], dtype=np.int64))
    cfg_apa = dict(
        raw_hash=sha(run/"raw.ply"),
        front_hash=sha(run/"front.png"),
        freeze=[0],
        qa=dict(size=128, frames=0, stages=["raw","final"]),
        align=dict(
            observed=dict(source="synthetic tilt check"),
            assumed=dict(reason="rotate 5 deg pitch", rotate_deg=[5.0, 0.0, 0.0], pivot=[40.0, 40.0, 0.0])
        ),
        prune=dict(
            observed=dict(source="synthetic outlier", ids="ids/prune.npy"),
            assumed=dict(reason="remove single outlier")
        ),
        attach=[dict(
            observed=dict(source="synthetic detached part", ids="ids/attach_part.npy", from_=[40.0, 60.0, -5.0]),
            assumed=dict(reason="move detached part to body", to=[40.0, 60.0, 0.0], rotate_deg=[0.0, 3.0, 0.0])
        )]
    )
    # Fix key name "from" (reserved keyword in Python dict() call)
    cfg_apa["attach"][0]["observed"]["from"] = cfg_apa["attach"][0]["observed"].pop("from_")
    write(tmp/"cfg_apa.json", cfg_apa)
    out_apa = tmp/"apa"
    res_apa = subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run),str(out_apa),
                              "--refine","--config",str(tmp/"cfg_apa.json")],capture_output=True,text=True)
    assert res_apa.returncode==0, res_apa.stderr
    qa_apa = read(out_apa/"qa.json")
    assert [s["stage"] for s in qa_apa["stages"]]==["align","prune","attach"]
    assert qa_apa["stages"][1]["removed"]==1 and qa_apa["stages"][1]["after"]==24
    assert qa_apa["stages"][2]["parts"][0]["count"]==3
    assert PlyData.read(out_apa/"final.ply")["vertex"].data[0].tobytes()==v[0].tobytes()

    # Guard: pruning a frozen point must fail
    cfg_apa_bad = json.loads(json.dumps(cfg_apa))
    cfg_apa_bad["prune"]["observed"]["ids"] = [0]
    write(tmp/"cfg_apa_bad.json", cfg_apa_bad)
    res_apa_bad = subprocess.run([sys.executable,"-B",str(here/"run.py"),str(run),str(tmp/"apa_bad"),
                                  "--refine","--config",str(tmp/"cfg_apa_bad.json")],capture_output=True,text=True)
    assert res_apa_bad.returncode!=0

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
    print("PASS: stages, frozen vertex, external ID files, select_points --out, qa.stages, MP4, skip, overwrite guard, hashes, missing IDOL")
