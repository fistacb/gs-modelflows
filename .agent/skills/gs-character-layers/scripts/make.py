"""From one design drawing to a character whose clothes come off: measure, place, build, check.

python make.py draft WORK        First regions of every figure, for the agent who writes WORK/parts.json.
python make.py find WORK         Looks once more for the parts that parts.json places inside a larger region.
python make.py measure WORK      Reads WORK/draft, WORK/parts.json and WORK/relations.json, writes WORK/measured.
python make.py place WORK        Reads WORK/measured and WORK/relations.json, writes WORK/placed.
python make.py build WORK OUT    Makes the surfaces from WORK/placed, writes WORK/surface, lays the splats on them, assembles them and draws them beside the drawing.
python make.py fit SOURCE WEARER OUT   Makes the clothes of one WORK for the body of another and builds them.
Clothes are changed with gs-character-rig: wardrobe.py dress, on OUT/set.

Folders of the models: --comfy or GS_COMFYUI_DIR, --comfy-python or GS_COMFYUI_PYTHON, --pose or GS_POSE_DIR.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]),str(HERE),str(HERE.parents[1]/"gs-character-modeling/scripts"),str(HERE.parents[1]/"gs-character-rig/scripts")]
import build
import measure
import refit
import review
import schema
import settle
import surface
from schema import read,save

INPUTS = dict(measured=("draft","parts.json","relations.json"),placed=("measured","relations.json")) # What a step reads: results of the step before it, or answers of the agent.


def digest(paths, root, prefix=""):
    """{name: SHA-256} of every file that is there, at or below these paths."""
    return {prefix+f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for p in paths for f in (p,*sorted(p.rglob("*"))) if f.is_file() and f.name!="inputs.json" and f.suffix!=".png"}


def made_of(work, step):
    """What a result hangs on: the inputs, the scripts, and that nobody wrote into the result itself."""
    return {**digest([work/q for q in INPUTS[step]],work),**digest([work/step],work/step,"result/"),**digest(HERE.glob("*.py"),HERE,"script/"),**digest((HERE.parent/"assets").glob("*.json"),HERE.parent/"assets","script/")}


def run(work, step):
    dict(measured=measure.measure,placed=settle.settle)[step](work); save(work/step/"inputs.json",made_of(work,step))


def stale(work, step):
    """What changed among the inputs since a step was run. Empty when its result still fits."""
    f = work/step/"inputs.json"
    if not f.exists(): return ["no record"]
    return sorted({k for k,_ in read(f).items()^made_of(work,step).items()})


def current(work, *steps):
    """Run again every step whose inputs are no longer those it was run with."""
    a,b = (np.asarray(Image.open(p).convert("RGB")) for p in (work/"sheet.png",work/"draft/sheet.png"))
    if not np.array_equal(a,b): raise SystemExit("sheet.png is not the drawing the draft was made from. Start a new folder")
    for step in steps:
        why = stale(work,step)
        if why: print(f"{step}: run again, changed: {', '.join(why[:3])}"); run(work,step)


def attempt(work, out):
    """Which generation of this drawing it is. The count goes by the drawing, not by the folder."""
    log = work.parent/"attempts.json"; sheet = hashlib.sha256((work/"sheet.png").read_bytes()).hexdigest()
    if not log.exists(): save(log,[])
    rows = read(log); n = 1+sum(q["sheet"]==sheet for q in rows); rows.append(dict(sheet=sheet,number=n,work=work.name,out=str(out))); save(log,rows); save(out/"attempt.json",rows[-1]); print("generation",n,"of this drawing")


def lay(work, out, step): schema.surfaced(work/"surface"); print(build.build(work,out,step))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd",required=True); env = os.environ.get; folder = lambda q: Path(q).resolve()
    def command(name, do, *folders):
        p = sub.add_parser(name); p.set_defaults(do=do)
        for k in folders: p.add_argument(k,type=folder)
        return p
    def models(a):
        if not (a.comfy and a.comfy_python and a.pose): raise SystemExit("give --comfy, --comfy-python and --pose")
        return a
    for name,do in (("draft",lambda a: measure.draft(a.work,a.comfy,a.comfy_python,a.pose,a.device)),("find",lambda a: measure.find(a.work,a.comfy,a.comfy_python,a.device))):
        p = command(name,lambda a,do=do: do(models(a)),"work"); p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        p.add_argument("--comfy",type=folder,default=env("GS_COMFYUI_DIR")); p.add_argument("--comfy-python",default=env("GS_COMFYUI_PYTHON")); p.add_argument("--pose",type=folder,default=env("GS_POSE_DIR"))
    command("measure",lambda a: (current(a.work),run(a.work,"measured")),"work")
    command("place",lambda a: (current(a.work,"measured"),run(a.work,"placed")),"work")
    command("build",lambda a: (current(a.work,"measured","placed"),surface.build(a.work),lay(a.work,a.out,a.step),attempt(a.work,a.out),review.check(a.work,a.out)),"work","out").add_argument("--step",type=float,help="lay at most one splat per cell of this many pixels. Without it every settled place gets one")
    p = command("fit",lambda a: (surface.build(a.source),surface.build(a.wearer),refit.fit(a.source,a.wearer,a.out,a.units,a.keep),lay(a.out,a.out/"out",None),review.from_above(a.out/"out/full/static.ply",a.out/"out/preview.png")),"source","wearer","out") # WORK of the character whose clothes are taken, WORK of the one that puts them on.
    p.add_argument("--units",nargs="*",default=[],help="which units to take. Without it all"); p.add_argument("--keep",nargs="*",default=[],help="which units of the wearer stay on, such as the hair")
    a = cli.parse_args(); a.do(a)
