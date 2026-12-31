"""From one design drawing to a character whose clothes come off: measure, infer, place, build, check.

python make.py measure WORK      Reads WORK/sheet.png, writes WORK/measured: the numbered regions and pieces for the agent, who then writes WORK/parts.json and WORK/relations.json.
python make.py infer WORK        Reads WORK/measured, WORK/parts.json and WORK/relations.json, writes WORK/inferred.
python make.py place WORK        Reads WORK/inferred, writes WORK/placed.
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
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]),str(HERE),str(HERE.parents[1]/"gs-character-modeling/scripts"),str(HERE.parents[1]/"gs-character-rig/scripts")]
import build
import infer
import measure
import refit
import review
import schema
import settle
import surface
from schema import read,save

def result(folder):
    """Fingerprint the stage output, excluding its record and preview images."""
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name!="inputs.json"
            and p.suffix!=".png"}


def current(work, step):
    """Check only the preceding stage. Never run it on the caller's behalf."""
    folder = work/step
    data = read(folder/"inputs.json")
    changed = sorted({k for k,_ in data["result"].items() ^ result(folder).items()})
    if changed: raise SystemExit(f"{step} changed: {', '.join(changed[:3])}")
    return data["sheet"]


def run(work, step, sheet, action):
    folder = work/step
    record = folder/"inputs.json"
    record.unlink(missing_ok=True)
    action(work)
    save(record,dict(sheet=sheet,result=result(folder)))

def attempt(work, out, sheet):
    """Which generation of this drawing it is. The count goes by the drawing, not by the folder."""
    log = work.parent/"attempts.json"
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
    p = command("measure",lambda a: measure.measure(a.work,a.comfy,a.comfy_python,a.pose,a.device) if a.comfy and a.comfy_python and a.pose else sys.exit("give --comfy, --comfy-python and --pose"),"work"); p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--comfy",type=folder,default=env("GS_COMFYUI_DIR")); p.add_argument("--comfy-python",default=env("GS_COMFYUI_PYTHON")); p.add_argument("--pose",type=folder,default=env("GS_POSE_DIR"))
    command("infer",lambda a: run(a.work,"inferred",hashlib.sha256((a.work/"measured/sheet.png").read_bytes()).hexdigest(),infer.infer),"work")
    command("place",lambda a: run(a.work,"placed",current(a.work,"inferred"),settle.settle),"work")
    command("build",lambda a: ((sheet := current(a.work,"placed")),surface.build(a.work),lay(a.work,a.out,a.step),attempt(a.work,a.out,sheet),review.check(a.work,a.out)),"work","out").add_argument("--step",type=float,help="lay at most one splat per cell of this many pixels. Without it every settled place gets one")
    p = command("fit",lambda a: (current(a.source,"placed"),current(a.wearer,"placed"),surface.build(a.source),surface.build(a.wearer),refit.fit(a.source,a.wearer,a.out,a.units,a.keep),lay(a.out,a.out/"out",None),review.from_above(a.out/"out/full/static.ply",a.out/"out/preview.png")),"source","wearer","out") # WORK of the character whose clothes are taken, WORK of the one that puts them on.
    p.add_argument("--units",nargs="*",default=[],help="which units to take. Without it all"); p.add_argument("--keep",nargs="*",default=[],help="which units of the wearer stay on, such as the hair")
    a = cli.parse_args(); a.do(a)
