"""The plain ratios of a human body in assets/body.json and the names of its main joints. Every step may use this."""
from pathlib import Path
import numpy as np
import measured_design as md

ASSET = Path(__file__).resolve().parents[1]/"assets/body.json"
SIDES = dict(R="right",L="left")
MAIN = [f"{n}_{s}" for s in SIDES.values() for n in ("shoulder","elbow","wrist","hip","knee","ankle")]

def require(ok,why):
    if not ok: raise ValueError(why)

def template(build):
    data = md.read(ASSET)["builds"]
    require(build in data,"build: female, male or neutral")
    t = data[build]
    turn = lambda v:{k:turn(q) for k,q in v.items()} if isinstance(v,dict) else np.asarray(v,float) if isinstance(v,list) else v
    return turn(t)
