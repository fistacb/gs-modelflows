"""Bind thin facial components to a profile, or replay a reviewed per-part revision."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .geometry import Profile

KEY = np.dtype([("id","<u4"),("delta","<f4",3)])


def digest(block):
    return hashlib.sha256(block.tobytes()).hexdigest()


def span(p):
    return slice(p["start"],p["stop"])


def front(meta,xyz):
    cx,floor,unit = meta["frame"]
    profile = Profile(meta["profile"])
    return profile.front(cx+xyz[:,0]*unit,floor-xyz[:,2]*unit)


def capture(original, approved, names, output):
    """Store only the selected geometry and key offsets with local IDs."""
    import character_audit
    def load(path):
        character_audit.read(path)
        info = json.loads((path/"expressions.json").read_text(encoding="utf8"))
        cloud = np.frombuffer((path/"master.ply").read_bytes().split(b"end_header\n",1)[1],"<f4").reshape(-1,17)
        return info,cloud
    old,src = load(original)
    new,dst = load(approved)
    if old["frame"]!=new["frame"] or len(set(names))!=len(names) or not names:
        raise ValueError("Mismatched frames or duplicate face IDs")
    manifest = dict(frame=new["frame"],blocks={},keys={})
    arrays = {}
    for i,name in enumerate(names):
        a,b = old["parts"][name],new["parts"][name]
        before,after = src[span(a)],dst[span(b)]
        if before.shape!=after.shape or a["bone"]!=b["bone"]:
            raise ValueError("Face topology changed: "+name)
        token = f"part{i}"
        arrays[token] = after
        manifest["blocks"][name] = dict(token=token,original=digest(before),bone=b["bone"])
    for key,record in new["keys"].items():
        rows = np.fromfile(approved/record["file"],dtype=KEY)
        for name in names:
            p = new["parts"][name]
            mask = (rows["id"]>=p["start"])&(rows["id"]<p["stop"])
            if not mask.any():
                continue
            local = rows[mask].copy()
            local["id"] -= p["start"]
            token = f"delta{len(arrays)}"
            manifest["keys"].setdefault(key,{})[name] = token
            arrays[token] = local
    with output.open("xb") as f:
        np.savez_compressed(f,manifest=json.dumps(manifest),**arrays)


def prepare(cfg, folder, parts, cloud, host, sections):
    spec = cfg["face_fit"]
    if set(spec)-{"host","archive","lifts","limit"} or ("archive" in spec)==("lifts" in spec):
        raise ValueError("Choose face_fit.archive or face_fit.lifts")
    key = spec["host"]
    if host.get("kind","profile")!="profile" or "surface" in host and host["surface"]=="yarn":
        raise ValueError("Face needs a smooth profile")
    profile = dict(id=key,sections=sections(parts[key]["rows"]).tolist(),
                   exponent=host.get("exponent",2),relief=host.get("relief",[]))
    meta = dict(frame=cfg["frame"],profile=profile,keys={})
    unit = cfg["frame"][2]
    limit = float(spec.get("limit",.05*max(row[2]*2 for row in profile["sections"])))
    if not 0<limit<float("inf"):
        raise ValueError("Invalid face depth limit")
    meta["limit"] = limit
    report,arrays = {},{}
    def apply(name, archived=None):
        p = parts[name]
        block = cloud[span(p)]
        if p["bone"]!=parts[key]["bone"]:
            raise ValueError("Face parts need the same bone: "+name)
        if name!=key:
            def depth():
                return float(np.max(np.abs(-block[:,1]*unit-front(meta,block))))
            before = depth()
        if archived is not None:
            if block.shape!=archived.shape or not np.isfinite(archived).all():
                raise ValueError("Invalid face block: "+name)
            block[:] = archived
        else:
            if name==key:
                raise ValueError("Do not bind the face to itself")
            lift = float(spec["lifts"][name])
            if not 0<=lift<=limit:
                raise ValueError("Invalid face lift: "+name)
            block[:,1] = -(front(meta,block)+lift)/unit
        p["hash"] = digest(block)
        if name!=key:
            after = depth()
            if after>limit+1e-3:
                raise ValueError("Face layer detached: "+name)
            report[name] = dict(before=before,after=after)
    if "archive" in spec:
        with np.load(folder/spec["archive"],allow_pickle=False) as archive:
            manifest = json.loads(archive["manifest"].item())
            if manifest["frame"]!=cfg["frame"] or key not in manifest["blocks"]:
                raise ValueError("Face frame or host mismatch")
            for name,ref in manifest["blocks"].items():
                p = parts[name]
                if ref["original"]!=p["hash"] or p["bone"]!=ref["bone"]:
                    raise ValueError("Stale face correction: "+name)
                apply(name,archive[ref["token"]])
            meta["keys"] = manifest["keys"]
            for targets in meta["keys"].values():
                for token in targets.values():
                    arrays[token] = archive[token]
    else:
        for name in spec["lifts"]:
            apply(name)
    if not report:
        raise ValueError("No facial components selected")
    meta["targets"] = list(report)
    return meta,arrays,report


def adjust(meta, cache, key, name, data, delta):
    """Retain intended normal offset when the expression moves along the face."""
    token = meta["keys"].get(key,{}).get(name)
    if token:
        rows = cache[token]
        if rows.dtype!=KEY or (rows["id"]>=len(data)).any():
            raise ValueError("Invalid face key")
        delta = np.zeros_like(data)
        delta[rows["id"]] = rows["delta"]
    elif name in meta["targets"]:
        unit = meta["frame"][2]
        delta[:,1] -= (front(meta,data+delta)-front(meta,data))/unit
    if name in meta["targets"]:
        for weight in (.5,1):
            pos = data+delta*weight
            if np.max(abs(-pos[:,1]*meta["frame"][2]-front(meta,pos)))>meta["limit"]+1e-3:
                raise ValueError(f"Detached face expression {key}/{name}")
    return delta
