"""Build measured human layers using the shared geometry and PLY helpers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Locate the bundled package, canonical checkout, or repository agent mirror.
_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared geometry. Install this skill with install_skills.py --target codex --only gs-character-modeling.")

from shared.geometry import Profile
from shared.surfaces import finish
from shared.character_shapes import generate
from shared.character_projection import project
from shared.texture_sampling import rgb, sample, prepare_texture
from shared.ply_io import splat_ply_bytes
from shared.gaussian_preview import preview


def sections(rows):
    """Convert aligned y, left, right, rear, front limits to Profile sections."""
    r = np.asarray(rows, float)
    if r.ndim != 2 or r.shape[1] != 5 or len(r) < 3 or not np.isfinite(r).all():
        raise ValueError("expected at least three finite five-column sections")
    y, left, right, rear, front = r.T
    if (np.diff(y) <= 0).any() or (right < left).any() or (front < rear).any():
        raise ValueError("check row order and silhouette limits")
    return np.column_stack([y, (left + right)/2, (right - left)/2, front, rear])


def measure(front, side, heights, origin, facing=-1):
    """L masks on aligned grids. Do not join separate silhouettes."""
    if facing not in (-1, 1):
        raise ValueError("facing must be -1 or 1")
    rows = []
    for y in heights:
        spans = []
        for mask in (front, side):
            if mask.ndim != 2 or not 0 <= y < len(mask):
                raise ValueError(f"bad mask or height {y}")
            xs = np.flatnonzero(mask[y])
            if not len(xs) or np.any(np.diff(xs) > 1):
                raise ValueError(f"empty or disconnected row {y}, split or repair mask")
            spans.append(xs[[0, -1]])
        depth = sorted(facing * (spans[1] - origin))
        rows.append([y, *spans[0], *depth])
    return np.asarray(rows, float).tolist()


def part_rows(item, load):
    if "masks" not in item:
        return item["rows"], "provided"
    if "rows" in item or len(item["masks"]) not in (1, 2):
        raise ValueError("Choose rows or one/two part masks")
    masks = [load(f, "L") > 127 for f in item["masks"]]
    front = masks[0]
    heights = item.get("heights", np.flatnonzero(front.any(1)).tolist())
    if len(masks) == 1:
        ratio = item.get("depth_ratio")
        if ratio is None or not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"{item['id']}: add side mask or explicit positive depth_ratio")
        rows = measure(front, front, heights, 0)
        for row in rows:
            half = (row[2]-row[1])*ratio/2
            row[3:] = [-half, half]
        return rows, "estimated"
    side = masks[1]
    if "anchors" in item:
        pairs = np.asarray(item["anchors"], float)
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs)<2
                or not np.isfinite(pairs).all() or (np.diff(pairs,axis=0)<=0).any()
                or pairs.min()<0 or pairs[-1,0]>=len(front) or pairs[-1,1]>=len(side)
                or min(heights)<pairs[0,0] or max(heights)>pairs[-1,0]):
            raise ValueError("Use increasing [front_y, side_y] anchors covering all heights")
        sy = np.rint(np.interp(heights, *pairs.T)).astype(int)
        scale = np.ptp(pairs[:,0])/np.ptp(pairs[:,1])
        rows = measure(front[heights], side[sy], range(len(sy)), item["origin"], item["facing"])
        return [[y,l,r,a*scale,b*scale] for y,(_,l,r,a,b) in zip(heights,rows)], "aligned"
    return measure(front, side, heights, item["origin"], item["facing"]), "measured"


def build(config, output, before=None, allow=(), theme=None, outfit=None, base_only=False):
    import character_audit as audit
    if allow and not before:
        raise ValueError("--allow requires --before")
    baseline = audit.read(before) if before else None
    review = {"depth": {}, "front_without_back": [], "textures": {}, "deviations": []}
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    cx, floor, unit = cfg["frame"]
    if not np.isfinite(cfg["frame"]).all() or unit <= 0:
        raise ValueError("invalid frame")
    parts, layers, blocks, start = {}, {}, [], 0

    def load(name, mode):
        with Image.open(config.parent / name) as im:
            return np.array(im.convert(mode))

    from shared.wardrobe import select, check_rig
    outfit, wardrobe = select(cfg,config,outfit,base_only)
    cover, profiles = {}, {}
    if outfit:
        from shared.outfits import dress, covered
        cover, profiles = dress(cfg,outfit,lambda item: part_rows(item,load)[0],wardrobe)
        review["outfit"] = {"hidden":{}, "profiles":profiles}
    if wardrobe:
        check_rig(cfg,wardrobe)
        review["wardrobe"] = wardrobe
    if theme:
        from shared.themes import apply_theme
        cfg = apply_theme(cfg,theme)
    hosts, measured, masks, finishes = {}, {}, [], {}
    for item in cfg["parts"]:
        if item.get("kind","profile") in ("shell","profile"):
            rows, source = part_rows(item,load)
            measured[item["id"]] = rows,source
            hosts[item["id"]] = Profile(dict(item,sections=sections(rows)))
    for item in cfg["parts"]:
        name = item["id"]
        if not name or name in parts:
            raise ValueError(f"empty or duplicate part {name}")
        rows, source = measured.get(name, ([],item.get("kind")))
        review["depth"][name] = source
        if source == "estimated":
            review["deviations"].append(f"{name}: estimated depth_ratio={item['depth_ratio']}")
        if "front" in item and "back" not in item:
            review["front_without_back"].append(name)
        step = item.get("step", cfg["step"])
        if not np.isfinite(step) or step <= 0:
            raise ValueError("invalid sampling step")
        seed = hashlib.sha256(json.dumps([cfg.get("seed", 0), name]).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
        q, colors, front, writable = generate(item,rows,step,rng,hosts,sections)
        masks.append(writable)
        if not len(rows):
            # Joint fitting needs three rows even for non-profile surfaces.
            bands = np.array_split(q[np.argsort(q[:,1])],3)
            if len(q)<3: raise ValueError("Decrease step: "+name)
            rows = [[float(g[:,1].mean()),float(g[:,0].min()),float(g[:,0].max()),
                     float(g[:,2].min()),float(g[:,2].max())] for g in bands]
        x, y, z = q.T
        for key, mask, u in (("front", front, x), ("back", ~front, 2*cx-x)):
            if key in item:
                threshold = item.get("white_threshold", cfg.get("white_threshold"))
                img = prepare_texture(load(item[key], "RGBA"), threshold)
                review["textures"][name + "." + key] = dict(white_threshold=threshold,
                    transparent_pixels=int((img[:,:,3]==0).sum()))
                tex = sample(img, u, y)
                valid = writable & mask & (u >= 0) & (u < img.shape[1]) & (y >= 0) & (y < len(img))
                alpha = (tex[:, 3] / 255 * valid)[:, None]
                colors += (tex[:, :3] - colors) * alpha
        if item.get("kind","profile")=="profile":
            gain = finish(cfg,item,q,step,hosts[name])
            if "pleats" in item:
                from shared.surfaces import pleat
                folds = pleat(q,hosts[name],item["pleats"])
                gain = folds if gain is None else gain*folds.reshape((len(q),)+(1,)*(gain.ndim-1))
            if gain is not None:
                finishes[name] = gain
        elif item.get("kind")=="shell" and "surface" in item:
            # Keep lining and cut edges intact; displace only the exterior.
            outer = q[writable]
            gain = finish(cfg,item,outer,step,hosts[name])
            if gain is not None:
                q[writable] = outer
                full = np.ones((len(q),)+gain.shape[1:])
                full[writable] = gain
                finishes[name] = full
        elif "surface" in item and item["surface"]!="plain":
            raise ValueError("Explicit surface requires profile: "+name)
        data = np.zeros((len(q), 17), "<f4")
        data[:, :3] = np.column_stack([x-cx, -z, floor-y]) / unit
        data[:, 6:9] = (colors/255 - .5) / .28209479
        data[:, 9] = np.log(49)
        if name in cover:
            hidden = covered(q,cover[name],hosts,step)
            data[hidden,9] = -20
            review["outfit"]["hidden"][name] = int(hidden.sum())
        data[:, 10:13] = np.log(.77 * step / unit)
        data[:, 13] = 1
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(name)
        index = len(parts)
        layers.setdefault(item["layer"], []).append(index)
        parts[name] = dict(index=index, start=start, stop=start+len(data), bone=item["bone"],
                           hash=hashlib.sha256(data.tobytes()).hexdigest(), rows=rows)
        if "kind" in item:
            parts[name]["kind"] = item["kind"]
        if name in profiles:
            parts[name]["outfit_physics"] = profiles[name]
        if "material" in item:
            parts[name]["material"] = item["material"]
        blocks.append(data)
        start += len(data)
    cloud = np.vstack(blocks)
    if "projection" in cfg:
        # Outfit silhouettes must not alter base texture ownership.
        nbase = len(wardrobe["base"]) if wardrobe else len(parts)
        stop = sum(map(len,blocks[:nbase]))
        source = dict(cfg,parts=cfg["parts"][:nbase])
        body = {item["id"]:parts[item["id"]] for item in source["parts"]}
        review["projection"] = project(cloud[:stop],source,body,np.concatenate(masks[:nbase]),load)
        for part in parts.values():
            part["hash"] = hashlib.sha256(cloud[part["start"]:part["stop"]].tobytes()).hexdigest()
    for item,mask in zip(cfg["parts"],masks):
        if "tint_from" not in item:
            continue
        part = parts[item["id"]]
        block = cloud[part["start"]:part["stop"]]
        ref = rgb(item["tint_from"])
        target = rgb(item["color"])
        luma = np.array([.2126,.7152,.0722])
        if ref.shape!=(3,) or ref@luma<1:
            raise ValueError("tint_from requires a nonblack reference color")
        old = (block[mask,6:9]*.28209479+.5)*255
        ratio = np.clip((old@luma)/(ref@luma),.24,1.65)
        ratio[np.max(abs(old-target),axis=1)<.01] = 1
        block[mask,6:9] = (np.clip(ratio[:,None]*target/255,0,1)-.5)/.28209479
        part["hash"] = hashlib.sha256(block.tobytes()).hexdigest()
    for name,gain in finishes.items():
        part = parts[name]
        block = cloud[part["start"]:part["stop"]]
        rgb01 = block[:,6:9]*.28209479+.5
        block[:,6:9] = ((rgb01*gain.reshape(len(block),-1)).clip(0,1)-.5)/.28209479
        part["hash"] = hashlib.sha256(block.tobytes()).hexdigest()
    if "face_contour" in cfg:
        from shared.face_contour import apply
        spec = cfg["face_contour"]
        if cfg.get("face_fit", {}).get("host") == spec["host"]:
            raise ValueError("face_fit needs an updated profile, use a painted face for face_contour")
        review["face_contour"] = apply(cloud, parts, cfg["frame"], spec)
    face_meta,face_keys = {},{}
    if "face_fit" in cfg:
        from shared.face_fit import prepare
        host = next((p for p in cfg["parts"] if p["id"]==cfg["face_fit"]["host"]),None)
        if host is None:
            raise ValueError("Unknown face host")
        face_meta,face_keys,review["face_fit"] = prepare(cfg,config.parent,parts,cloud,host,sections)
    elif wardrobe:
        # Warn only. A protruding part may be intentional.
        head = wardrobe["anchors"]["head"]
        if head in hosts:
            checks = {}
            for targets in cfg.get("rig",{}).get("expressions",{}).values():
                for name in targets:
                    if name==head or parts[name]["bone"]!=parts[head]["bone"]:
                        continue
                    a = cloud[parts[name]["start"]:parts[name]["stop"]]
                    gap = -unit*a[:,1]-hosts[head].front(cx+unit*a[:,0],floor-unit*a[:,2],False)
                    if gap.max()>.05*max(r[2]-r[1] for r in parts[head]["rows"]):
                        checks[name] = float(gap.max())
            if checks:
                review["face_review"] = checks
    if wardrobe:
        n = parts[wardrobe["base"][-1]]["stop"]
        neutral = cloud[:n].copy()
        neutral[:,9] = np.log(49)
        wardrobe["base_points"] = n
        wardrobe["base_sha256"] = hashlib.sha256(neutral.tobytes()).hexdigest()
        wardrobe["garments"] = list(parts)[len(wardrobe["base"]):]
        from shared.proportions import measure as body_measure
        if "proportions" in cfg:
            wardrobe["proportions"] = cfg["proportions"]
        review["proportions"] = body_measure(dict(parts=parts,frame=cfg["frame"],
            wardrobe=wardrobe,rig=cfg.get("rig",{})),spec=cfg.get("proportions"))
    payload = splat_ply_bytes(cloud)
    output.mkdir(parents=True, exist_ok=False)
    (output / "static.ply").write_bytes(payload)
    if face_keys:
        path = output/"face_keys.npz"
        np.savez_compressed(path,**face_keys)
        face_meta["keys_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "parts.json").write_text(json.dumps(dict(frame=cfg["frame"], parts=parts,
        layers=layers, rig=cfg.get("rig", {}), **({"face_fit":face_meta} if face_meta else {}), **({"wardrobe":wardrobe} if wardrobe else {})), ensure_ascii=False, indent=2), encoding="utf8")


    report = output / "audit.json"
    review["before"] = str(before) if before else None
    review["allow"] = list(allow)
    try:
        state = audit.read(output)
        review["changed"] = audit.compare(baseline, state, allow) if before else None
        review["status"] = "passed"
    except ValueError as exc:
        review.update(status="failed", error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf8")

    preview(cloud,output/"preview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--allow", nargs="+", default=[])
    parser.add_argument("--theme", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--outfit", type=Path)
    mode.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    build(args.config, args.output, args.before, args.allow, args.theme, args.outfit, args.base_only)
