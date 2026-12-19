"""Execution, provenance and CPU orthographic Gaussian QA."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation
from geometry import check, indices, unpack, align, prune, attach, deform, face, join
from scipy.special import expit


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), float)/255


def upright(v, guess):
    """Measure the body's long axis in the generated cloud. The head band is left out so
    loose hair cannot tilt it; the camera pitch IDOL predicted says how the drawing was seen,
    not how the model stands."""
    xyz = np.column_stack([v[key] for key in "xyz"]).astype(float)
    xyz = xyz[expit(v["opacity"]) > .1]
    h = xyz @ -guess[1]
    lo, hi = np.percentile(h, [.1, 99.9])
    t = (h-lo)/max(hi-lo, 1e-9)
    bands = np.linspace(.05, .75, 15)
    rows = [xyz[(t >= a) & (t < b)] for a, b in zip(bands[:-1], bands[1:])]
    rows = [r for r in rows if len(r) >= 3]
    if len(rows) < 3:
        return None
    c = np.array([np.median(r, axis=0) for r in rows])
    up = np.linalg.svd(c-c.mean(0))[2][0]
    return up if up @ -guess[1] > 0 else -up


def register(v, front, camera, override):
    """camera is IDOL's predicted camera (yaw used, pitch ignored) or, for engines with a fixed
    output frame, {"guess": [side, down, toward]} in the engine's own axes."""
    if "guess" in camera:
        guess = np.asarray(camera["guess"], float)
        check(guess.shape == (3,3), "invalid camera guess")
    else:
        r = Rotation.from_euler("z", camera["yaw"]-np.pi).as_matrix()
        r = r @ np.array([[1,0,0],[0,0,1],[0,-1,0]])
        guess = r[[0,2,1]] * np.array([[1],[-1],[-1]])
    up, source = upright(v, guess), "measured body axis"
    if up is None:
        up, source = -guess[1], "IDOL world up (cloud too small to measure)"
    if override and "up" in override:
        up = np.asarray(override["up"], float)
        check(up.shape == (3,) and np.linalg.norm(up) > 0, "invalid registration up")
        up, source = up/np.linalg.norm(up), "registration.up"
    toward = guess[2]-(guess[2] @ up)*up
    check(np.linalg.norm(toward) > .1, "body axis is parallel to the view")
    toward /= np.linalg.norm(toward)
    side = np.cross(-up, toward)
    basis = np.stack([side if side @ guess[0] > 0 else -side, -up, toward])
    if override and "pixels_per_unit" in override:
        scale, origin = float(override["pixels_per_unit"]), np.array(override["origin"], float)
    else:
        p, _, _, alpha = unpack(v, basis, 1, np.zeros(3))
        y,x = np.where(front[:,:,3] >= .5)
        check(y.size > 0 and np.any(alpha > .1), "empty input or cloud")
        lo,hi = np.percentile(p[alpha > .1], [.1,99.9], axis=0)
        scale = float((np.ptp(y)+1)/max(hi[1]-lo[1], 1e-9))
        origin = np.array([(x.max()+x.min())/2, (y.max()+y.min())/2, 0.])
        origin[:2] -= scale*(lo+hi)[:2]/2
    check(scale > 0 and origin.shape == (3,) and np.isfinite(origin).all(), "invalid registration")
    return basis, scale, origin, source


def render(cloud, view, angle):
    p,cov,rgb,alpha = cloud
    size, focus, zoom = view
    r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    xyz = (p-focus) @ r.T * zoom + (size-1)/2
    proj = zoom*r[:2]
    s = proj @ cov @ proj.T + .3*np.eye(2)
    inv = np.linalg.inv(s)
    span = np.ceil(3.5*np.sqrt(s.diagonal(axis1=1, axis2=2))).astype(int)
    pic = np.full((size,size,3), .93, np.float32)
    axis = np.arange(size)
    for i in xyz[:,2].argsort():
        if alpha[i] < 1/255:
            continue
        x,y,_ = xyz[i]
        w,h = span[i]
        u,t = round(x),round(y)
        a,b = max(0,u-w), min(size,u+w+1)
        c,d = max(0,t-h), min(size,t+h+1)
        if b <= a or d <= c:
            continue
        X,Y = axis[a:b]-x, axis[c:d,None]-y
        f,g,j = inv[i].ravel()[[0,1,3]]
        weight = alpha[i]*np.exp(-.5*(f*X*X+Y*(2*g*X+j*Y)))
        patch = pic[c:d,a:b]
        patch += (rgb[i]-patch)*weight[:,:,None]
    return Image.fromarray(np.uint8(np.clip(pic,0,1)*255))


def compare(clouds, view, out, angles, turn):
    size = view[0]
    def row(angle_list):
        canvas = Image.new("RGB", (len(angle_list)*size, len(clouds)*(size+24)), "#203342")
        pen = ImageDraw.Draw(canvas)
        for j,(name,cloud) in enumerate(clouds):
            for i,a in enumerate(angle_list):
                left, top = i*size, j*(size+24)
                pen.text((left+8,top+5), f"{name}   /   {a:g} deg", fill="white")
                canvas.paste(render(cloud,view,a),(left,top+24))
        return canvas
    row(angles).save(out/"qa.png")
    if turn:
        import imageio_ffmpeg
        encoder = imageio_ffmpeg.write_frames(str(out/"turn.mp4"), (size,len(clouds)*(size+24)),
                    fps=16, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=2,
                    output_params=["-movflags","+faststart"])
        encoder.send(None)
        try:
            for a in np.linspace(0,360,turn,endpoint=False):
                encoder.send(row([a]).tobytes())
        finally:
            encoder.close()
        with (out/"turn.mp4").open("rb") as f:
            check(f.read(8)[4:] == b"ftyp", "MP4 encoding failed")


def face_review(out, cloud, size):
    """Compare the isolated surface with its projected pigment before compositing hair."""
    with np.load(out/"surface.npz") as patch:
        normals = patch["normals"].reshape(-1, 3)
    points, cov, rgb, alpha = [a[-len(normals):] for a in cloud]
    focus = (points.min(0)+points.max(0))/2
    radius = np.linalg.norm(points-focus,axis=1).max()
    view = size, focus, size/(2.3*radius)
    canvas = Image.new("RGB",(4*size,2*(size+24)),"#203342")
    pen = ImageDraw.Draw(canvas)
    for i,angle in enumerate([0,45,90,-45]):
        rot = Rotation.from_euler("y",angle,degrees=True).as_matrix()
        light = np.array([-.4,-.5,.76])
        gray = np.clip(.33+.61*(normals @ rot.T @ light),.12,.95)
        for j,(name,colors) in enumerate([("neutral",np.repeat(gray[:,None],3,axis=1)),("pigment",rgb)]):
            x,y = i*size,j*(size+24)
            pen.text((x+8,y+5),f"{name}   /   {angle} deg",fill="white")
            canvas.paste(render((points,cov,colors,alpha),view,angle),(x,y+24))
    canvas.save(out/"face-check.png")


def process(run, out, config):
    meta = read(run/"run.json")
    check(meta["engine"] in ("speridlabs/idol", "triposplat"), "not a current v3 run")
    check(Path(meta["front"]).name == meta["front"] and meta["front"].startswith("front."), "bad front path")
    src = run/meta["front"]
    for path,key in [(src,"source_hash"), (run/"raw.ply","raw_hash"), (run/"camera.json","camera_hash")]:
        check(sha(path) == meta[key], f"input changed: {path}")
    cfg = read(config) if config else {}
    order = ["align","prune","attach","contour","face","hair","fringe"]
    check(not set(cfg)-set(order+["registration","qa","raw_hash","front_hash","freeze"]),
          "unknown config key")
    if config:
        shutil.copyfile(config, out/"measurements.json")
    if any(key in cfg for key in order):
        check(cfg.get("raw_hash") == meta["raw_hash"] and cfg.get("front_hash") == meta["source_hash"],
              "measure this run first and bind both hashes")
    front = image(src)
    mesh = PlyData.read(run/"raw.ply")
    check(len(mesh.elements)==1, "only static vertex PLY supported")
    v = mesh["vertex"].data.copy()
    camera = read(run/"camera.json")
    *frame, source = register(v,front,camera,cfg.get("registration"))
    frame = tuple(frame)
    basis,scale,origin = frame
    tilt = np.degrees(np.arccos(np.clip(abs(basis[1][1]), 0, 1)))
    report = dict(run=meta, orthographic=True, basis=basis.tolist(),
                  up=dict(source=source,
                          tilt_from_engine_world_deg=round(float(tilt),2),
                          idol_camera_pitch_deg_unused=(round(float(np.degrees(camera["pitch"])),2)
                                                        if "pitch" in camera else None)),
                  pixels_per_unit=scale, origin=origin.tolist(), stages=[],
                  review="pending visual review, especially held-out 45 degrees")
    if run != out:
        for name in ["raw.ply","camera.json","run.json",src.name]:
            shutil.copyfile(run/name,out/name)
    clouds = []
    qa = cfg.get("qa", {})
    size = int(qa.get("size",512))
    turn = int(qa.get("frames",0))
    qa_stages = qa.get("stages")
    check(64 <= size <= 2048 and size%2==0 and (turn==0 or 4<=turn<=720), "invalid QA size or frames")
    if qa_stages is not None:
        check(isinstance(qa_stages, list) and len(qa_stages) > 0 and all(isinstance(s, str) for s in qa_stages),
              "qa.stages must be a non-empty list of stage names")

    def capture(name, v):
        cloud = unpack(v,*frame)
        check(len(v)>0 and all(np.isfinite(a).all() for a in cloud), "empty or nonfinite cloud")
        p,cov,rgb,opacity = cloud
        np.savez_compressed(out/(name+".npz"), xyz=p,rgb=rgb,opacity=opacity)
        clouds.append((name,cloud))
        return cloud

    p,cov,_,_ = capture("raw",v)
    focus = np.asarray(qa.get("focus",(p.min(0)+p.max(0))/2),float)
    radius = np.max(np.linalg.norm(p-focus,axis=1)+3*np.sqrt(np.linalg.eigvalsh(cov)[:,-1]))
    extent = float(qa.get("span",2.1*radius))
    check(extent>0 and focus.shape==(3,), "invalid view")
    view = (size, focus, size/extent)
    report["qa"] = dict(size=size,focus=focus.tolist(),span=extent,frames=turn)
    write(out/"qa.json",report)
    base = config.parent if config else None
    id_files = {}
    frozen = indices(cfg.get("freeze", []), len(v), empty=True, base=base, record=id_files)
    fixed = v[frozen].copy()
    last = out/"raw.ply"
    for name in order:
        if name not in cfg:
            continue
        spec = cfg[name]
        info = dict(stage=name, before=len(v))
        if name == "face" and (not spec.get("profile") or spec.get("approved") is not True):
            report["stages"].append(dict(stage=name,skipped="missing approved profile"))
            check(not any(k in cfg for k in ("hair","fringe")) or "replace" not in spec.get("observed",{}) or not spec["observed"]["replace"],
                  "remove skipped face and reselect downstream point IDs before continuing")
            continue
        for item in (spec if name in ("hair", "attach") else [spec]):
            check(item["observed"].get("source") and item["assumed"].get("reason"),
                  "document observation source and assumptions")
        if name == "align":
            v, a_info = align(v,frame,spec,frozen=frozen,base=base)
            info.update(a_info)
        elif name == "prune":
            v, drop = prune(v,spec,frozen=frozen,base=base,record=id_files)
            frozen -= np.searchsorted(np.sort(drop),frozen)
            info.update(removed=int(len(drop)))
        elif name == "attach":
            check(len(spec)>0,"empty attach list")
            parts = []
            for part in spec:
                parts.append(attach(v,frame,part,frozen=frozen,base=base,record=id_files))
            info.update(parts=parts)
        elif name in ("contour","fringe"):
            info.update(deform(v,frame,spec,fringe=name=="fringe",frozen=frozen,base=base,record=id_files))
        elif name=="face":
            profile = config.parent/spec["profile"]
            check(sha(profile)==spec["profile_hash"], "profile hash mismatch")
            shutil.copyfile(profile, out/("profile"+profile.suffix.lower()))
            drop = indices(spec["observed"]["replace"], len(v), empty=True, base=base, record=id_files)
            check(not np.intersect1d(drop,frozen).size,"cannot replace protected points")
            v = face(v,frame,spec,front,image(profile),out,base=base,record=id_files)
            frozen -= np.searchsorted(np.sort(drop),frozen)
        else:
            check(len(spec)>0,"empty hair list")
            for strand in spec:
                v = join(v,frame,strand,base=base,record=id_files)
        check(v[frozen].tobytes()==fixed.tobytes(), "protected points changed")
        cloud = capture(name,v)
        if name == "face":
            face_review(out, cloud, size)
        last = out/(name+".ply")
        PlyData([PlyElement.describe(v,"vertex")],text=False).write(last)
        check(np.array_equal(PlyData.read(last)["vertex"].data,v), "PLY round trip failed")
        info.update(after=len(v),sha256=sha(last))
        report["stages"].append(info)
        if id_files:
            report["id_files"] = id_files
        write(out/"qa.json",report)
    shutil.copyfile(last,out/"final.ply")
    if qa_stages is not None:
        final_name = clouds[-1][0]
        available = {name for name, _ in clouds}
        resolved = []
        for s in qa_stages:
            target = final_name if s == "final" else s
            check(target in available, f"unknown qa.stages entry: {s}")
            if target not in resolved:
                resolved.append(target)
        cloud_map = dict(clouds)
        render_clouds = [(name, cloud_map[name]) for name in resolved]
        report["qa"]["stages"] = resolved
    else:
        render_clouds = clouds
    compare(render_clouds,view,out,[0,45,90,-45],turn)
    if id_files:
        report["id_files"] = id_files
    report["final_hash"] = sha(out/"final.ply")
    write(out/"qa.json",report)
    print("Saved",out,"- inspect qa.png before accepting")
