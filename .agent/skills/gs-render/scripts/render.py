"""Orthographic CPU stills, seamless turntables and v1 keyframe animation."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageColor

HERE = Path(__file__).resolve().parent
RIG = HERE if (HERE/"rig.py").exists() else HERE.parents[1]/"gs-character-rig/scripts"
for root in (HERE.parent, HERE.parents[2], HERE.parents[3]):
    if (root/"shared/gaussian_preview.py").is_file():
        sys.path.insert(0, str(root))
        break
from shared.gaussian_preview import _composite, slow_notice
from shared.ply_io import read_ply


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cloud(path):
    points, _ = read_ply(path)
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    return np.column_stack([points[k] if k in points.dtype.names else np.zeros(len(points))
                            if k in ("nx","ny","nz") else points[k]
                            for k in fields.split()]).astype(np.float32)


def track(keys, time):
    """Interpolate a sparse channel, holding the first and last values."""
    if time <= keys[0][0]:
        return keys[0][1]
    for (a,x),(b,y) in zip(keys,keys[1:]):
        if time <= b:
            u = (time-a)/(b-a)
            return x+(y-x)*u*u*(3-2*u)
    return keys[-1][1]


def motion_keys(spec, runtime):
    channels = {}
    prev = -1
    for key in spec["keys"]:
        time = float(key["time"])
        if not 0 <= time <= spec["duration"] or time <= prev:
            raise ValueError("Key times must increase within the clip")
        prev = time
        for group, entries in key.items():
            if group == "time":
                continue
            if group == "camera":
                allowed = {"yaw","zoom","pan"}
            elif runtime is not None and group in ("rotation","expression"):
                allowed = runtime.bones if group=="rotation" else runtime.rig["keys"]
            else:
                raise ValueError(f"Unexpected track {group}. Pose tracks need a v1 folder.")
            for name,value in entries.items():
                if name not in allowed:
                    raise ValueError(f"Unknown {group} channel: {name}")
                v = np.asarray(value,float)
                shape = (3,) if group=="rotation" else (2,) if group=="camera" and name=="pan" else ()
                if v.shape!=shape or not np.isfinite(v).all():
                    raise ValueError(f"Invalid values for {group}.{name}")
                if group=="expression" and not 0<=v<=1:
                    raise ValueError("Expression weight outside 0..1")
                if group=="camera" and name=="zoom" and v<=0:
                    raise ValueError("Zoom must be positive")
                channels.setdefault((group,name),[]).append((time,v))
    if not channels:
        raise ValueError("Empty motion")
    return channels


class Camera:
    def __init__(self, data, size, bg):
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("Empty or invalid cloud")
        if not np.allclose(data[:,10:13],data[:,10:11]):
            raise ValueError("Only isotropic Gaussians are supported")
        self.size = size
        self.bg = bg
        xyz = data[:,:3]
        self.center = (xyz.min(0)+xyz.max(0))/2
        self.radius = np.exp(data[:,10].astype(float))
        if not np.isfinite(self.radius).all() or self.radius.min()<=0:
            raise ValueError("Invalid Gaussian scale")
        rel = xyz-self.center
        half = np.max(np.hypot(rel[:,0],rel[:,1])+3.2*self.radius)
        tall = np.max(abs(rel[:,2])+3.2*self.radius)
        self.scale = .93*min(size[0]/half,size[1]/tall)
        self.color = np.clip((data[:,6:9]*.28209479+.5)*255,0,255)
        self.opacity = 1/(1+np.exp(-np.clip(data[:,9],-60,60)))

    def render(self, xyz, yaw=0, zoom=1, pan=(0,0), rotation=None):
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid pose")
        w,h = (2*i for i in self.size)
        a = math.radians(yaw)
        c,s = math.cos(a),math.sin(a)
        x,y,z = (xyz-self.center).T
        k = self.scale*zoom
        u = w/2+(x*c+y*s-pan[0])*k
        v = h/2-(z-pan[1])*k
        sigma = np.sqrt((self.radius*k)**2+.2)
        b = sigma*3.2
        visible = np.flatnonzero((u+b>=0)&(u-b<w)&(v+b>=0)&(v-b<h))
        order = visible[np.argsort((y*c-x*s)[visible],kind="stable")]
        acc = np.zeros((h,w,3),np.float32)
        t = np.ones((h,w),np.float32)
        color, opacity = self.color, self.opacity
        if self.lighting:
            color, opacity = self.lighting.shade(xyz,color,opacity,np.array([s,-c,0],"f"),self.moving,rotation)
        _composite(acc,t,order,u,v,sigma,color,opacity)
        if self.bg is None:
            alpha = (1-t).reshape(h//2,2,w//2,2).mean((1,3))
            tile = acc.reshape(h//2,2,w//2,2,3).mean((1,3))/np.maximum(alpha[:,:,None],1e-8)
            tile = np.dstack((tile,255*alpha))
        else:
            acc += t[:,:,None]*self.bg
            tile = acc.reshape(h//2,2,w//2,2,3).mean((1,3))
        return tile.clip(0,255).astype("uint8")


@contextmanager
def simulate(folder, scene_path, rig, times, tmp):
    cfg = read(folder/"physics.json")
    scene = read(scene_path or folder/"calm.json")
    weights = folder/"bindings.npz"
    for path,key in ((rig.root/"master.ply","master_sha256"),(weights,"bindings_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f"Wrong physics project: {path}")
    if cfg["version"]!=2 or list(cfg["groups"])!=cfg["order"]:
        raise ValueError("Rebuild the physics project")
    with np.load(weights,allow_pickle=False) as b:
        for key,dtype in (("owner","<i4"),("solid","u1"),("free","<f4")):
            a = b[key].astype(dtype)
            if a.shape!=(len(rig.base),) or not np.isfinite(a).all():
                raise ValueError("Invalid physics bindings")
            a.tofile(tmp/key)
    rig.base[:,:3].tofile(tmp/"rest")
    (tmp/"job.json").write_text(json.dumps(dict(cfg=cfg,scene=scene,times=times)),encoding="utf8")
    with subprocess.Popen(["node",HERE/"stream.js",RIG/"solver.js",tmp],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def advance(xyz):
            p.stdin.write(xyz.astype("<f4",copy=False).tobytes())
            p.stdin.flush()
            raw = p.stdout.read(xyz.size*4)
            if len(raw)!=xyz.size*4:
                raise ValueError("Physics solver stopped early")
            return np.frombuffer(raw,"<f4").reshape(xyz.shape)
        yield advance
        p.stdin.close()
        if p.wait():
            raise ValueError("Physics simulation failed")


@contextmanager
def encoder(path, size, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg,"-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
           "-s",f"{size[0]}x{size[1]}","-r",str(fps),"-i","-","-an","-c:v","libx264",
           "-crf","16","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",path]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        yield p.stdin
        p.stdin.close()
        if p.wait():
            raise ValueError("FFmpeg failed")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["still","turntable","motion"])
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path)
    parser.add_argument("--motion",type=Path)
    parser.add_argument("--physics",type=Path)
    parser.add_argument("--scene",type=Path)
    parser.add_argument("--size",type=int,nargs=2,default=[864,1080])
    parser.add_argument("--fps",type=int,default=24)
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--yaw",type=float,default=0)
    parser.add_argument("--zoom",type=float,default=1)
    parser.add_argument("--pan",type=float,nargs=2,default=[0,0])
    parser.add_argument("--background",default="#1f2332")
    parser.add_argument("--reflect",action="store_true")
    parser.add_argument("--materials",type=Path)
    parser.add_argument("--environment",type=Path)
    args = parser.parse_args()
    still = args.mode=="still"
    ext = ".png" if still else ".mp4"
    if args.output.exists() or args.output.suffix.lower()!=ext:
        parser.error(f"Use a fresh {ext} output")
    if (args.mode=="motion") != bool(args.motion):
        parser.error("Supply --motion only for motion mode")
    if args.seconds is not None and args.mode!="turntable":
        parser.error("--seconds is for turntable mode")
    if args.scene and not args.physics:
        parser.error("--scene requires --physics")
    if args.physics and args.mode!="motion":
        parser.error("Use motion for secondary movement")
    if not 1<=args.fps<=120 or min(args.size)<2 or (not still and any(s%2 for s in args.size)):
        parser.error("Use positive dimensions (even for MP4) and fps 1..120")
    if args.zoom<=0 or not np.isfinite([*args.pan,args.zoom,args.yaw]).all():
        parser.error("Invalid camera")
    transparent = args.background=="transparent"
    if transparent and not still:
        parser.error("Transparency is only available for PNG")
    bg = None if transparent else np.asarray(ImageColor.getrgb(args.background),np.float32)
    if bg is not None and bg.shape!=(3,):
        parser.error("Specify an RGB background")
    runtime = None
    if args.source.is_dir():
        sys.path.insert(0,str(RIG))
        from rig import Runtime
        runtime = Runtime(args.source)
        base = runtime.base
    else:
        base = cloud(args.source)
    if (args.physics or args.pose) and runtime is None:
        parser.error("Pose and physics require a v1 folder")
    pose = read(args.pose) if args.pose else {}
    if set(pose)-{"rotation","expression"}:
        parser.error("Unknown pose track")
    still_data = runtime.pose(**pose) if pose else base
    spec = read(args.motion) if args.motion else {}
    seconds = spec["duration"] if args.motion else (8 if args.seconds is None else args.seconds)
    if not 0<seconds<=3600:
        parser.error("Invalid duration")
    count = 1 if still else round(seconds*args.fps)
    if not still and count<2:
        parser.error("Need at least two video frames")
    times = [i/args.fps for i in range(count)]
    channels = motion_keys(spec,runtime) if args.motion else {}
    moving = any(group!="camera" for group,_ in channels)
    slow_notice(len(still_data))
    camera = Camera(still_data,args.size,bg)
    camera.lighting = None
    camera.moving = moving or bool(args.physics)
    if args.reflect or args.materials or args.environment:
        from lighting import Lighting
        parts = runtime.rig["parts"] if runtime else {}
        if not runtime and args.source.name=="static.ply":
            table = args.source.with_name("parts.json")
            if table.exists():
                parts = read(table)["parts"]
        camera.lighting = Lighting(base,parts,
                                   read(args.materials) if args.materials else {},args.environment)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder)
        output = tmp/("render"+ext)
        with ExitStack() as stack:
            advance = stack.enter_context(simulate(args.physics,args.scene,runtime,times,tmp)) if args.physics else None
            if not still:
                stream = stack.enter_context(encoder(output,args.size,args.fps))
            for i,t in enumerate(times):
                yaw = args.yaw + (360*i/count if args.mode=="turntable" else 0)
                values = {k:dict(pose.get(k,{})) for k in ("rotation","expression")}
                values["camera"] = dict(yaw=yaw,zoom=args.zoom,pan=args.pan)
                for (group,key),keys in channels.items():
                    values[group][key] = track(keys,t)
                view = values.pop("camera")
                posed = runtime.pose(**values) if moving else still_data
                xyz = posed[:,:3]
                frame = camera.render(advance(xyz) if advance else xyz,rotation=posed[:,13:17],**view)
                if still:
                    Image.fromarray(frame).save(output)
                else:
                    stream.write(frame.tobytes())
                if (i+1)%args.fps==0 or i+1==count:
                    print(f"{i+1}/{count}",flush=True)
        with output.open("rb") as src, args.output.open("xb") as dst:
            shutil.copyfileobj(src,dst)


if __name__=="__main__":
    main()
