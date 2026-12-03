"""Composite view-dependent scene reflections into a moving visor in Spark footage."""
import argparse
from fractions import Fraction
import json
import math
import sys
import tempfile
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent.parent / "gs-modeling" / "scripts", HERE.parents[2] / "shared"):
    if (candidate / "ply_io.py").is_file():
        sys.path.insert(0, str(candidate))
        break
from ply_io import read_ply

# Column vectors, canonical Z-up/-Y forward -> Spark model coordinates.
BASIS = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
MAX_GRID_CELLS = 6_000_000
SH_C0 = .28209479177387814


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)

def scene_grid(path, voxel_size):
    data, _ = read_ply(path)
    valid = data["opacity"] > -2.8
    world = np.column_stack([data[key][valid] for key in "xyz"]) @ BASIS
    rgb = np.column_stack([data[f"f_dc_{i}"][valid] for i in range(3)]) * SH_C0 + .5
    if not len(world) or not np.isfinite(world).all():
        raise ValueError("The scene PLY has no usable opaque geometry")
    low = world.min(axis=0) - 2 * voxel_size
    extent = world.max(axis=0) - low + 2 * voxel_size
    dims = tuple(np.ceil(extent / voxel_size).astype(int))
    if math.prod(dims) > MAX_GRID_CELLS:
        raise ValueError("Scene voxel grid is too large. Increase --voxel-size.")
    indices = np.floor((world - low) / voxel_size).astype(int)
    ids = np.ravel_multi_index(indices.T, dims)
    density = np.bincount(ids, minlength=math.prod(dims)).astype(np.float32).reshape(dims)
    spread = gaussian_filter((density > 0).astype(np.float32), .74)
    norm = gaussian_filter(density, .74)
    colors = []
    for channel in range(3):
        summed = np.bincount(ids, weights=rgb[:, channel], minlength=math.prod(dims))
        colors.append(gaussian_filter(summed.astype(np.float32).reshape(dims), .74)
                      / np.maximum(norm, 1e-5))
    return low, voxel_size, spread, colors


def camera(frame):
    settings=frame["camera"]
    yaw,pitch=np.radians([frame["yaw"],settings["pitch"]])
    ox,oz,oy=settings["target"]
    target=np.array([ox,oy,-oz])
    eye=target+settings["distance"]*np.array([np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)])
    look=unit(target-eye)
    right=unit(np.cross(look,[0.,0.,1.]))
    up=unit(np.cross(right,look))
    focal=settings["height"]/(2*np.tan(np.radians(settings["fov"]*.5)))
    return eye,look,right,up,focal

def gather_panel(frame, calibration, transform_index):
    pose=frame["extraTransforms"][transform_index]
    width, height = frame["camera"]["width"], frame["camera"]["height"]
    rot=BASIS.T@Rotation.from_quat(pose[:4]).as_matrix()@BASIS
    shift=BASIS.T@np.asarray(pose[4:])
    eye,look,right,up,focal=camera(frame)
    cx,cz=calibration["panel_center_xz"]
    sx,sz=calibration["panel_radii_xz"]
    a,b,c,d,e,f=calibration["surface_coefficients"]
    bounds=[]
    for angle in np.linspace(0,2*np.pi,32):
        u,v=np.cos(angle),np.sin(angle)
        p=np.array([cx+sx*u,a+b*u+c*v+d*u*u+e*u*v+f*v*v,cz+sz*v])@rot.T+shift-eye
        t=p@look
        bounds.append([width/2+focal*(p@right)/t,height/2-focal*(p@up)/t])
    extent=np.asarray(bounds)
    lo=np.clip(np.floor(extent.min(0)).astype(int)-3,[0,0],[width-1,height-1])
    hi=np.clip(np.ceil(extent.max(0)).astype(int)+4,[1,1],[width,height])
    x0,y0=lo
    x1,y1=hi
    if x1-x0<5 or y1-y0<5:
        return None
    y,x=np.mgrid[y0:y1,x0:x1]+.5
    rays=unit(look+(x-width/2)[:,:,None]*right/focal+(height/2-y)[:,:,None]*up/focal)
    local=unit(rays@rot)
    source=(eye-shift)@rot
    rate=(a-source[1])/np.maximum(local[:,:,1],.08)
    for _ in range(7):
        p=source+rate[:,:,None]*local
        u,v=(p[:,:,0]-cx)/sx,(p[:,:,2]-cz)/sz
        surface_y=a+b*u+c*v+d*u*u+e*u*v+f*v*v
        dx=(b+2*d*u+e*v)/sx
        dz=(c+e*u+2*f*v)/sz
        rate-=np.clip((p[:,:,1]-surface_y)/np.maximum(local[:,:,1]-dx*local[:,:,0]-dz*local[:,:,2],.16),-.09,.09)
    normal=unit(np.dstack((dx,-np.ones_like(dx),dz)))
    facing=-np.sum(local*normal,axis=-1)
    reflect=unit(local+2*facing[:,:,None]*normal) @ rot.T
    valid=(u*u+v*v<.93)&(facing>.11)&(rate>0)&(abs(p[:,:,1]-surface_y)<.004)
    weight=np.clip((.93-u*u-v*v)/.22,0.,1.)*np.clip((facing-.11)/.28,0.,1.)*valid
    return (slice(y0,y1),slice(x0,x1)),p@rot.T+shift,reflect,weight

def incoming(points, dirs, grid, lighting, distances):
    low, voxel_size, density, colors = grid
    probe=points[:,None,:]+dirs[:,None,:]*distances[None,:,None]
    coords=((probe-low)/voxel_size-.5).transpose(2,0,1)
    cover=map_coordinates(density,coords,order=1,prefilter=False)
    hits=cover>.18
    yes=hits.any(axis=1)
    first=np.argmax(hits,axis=1)
    cols=np.arange(len(points))
    q=coords[:,cols,first]
    rgb=np.column_stack([map_coordinates(c,q,order=1,prefilter=False) for c in colors])
    t=distances[first]
    world=probe[cols,first]
    beam = np.zeros(len(points))
    if lighting is not None:
        # Existing shot lighting uses [x, z, -y] in the renderer's world.
        lamp_x, lamp_z, minus_lamp_y = lighting["position"]
        dir_x, dir_z, minus_dir_y = lighting["direction"]
        ray = world - [lamp_x, -minus_lamp_y, lamp_z]
        radius = np.linalg.norm(ray, axis=1)
        aim = unit(ray) @ np.array([dir_x, -minus_dir_y, dir_z])
        beam = (np.clip((aim - .89) / .105, 0, 1)**1.6
                * np.exp(-.24 * radius) * lighting["intensity"])
    water=np.array([.025,.085,.123])
    attenuation=np.exp(-.14*t)
    env=(rgb*.54+beam[:,None]*rgb*[1.5,1.21,.84])*attenuation[:,None]+(1.-attenuation[:,None])*water
    return env*yes[:,None]

def composite(bgr, frame, calibration, grid, args, distances, fade):
    panel=gather_panel(frame,calibration,args.head_transform_index)
    if panel is None:
        return bgr,0,None
    loc,points,dirs,weight=panel
    tile=bgr[loc][:,:,::-1]/255.
    r,g,b=tile.transpose(2,0,1)
    luminance=tile@ [.2126,.7152,.0722]
    eyes=(b>.32)&(b-r>.055)&(g-r>.025)
    eyes=cv2.dilate(eyes.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    material=np.clip((.41-luminance)/.17,0.,1.)*np.clip((.034-(r-b))/.037,0.,1.)
    material=cv2.erode(material.astype(np.float32),np.ones((3,3),np.uint8))
    weight*=material
    weight[eyes]=0.
    visible=weight>.02
    if not visible.any():
        return bgr,0,None
    rays=incoming(points[visible],dirs[visible],grid,frame["camera"].get("lighting"),distances)
    transfer=np.zeros_like(tile)
    transfer[visible]=rays
    transfer=cv2.GaussianBlur(transfer,(0,0),.70)*weight[:,:,None]
    transfer[eyes]=0.
    # Screen contribution from the sampled geometry. The original dark display
    # and all non-visor pixels keep their supplied footage values.
    changed=np.clip(tile+(1.-tile)*transfer*args.strength*fade,0.,1.)
    result=bgr.copy()
    result[loc]=np.rint(changed[:,:,::-1]*255).astype(np.uint8)
    count=int(np.count_nonzero((result[loc].astype(int)-bgr[loc]).max(axis=2)>8))
    assert np.array_equal(result[loc][eyes],bgr[loc][eyes])
    return result,count,loc

def comparison(before,after,loc,path):
    height, width = before.shape[:2]
    rgb=[Image.fromarray(im[:,:,::-1]) for im in (before,after)]
    page=Image.new("RGB",(960,510),"#101923")
    draw=ImageDraw.Draw(page)
    for j,im in enumerate(rgb):
        page.paste(im.resize((480,270),Image.Resampling.LANCZOS),(480*j,28))
        draw.text((480*j+8,9),["ORIGINAL","REFLECTION ON"][j],fill="white")
        v,u=loc
        cropped=im.crop((max(0,u.start-25),max(0,v.start-24),min(width,u.stop+25),min(height,v.stop+24)))
        factor=min(462/cropped.width,195/cropped.height)
        cropped=cropped.resize((round(factor*cropped.width),round(factor*cropped.height)),Image.Resampling.LANCZOS)
        page.paste(cropped,(480*j+(480-cropped.width)//2,307))
    page.save(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path, help="Original constant-frame-rate video")
    parser.add_argument("--shot", required=True, type=Path, help="Spark sequence manifest")
    parser.add_argument("--scene", required=True, type=Path, help="Environment PLY in Spark model coordinates")
    parser.add_argument("--panel", required=True, type=Path, help="Quadratic visor fit in head-local Z-up coordinates")
    parser.add_argument("--output", required=True, type=Path, help="New MP4 path")
    parser.add_argument("--preview", type=Path, help="Optional original/reflected comparison PNG")
    parser.add_argument("--head-transform-index", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0, help="Manifest index corresponding to the first video frame")
    parser.add_argument("--strength", type=float, default=.96)
    parser.add_argument("--voxel-size", type=float, default=.105)
    parser.add_argument("--max-distance", type=float, default=7.5)
    parser.add_argument("--fade-in", type=float, default=0.)
    parser.add_argument("--fade-out", type=float, default=0.)
    args = parser.parse_args()
    if any(not math.isfinite(v) or v < 0 for v in (args.strength,args.fade_in,args.fade_out)):
        parser.error("Strength and fade times must be finite and nonnegative")
    if not math.isfinite(args.voxel_size) or args.voxel_size <= 0 or not .18 < args.max_distance <= 100:
        parser.error("Expected a positive voxel size and a ray distance between .18 and 100")
    if args.start_frame < 0 or args.head_transform_index < 0:
        parser.error("Frame and transform indices must be nonnegative")
    inputs = {p.resolve() for p in (args.video,args.shot,args.scene,args.panel)}
    outputs = [args.output, *([args.preview] if args.preview else [])]
    if len(set(p.resolve() for p in outputs)) != len(outputs) or any(p.resolve() in inputs for p in outputs):
        parser.error("Output paths must be distinct from all inputs and from each other")
    frames = json.loads(args.shot.read_text(encoding="utf-8-sig"))["frames"]
    calibration = json.loads(args.panel.read_text(encoding="utf-8-sig"))
    grid = scene_grid(args.scene,args.voxel_size)
    distances=np.arange(.18,args.max_distance,.15,dtype=np.float32)
    for path in outputs:
        path.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(args.video),cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"Cannot open {args.video}")
    width,height = (int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or min(width,height,length) <= 0:
        cap.release()
        raise ValueError("Video lacks valid size, frame rate or length")
    shot = frames[args.start_frame:args.start_frame+length]
    if len(shot)!=length or any((f["camera"]["width"],f["camera"]["height"])!=(width,height) for f in shot):
        cap.release()
        raise ValueError("Manifest frames do not cover the input video at its original resolution")
    if any(len(f.get("extraTransforms",()))<=args.head_transform_index or
           not f["extraTransforms"][args.head_transform_index] or
           len(f["extraTransforms"][args.head_transform_index])!=7 for f in shot):
        cap.release()
        raise ValueError("The selected head transform must be a seven-value XYZ/W quaternion and translation")
    rate=Fraction(fps).limit_denominator(1001)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=".visor-", suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    pixel_format = "yuv444p" if width % 2 or height % 2 else "yuv420p"
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s",f"{width}x{height}","-r",str(rate),"-i","-","-i",str(args.video),"-map","0:v:0","-map","1:a?",
         "-c:v","libx264","-crf","16","-preset","fast","-pix_fmt",pixel_format,"-c:a","copy",
         "-movflags","+faststart",str(temporary)]
    scores=[]
    peak=None
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
            try:
                for index,frame in enumerate(shot):
                    ok,original=cap.read()
                    if not ok:
                        raise ValueError(f"Source decode ended at frame {index}")
                    fade=min(1., index/(fps*args.fade_in) if args.fade_in else 1.,
                             (length+1-index)/(fps*args.fade_out) if args.fade_out else 1.)
                    result,count,loc=composite(original,frame,calibration,grid,args,distances,fade)
                    scores.append(count)
                    if loc is not None and (peak is None or count>peak[0]):
                        peak=(count,original,result,loc)
                    process.stdin.write(result.tobytes())
            finally:
                process.stdin.close()
            if process.wait()!=0:
                raise RuntimeError("FFmpeg could not encode the reflection pass")
        temporary.replace(args.output)
    finally:
        cap.release()
        temporary.unlink(missing_ok=True)
    if args.preview and peak is not None:
        _,original,result,loc=peak
        comparison(original,result,loc,args.preview)
    print(f"Wrote {len(scores)} frames. Peak visor change: {max(scores)} pixels above 8 RGB levels.")
    if not max(scores):
        print("No reflection exceeded 8 RGB levels. Compare the result before using it.")


if __name__=="__main__":
    main()
