"""Find named parts in every view with SAM 3. Runs inside a ComfyUI environment, on the CPU unless told otherwise.

Usage: python sam3_words.py views.json words.json OUT --comfy DIR [--checkpoint FILE] [--device cpu|cuda]
views.json gives the sheet and a crop per figure. words.json gives for each figure the English nouns to look for in the
whole picture, and zooms: more nouns to look for only around what earlier nouns found, where they are drawn small.
Writes OUT/<view>.npz with every candidate mask and OUT/found.json with their words, scores and boxes.
A picture takes about 25 seconds and a word about 5 on 8 cores.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("views",type=Path); p.add_argument("words",type=Path); p.add_argument("out",type=Path)
p.add_argument("--comfy",type=Path,required=True)
p.add_argument("--checkpoint",type=Path)
p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
a = p.parse_args()
sys.argv = [sys.argv[0],"--cpu"] if a.device=="cpu" else [sys.argv[0],"--force-fp32"] # The same precision on both. With half of it the regions fray.
sys.path.insert(0,str(a.comfy.resolve()))
import comfy.options
comfy.options.enable_args_parsing()
import numpy as np
import torch
from PIL import Image
import comfy.sd
import comfy.utils
import comfy.model_management as mm

# The lowest score that is kept. The choice between candidates is made later, from all of them.
KEEP = .2
SIZE = 1008  # The input size SAM 3 was trained with.


def around(rows, masks, names, size):
    """The box of everything found under these words, with a tenth of its size left free around it."""
    best = {}
    for r,m in zip(rows,masks):
        if r["word"] in names and r["score"]>=.5: best.setdefault(r["word"],[]).append(m)
    if not best: return None
    y,x = np.nonzero(np.logical_or.reduce([m for q in best.values() for m in q]))
    l,t,r,b = x.min(),y.min(),x.max()+1,y.max()+1
    k = round(.1*max(r-l,b-t))
    return max(0,int(l-k)),max(0,int(t-k)),min(size[0],int(r+k)),min(size[1],int(b+k))


def main():
    t0 = time.time()
    say = lambda s: print(f"{time.time()-t0:6.1f}s {s}",flush=True)
    cfg = json.loads(a.views.read_text(encoding="utf8"))
    words = json.loads(a.words.read_text(encoding="utf8"))
    file = a.checkpoint or a.comfy/"models/checkpoints/sam3.pt"
    comfy.utils.MMAP_TORCH_FILES = True
    sd = comfy.utils.load_torch_file(str(file))
    # Only the pooled text vector uses this matrix, and the detector does not read that vector.
    for k in [k for k in sd if k.endswith("language_backbone.encoder.text_projection")]: sd.pop(k)
    model,clip,_,_ = comfy.sd.load_state_dict_guess_config(sd,output_vae=False,output_clip=True)
    del sd
    if a.device=="cuda": mm.load_model_gpu(model)
    net = model.model.diffusion_model.detector
    dev = mm.get_torch_device(); kind = model.model.get_dtype()
    say(f"model ready on {dev}")
    sheet = (a.views.parent/cfg["sheet"]).resolve()
    im = Image.open(sheet).convert("RGB")
    a.out.mkdir(parents=True,exist_ok=True)
    found = {}
    with torch.inference_mode():
        text = {}
        every = sorted({w for q in words.values() for z in [q["whole"]]+[v["words"] for v in q.get("zooms",[])] for w in z})
        for w in every:
            c = clip.encode_from_tokens_scheduled(clip.tokenize(w))
            m = c[0][1].get("attention_mask")
            text[w] = net.backbone["language_backbone"]["resizer"](c[0][0].to(dev,kind)),None if m is None else m.to(dev)
        say(f"{len(every)} words read")
        for name in cfg["figures"]:
            l,t,r,b = cfg[name]["crop"]
            pic = im.crop((l,t,r,b))
            masks,rows = [],[]
            def search(box, words, label):
                x = torch.from_numpy(np.asarray(pic.crop(box)).astype("f")/255)[None].movedim(-1,1)
                x = comfy.utils.common_upscale(x,SIZE,SIZE,"bicubic",crop="disabled").clamp(0,1).to(dev,kind)
                trunk = net.backbone["vision_backbone"].trunk(x)
                for w in words:
                    q = net.forward_from_trunk(trunk,*text[w])
                    s = q["scores"][0].sigmoid().float()
                    k = torch.where(s>KEEP)[0]
                    if not len(k): continue
                    size = box[3]-box[1],box[2]-box[0]
                    y = torch.nn.functional.interpolate(q["masks"][:,k].float(),size=size,mode="bicubic",align_corners=False)[0]
                    firm = ((y>1).flatten(1).sum(1)/(y>-1).flatten(1).sum(1).clamp(min=1)).tolist() # How much of the answer stays when the limit is moved, as in the mask generator of SAM.
                    for one,score,stable in zip((y>0).cpu().numpy(),s[k].tolist(),firm):
                        if not one.any(): continue
                        full = np.zeros((b-t,r-l),bool); full[box[1]:box[3],box[0]:box[2]] = one
                        masks.append(full); rows.append(dict(word=w,score=round(score,4),stable=round(stable,4),scope=label,box=list(box)))
                say(f"{name} {label}: {len(rows)} candidates")
            if words.get(name,{}).get("whole"): search((0,0,*pic.size),words[name]["whole"],"whole")
            for zoom in words.get(name,{}).get("zooms",[]):
                box = zoom.get("box") or around(rows,masks,zoom["around"],pic.size) # A box is where an agent saw it.
                if box: search(box,zoom["words"],"+".join(zoom["around"]))
            np.savez_compressed(a.out/f"{name}.npz",bits=np.packbits(np.array(masks,bool).reshape(len(masks),b-t,r-l),axis=2))
            found[name] = rows
            (a.out/f"{name}.json").write_text(json.dumps(rows),encoding="utf8")
    digest = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    (a.out/"found.json").write_text(json.dumps(dict(sheet=digest(sheet),views=digest(a.views),words=digest(a.words),
        model=file.name,device=a.device,found=found),indent=1),encoding="utf8")
    say("done")


main()
