"""Write assets/body.json once: how thick a human is along each bone, as shares of the stature.

python -B body_ratios.py MPFB_FOLDER OUT.json

Only these numbers are used later. The MakeHuman data they are read from is not shipped and never deformed.
Axes follow the drawing: x to image right, y down, z toward the viewer.
"""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from shared.bones import axes

GROUP = {"upperarm":"upper_arm","lowerarm":"forearm","wrist":"hand","finger":"hand","metacarpal":"hand",
         "upperleg":"thigh","lowerleg":"shin","foot":"foot","toe":"foot"}
JOINTS = dict(neck="neck",waist="spine-3",skull="head",eye="r-eye",**{f"{n}_{s}":f"{s[0]}-{m}" for s in ("right","left") for n,m in dict(
    shoulder="shoulder",elbow="elbow",wrist="hand",tip="finger-3-4",hip="upper-leg",knee="knee",ankle="ankle",toe="foot-2").items()})


def part_of(bone):
    for key,name in GROUP.items():
        if bone.startswith(key): return f"{name}_{bone[-1]}"
    if bone.startswith("neck"): return "neck"
    if bone.startswith(("spine04","spine05","pelvis","root")): return "hips"
    if bone.startswith(("spine","clavicle","shoulder","breast")): return "torso"
    return "head"


def target(path, count):
    d = np.zeros((count,3))
    with gzip.open(path,"rt") as f:
        for line in f:
            if line.strip() and line[0]!="#":
                i,*v = line.split(); d[int(i)] = list(map(float,v))
    return d


def sections(p, edges, a, b, count=11, face=False, reach=None, solid=False):
    """Oval sections across a bone, read where the edges of the body cross the plane."""
    _,size,e,u,v = axes(dict(a=a,b=b))
    q = p-a; s = q@e/size
    lo,hi = np.percentile(s[np.unique(edges)],[1,99])
    lo,hi = reach or (lo+(hi-lo)*.03,hi-(hi-lo)*.03)
    out = []
    for t in np.linspace(lo,hi,count):
        i,k = edges.T
        cross = (s[i]-t)*(s[k]-t)<0
        i,k = i[cross],k[cross]
        if len(i)<12: continue
        m = ((t-s[i])/(s[k]-s[i]))[:,None]
        c = q[i]+(q[k]-q[i])*m
        x,z = c@u,c@v
        l,r = np.percentile(x,[2,98])
        # The nose is not part of the skull.
        if face: z = z[abs(x-(l+r)/2)>.25*(r-l)/2]
        n,f = np.percentile(z,[2,98])
        out.append([t,(r-l)/2,(f-n)/2,(l+r)/2,(n+f)/2])
    out = np.array(out)
    # A plain body: single bumps between two sections are detail, not proportion.
    for _ in range(2): out[1:-1,1:] = (out[:-2,1:]+2*out[1:-1,1:]+out[2:,1:])/4
    if face:
        # The crown closes like an ellipse from the first section that could be read.
        c = 2*out[0,0]
        crown = [np.r_[f*out[0,0],out[0,1:3]*np.sqrt(f*(2-f*c)/(2-c)),out[0,3:]] for f in (.02,.08,.2,.4,.7)]
        out = np.vstack([crown,out])
    elif not reach:
        # Read sections stop short of a joint. The bone itself does not.
        first,last = out[0].copy(),out[-1].copy(); first[0],last[0] = 0,1
        out = np.vstack([first]*int(out[0,0]>0)+[out]+[last]*int(out[-1,0]<1))
    if solid:
        # Its flesh ends on a slant below the jaw. Above the last whole section it goes on into the head as thick as that.
        i = int(out[:,2].argmax()); out[:i,1:] = out[i,1:]
    t,w,d,cu,cv = out.T
    return dict(t=t,w=w,d=d,cu=cu,cv=cv)


def main():
    root,out = Path(sys.argv[1])/"data",Path(sys.argv[2])
    points,groups,edges,group = [],{},set(),""
    for line in (root/"3dobjs/base.obj").read_text(encoding="utf8").splitlines():
        if line.startswith("v "): points.append(list(map(float,line.split()[1:4])))
        elif line.startswith("g "): group = line[2:].strip()
        elif line.startswith("f "):
            ids = [int(a.split("/")[0])-1 for a in line.split()[1:]]
            groups.setdefault(group,set()).update(ids)
            if group=="body": edges |= {tuple(sorted(q)) for q in zip(ids,ids[1:]+ids[:1])}
    points,edges = np.array(points),np.array(sorted(edges))
    share = {}
    table = json.loads((root/"rigs/standard/weights.default.json").read_text(encoding="utf8"))
    for bone,rows in table["weights"].items():
        w = share.setdefault(part_of(bone),np.zeros(len(points)))
        for i,k in rows: w[i] += k
    names = list(share); owner = np.argmax([share[n] for n in names],0)
    macro = root/"targets/macrodetails"
    kinds = {}
    for sex in ("female","male"):
        base = points+np.mean([target(macro/f"{r}-{sex}-young.target.gz",len(points)) for r in ("african","asian","caucasian")],axis=0)
        kinds[sex] = [base+target(macro/f"universal-{sex}-young-{k}.target.gz",len(points)) for k in ("averagemuscle-averageweight","minmuscle-minweight")]
    kinds["neutral"] = [(a+b)/2 for a,b in zip(kinds["female"],kinds["male"])]
    result = dict(origin="Ratios read from the MakeHuman base mesh and macro targets (CC0). Shares of the stature.",builds={})
    for kind,pair in kinds.items():
        read = []
        for p in pair:
            p = p*[1,-1,1]
            body = np.array(sorted(groups["body"]))
            tall = np.ptp(p[body,1]); p = p/tall
            j = {n:p[sorted(groups["joint-"+g])].mean(0) for n,g in JOINTS.items()}
            ground = p[body,1].max()
            head = p[owner==names.index("head")]; head = head[np.isin(np.flatnonzero(owner==names.index("head")),body)]
            front = head[head[:,2]>j["skull"][2]+.035]
            chin = front[front[:,1].argmax()]*[0,1,1]
            mid = lambda n:(j[n+"_right"]+j[n+"_left"])/2
            ends = dict(head=([0,head[:,1].min(),j["skull"][2]],[0,chin[1],j["skull"][2]]),neck=(j["skull"],j["neck"]),
                        torso=(j["neck"],j["waist"]),hips=(j["waist"],mid("hip")))
            for s,side in (("R","right"),("L","left")):
                for n,(a,b) in dict(upper_arm=("shoulder","elbow"),forearm=("elbow","wrist"),hand=("wrist","tip"),
                                    thigh=("hip","knee"),shin=("knee","ankle")).items():
                    ends[f"{n}_{s}"] = (j[f"{a}_{side}"],j[f"{b}_{side}"])
                a,b = j["ankle_"+side].copy(),j["toe_"+side].copy()
                a[1] = b[1] = a[1]+.6*(ground-a[1])
                ends["foot_"+s] = (a,b)
            limbs = {}
            for n,(a,b) in ends.items():
                # Chest and pelvis are one trunk. Read alone, each would end in a ragged border.
                trunk = dict(torso=(.03,1.),hips=(0.,1.1)).get(n)
                mine = edges[np.isin(owner[edges],[names.index(k) for k in (("torso","hips") if trunk else (n,))]).all(1)]
                a,b = np.asarray(a,float),np.asarray(b,float)
                if n.startswith("thigh"):
                    # The flesh at the root of a thigh moves with the pelvis in the mesh, but it is thigh. Up to the middle of the body all of it counts.
                    side = np.sign(b[0]); mine = edges[np.isin(owner[edges],[names.index(k) for k in (n,"hips","shin"+n[-2:])]).all(1)&(p[edges][...,0]*side>=-1e-6).all(1)]; trunk = (0.,1.)
                limbs[n] = dict(a=a,b=b,**sections(p,mine,a,b,face=n=="head",reach=trunk,solid=n=="neck"))
            read.append((j,limbs,dict(chin=chin,ground=ground,head_width=np.ptp(head[:,0]))))
        (j,limbs,extra),(_,thin,_) = read
        extra["slim"] = {n:min(1.,float(np.sqrt(np.median(thin[n]["w"])*np.median(thin[n]["d"])/(np.median(limbs[n]["w"])*np.median(limbs[n]["d"]))))) for n in limbs}
        result["builds"][kind] = dict(joints=j,limbs=limbs,**extra)
    def plain(v):
        if isinstance(v,dict): return {k:plain(q) for k,q in v.items()}
        if isinstance(v,(np.ndarray,list,tuple)): return [plain(q) for q in v]
        return round(float(v),5) if isinstance(v,(float,np.floating)) else v
    out.write_text(json.dumps(plain(result),indent=1),encoding="utf8")
    f = result["builds"]["female"]
    for n in ("torso","hips","thigh_R","foot_R","head"): print(n,{k:np.round(f["limbs"][n][k],3).tolist() for k in ("t","w","d","cv")})
    print(out.stat().st_size,"bytes")


if __name__=="__main__":
    main()
