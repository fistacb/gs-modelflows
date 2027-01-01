"""A drawing of a figure whose every size is known, for checks.py: front, side and back, with the answers the local models would give.

It has one part for every way of building a shape. The figure is a posed body from assets/body.json, and what it wears lies around that."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import place.skeleton as skeleton
from shared.bones import rings

PAPER,INK = 255,(40,30,40)
TRIM,GEM = (225,180,80),(250,190,60) # The hem of the coat has a trim, and the right half of the plate another color. Both belong to their part.
COLORS = dict(head=(240,205,180),neck=(236,200,176),hand=(238,202,178),hair=(150,90,60),coat=(60,90,160),sleeve=(90,120,190),stocking=(190,190,210),shoe=(90,60,50),belt=(200,170,60),plate=(210,70,70),cord=(70,170,110),hat=(110,60,140),plume=(150,90,180),staff=(160,130,90))
SHAPES = dict(head="head",neck="neck",hand="hand",hair="strand",coat="wrap",sleeve="tube",stocking="tube",shoe="tube",belt="band",plate="attached",cord="cord",hat="closed",plume="flare",staff="separate")

# How the figure was put together, for the comparison with what the skill finds: what each part lies on or goes around, from the inside out.
TRUTH = dict(over=[("coat","stocking"),("belt","coat"),("plate","coat"),("cord","belt"),("cord","coat"),("shoe","stocking"),("hat","hair"),("plume","hair"),("hair","face"),("hair","neck"),("sleeve","hand"),("sleeve","neck"),("sleeve","belt"),("hand","coat"),("hand","cord"),("staff","hand")],
             beside=[("coat","sleeve"),("cord","staff")],
             host=dict(belt="coat",plate="coat",cord="belt",plume="hat"),pairs=["hand","sleeve","stocking","shoe"],limbs=dict(coat=["leg","torso"],sleeve=["arm"],stocking=["leg"],shoe=["leg"],belt=["torso"],hat=["head"],hair=["head"]))

HELD = dict(staff="hand_R") # What is held in which hand.


def solids(scale, wide, legs):
    """{part: points on its surface}. wide: how stout the body is. legs: how long the legs are against the usual."""
    t = skeleton.template("female"); at = lambda q: np.asarray(q,float)*scale; j = {n:at(v) for n,v in t["joints"].items()}
    for s in ("right","left"):
        hip,ankle = j["hip_"+s].copy(),j["ankle_"+s].copy(); more = (ankle-hip)*(legs-1)
        for n in ("knee","ankle","toe"): j[n+"_"+s] = j[n+"_"+s]+more*(.5 if n=="knee" else 1)
        for n in ("elbow","wrist","tip"): j[n+"_"+s] = j[n+"_"+s]+np.array([(-1 if s=="right" else 1)*scale*.03*("elbow wrist tip".split().index(n)+1),0,0])
    ground = float(at([0,t["ground"],0])[1])+(at(t["joints"]["ankle_left"])[1]-at(t["joints"]["hip_left"])[1])*(legs-1)
    limbs = skeleton.pose(t,j,scale,{n:wide if n not in ("head","neck") else 1. for n in t["limbs"]},(scale,at(t["chin"]),t["chin"]),{n:np.array([0.,1.,1.,ground]) for n in ("foot_R","foot_L")})
    def around(names, grow, keep=None):
        q = [rings(dict(limbs[n],w=(np.asarray(limbs[n]["w"])+grow).tolist(),d=(np.asarray(limbs[n]["d"])+grow).tolist()),1.) for n in names]; q = np.vstack(q); return q if keep is None else q[keep(q)]
    y = lambda n: j[n][1]; hip,knee,wrist,ankle = y("hip_left"),y("knee_left"),y("wrist_left"),y("ankle_left"); g = scale*.012; out = {}
    head = around(["head"],0); top,chin = head[:,1].min(),head[:,1].max(); eye = float(at(t["joints"]["eye"])[1]); mid = head.mean(0)
    out["head"],out["neck"],out["hand"] = head,np.vstack([around(["neck"],0),around(["torso","upper_arm_R","upper_arm_L"],0,lambda q:q[:,1]<=y("neck")+2*g)]),np.vstack([around(["hand_"+s],0) for s in "RL"])
    out["stocking"] = np.vstack([around(["thigh_"+s,"shin_"+s],1.) for s in "RL"]); out["shoe"] = np.vstack([around(["shin_"+s,"foot_"+s],g,lambda q:q[:,1]>ankle-.35*(ankle-knee)) for s in "RL"])
    out["sleeve"] = np.vstack([around(["upper_arm_"+s,"forearm_"+s],g,lambda q:q[:,1]<wrist-2) for s in "RL"])
    body = around(["torso","hips"],2*g,lambda q:q[:,1]>y("neck")+g); a = np.linspace(-np.pi,np.pi,720); hem = hip+.35*(knee-hip); low = body[abs(body[:,1]-hip)<2]; w,d = np.ptp(low[:,0])/2,np.ptp(low[:,2])/2; z = (low[:,2].min()+low[:,2].max())/2
    out["coat"] = np.vstack([body[body[:,1]<hip],*(np.c_[(w+(h-hip)*.35)*np.cos(a),0*a+h,z+(d+(h-hip)*.35)*np.sin(a)] for h in np.arange(hip,hem,.7))])
    waist = y("waist"); ring = body[abs(body[:,1]-waist)<1.5]; w,d = np.ptp(ring[:,0])/2+g/2,np.ptp(ring[:,2])/2+g/2; z = (ring[:,2].min()+ring[:,2].max())/2; tall = scale*.02
    out["belt"] = np.vstack([np.c_[w*np.cos(a),0*a+h,z+d*np.sin(a)] for h in np.arange(waist-tall/2,waist+tall/2,.7)])
    r = scale*.022; u,v = (k.ravel() for k in np.meshgrid(np.arange(-r,r,.6),np.arange(-r,r,.6))); u,v = u[u*u+v*v<r*r],v[u*u+v*v<r*r]; chest = (y("neck")+waist)/2; f = body[(abs(body[:,1]-chest)<3)&(abs(body[:,0])<4)][:,2].max()
    out["plate"] = np.vstack([np.c_[u,chest+v,0*u+f+k] for k in np.arange(0,g,.7)])
    # A cord hangs from the belt, past the hem, in front of the body.
    k = np.linspace(0,1,400)[:,None]; r = scale*.007; a_ = np.linspace(-np.pi,np.pi,24); c = np.c_[0*k-w/2,waist+k*(hem-waist)*1.3,z+d+r+k*(hem-hip)*.5]; out["cord"] = (c[:,None]+np.stack([r*np.cos(a_),0*a_,r*np.sin(a_)],1)[None]).reshape(-1,3)
    big = lambda s: (head-mid)*s+mid; brow = eye-.35*(eye-top); hair = big(1.3); out["hair"] = hair[(hair[:,1]<chin+.1*(chin-top))&~((hair[:,2]>mid[2]+.1*(chin-top))&(hair[:,1]>brow+.1*(eye-top)))]
    hat = big(1.42); hat = hat[hat[:,1]<brow]; out["hat"] = np.vstack([hat*[1,1,1]]); foot = hat[hat[:,1]>brow-2]; w,d = np.ptp(foot[:,0])/2,np.ptp(foot[:,2])/2
    out["plume"] = np.vstack([np.c_[w*s*np.cos(a),0*a+brow+(s-1)*scale*.03,mid[2]+d*s*np.sin(a)] for s in np.linspace(1,1.6,90)])
    wr = j["tip_right"]; r = scale*.008; h = np.arange(ground-scale*.75,ground,.7); out["staff"] = (np.c_[0*h+wr[0],h,0*h+wr[2]+scale*.02][:,None]+np.stack([r*np.cos(a_),0*a_,r*np.sin(a_)],1)[None]).reshape(-1,3)
    return out,j,dict(ground=ground,eye=eye,chin=chin,top=top,half=np.ptp(head[:,0])/2,front=head[:,2].max(),g=g,trim=hem-1.5*g,hem=hem)


def draw(folder, scale=380., wide=1., legs=1.):
    """Writes sheet.png, measured/ and parts.json into the folder, and returns what is known about the figure."""
    folder = Path(folder); (folder/"measured/points").mkdir(parents=True); parts,j,known = solids(scale,wide,legs); names = list(COLORS)
    every = np.vstack(list(parts.values())); pad = 12; y0 = int(np.floor(every[:,1].min()))-pad; h = int(np.ceil(known["ground"]))+pad-y0; reach = int(np.ceil(abs(every[:,[0,2]]).max()))+pad; w = 2*reach
    sheet = np.full((h,3*w,3),PAPER,np.uint8); cfg = dict(figures=[]); regions = {}; views = {}
    for i,(v,across,depth) in enumerate((("front",(0,1),(2,1)),("side",(2,-1),(0,1)),("back",(0,-1),(2,-1)))):
        # Points into pixels, the nearest one seen. The side view looks at the left side, the face to the left.
        deep = np.full((h,w),-np.inf); own = np.zeros((h,w),int)
        for k,n in enumerate(names):
            q = parts[n]; c,r = np.floor(q[:,across[0]]*across[1]+reach).astype(int),np.floor(q[:,1]-y0).astype(int); d = np.full((h,w),-np.inf); np.maximum.at(d,(r,c),q[:,depth[0]]*depth[1]); d = nd.grey_closing(np.where(np.isfinite(d),d,-1e6),size=(3,3)); m = (d>-1e5)&(d>deep); deep[m] = d[m]; own[m] = k+1
        tone = np.array([(PAPER,)*3,*COLORS.values()],np.uint8)[own]; row,col = np.indices(own.shape); tone[(own==1+names.index("coat"))&(row+y0+.5>known["trim"])] = TRIM; tone[(own==1+names.index("plate"))&(col+.5>reach)] = GEM; edge = np.zeros(own.shape,bool)
        for a,b in ((np.s_[1:],np.s_[:-1]),(np.s_[:,1:],np.s_[:,:-1])): m = own[a]!=own[b]; edge[a] |= m; edge[b] |= m
        tone[edge&(own>0)] = INK
        eyes = []; e = int(round(known["eye"]-y0)); s = max(2,int(scale*.008))
        if v!="back":
            for x in ((-.4,.4) if v=="front" else (-.82,)): c = int(round(reach+x*(known["half"] if v=="front" else known["front"]))); tone[e-s:e+s,c-s:c+s] = (60,40,120); eyes.append(c)
            c = reach if v=="front" else int(reach-.85*known["front"]); m = int(round(known["chin"]-y0-.22*(known["chin"]-known["eye"]))); tone[m:m+2,c-2*s:c+2*s] = (170,70,70)
        k = f"figure{i+1}"; sheet[:,i*w:(i+1)*w] = tone; yy,xx = np.nonzero(own); cfg["figures"].append(k); views[v] = k
        cfg[k] = dict(crop=[i*w,0,(i+1)*w,h],box=[int(xx.min()+i*w),int(yy.min()),int(xx.max()+1+i*w),int(yy.max()+1)]); got = [n for n in range(len(names)) if (own==n+1).any()]
        o = np.zeros_like(own)
        for r_,n in enumerate(got): o[own==n+1] = r_+1
        np.savez_compressed(folder/"measured"/f"{k}.npz",owner=o); regions[k] = [dict(id=f"r{r_+1}",area=int((o==r_+1).sum()),words={names[n]:1.}) for r_,n in enumerate(got)]
    put = lambda q,s=.9: [float(q[0]+reach),float(q[1]-y0),s]; f = known; points = {n:put(q) for n,q in j.items() if n.split("_")[0] in ("shoulder","elbow","wrist","hip","knee","ankle")}
    points.update(ear_right=put((-f["half"],f["eye"])),ear_left=put((f["half"],f["eye"])),eye_right=put((-.4*f["half"],f["eye"])),eye_left=put((.4*f["half"],f["eye"])))
    for i,q in {0:(-f["half"]*.9,f["eye"]),1:(-f["half"]*.6,f["chin"]-5),2:(0,f["chin"]),3:(f["half"]*.6,f["chin"]-5),4:(f["half"]*.9,f["eye"]),**{k:(-.4*f["half"],f["eye"]) for k in range(11,17)},**{k:(.4*f["half"],f["eye"]) for k in range(17,23)},**{k:(0,f["chin"]-.22*(f["chin"]-f["eye"])) for k in range(24,28)}}.items(): points[f"face0_{i}"] = put(q)
    save = lambda n,d: (folder/n).write_text(json.dumps(d),encoding="utf8")
    save("measured/figures.json",cfg); save("measured/regions.json",dict(views=views,items=[],regions=regions)); save("measured/tags.json",{k:{"1girl":.9} for k in cfg["figures"]}); save("measured/points/landmarks.json",dict(points=points))
    where = lambda n: {v:[q["id"] for q in regions[k] if n in q["words"]] for v,k in views.items() if any(n in q["words"] for q in regions[k])}
    save("parts.json",dict(parts=[dict(id=n,name=n,shape=SHAPES[n],regions=where(n),reason="drawn so") for n in names if where(n)]))
    # What an agent would answer who looks at the drawing.
    save("relations.json",{n:dict(in_front_of=[b.replace("head","face") for a,b in TRUTH["over"] if a==n],next_to=[b for a,b in TRUTH["beside"] if a==n],reason="drawn so",**{"attached_to":q[n] for q in (TRUTH["host"],HELD) if n in q}) for n in names if where(n)})
    (folder/"truth").mkdir(exist_ok=True); save("truth/truth.json",TRUTH); np.savez_compressed(folder/"truth/points.npz",**parts) # For the comparison only. No stage reads it.
    Image.fromarray(sheet).save(folder/"sheet.png"); Image.fromarray(sheet).save(folder/"measured/sheet.png")
    return dict(known,points=parts,joints=j,y0=y0,height=h)
