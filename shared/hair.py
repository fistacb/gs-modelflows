"""Hair laid over a head shape: locks start at the crown, follow the skull and hang from its widest point."""
import numpy as np

SHAPE = np.array([.3,.7,.92,1.,1.,1.,.88,.4])


def scalp(item, hosts):
    spec = item["scalp"]
    keys = {"host","count","angles","tip","lift","uneven","sway","flick","top"}
    if not isinstance(spec,dict) or set(spec)-keys or not {"host","count","angles","tip"}<=set(spec):
        raise ValueError(f"scalp: host, count, angles, tip and optional {sorted(keys-{'host','count','angles','tip'})}")
    if spec["host"] not in hosts:
        raise ValueError("scalp host must be a profile")
    head,count = hosts[spec["host"]],spec["count"]
    a,b = spec["angles"]
    if type(count)!=int or not 2<=count<=200 or not 0<b-a<=360:
        raise ValueError("scalp: count 2..200, angles increasing degrees with 0 at the front and 90 at image right")
    ys = np.linspace(head.lo,head.hi,400)
    cx,r,f,bk = head.fn(ys).T
    wide = ys[np.argmax(r+(f-bk)/2)]
    top = float(spec.get("top",head.lo+(wide-head.lo)*.04))
    tip = np.asarray(spec["tip"],float)
    if not head.lo<=top<wide or tip.shape not in ((),(2,)) or tip.min()<=top:
        raise ValueError("scalp: top lies above the widest part, tip is one height or [front, back] below the top")
    lift,uneven = float(spec.get("lift",0)),float(spec.get("uneven",6))
    sway,flick = float(spec.get("sway",6)),float(spec.get("flick",0))
    width = float(item["width"])
    locks = []
    for j in range(count):
        turn = np.radians(a+(b-a)*(j+.5)/count)
        end = tip if tip.ndim==0 else tip[0]+(tip[1]-tip[0])*(1-np.cos(turn))/2
        # Fixed irregular offsets: neighbors differ, and the same design always gives the same hair.
        end = float(end)+uneven*np.sin(j*2.4)
        # Hair hangs from where the head sticks out most in this direction.
        rim = head.place(np.full(len(ys),turn),ys)
        hang = max(ys[np.argmax(rim[:,0]*np.sin(turn)+rim[:,2]*np.cos(turn))],top+1e-3)
        t = np.linspace(0,1,8)
        y = top+(end-top)*t**1.12
        bend = turn+np.radians(sway)*np.sin(j*1.7)*t**2
        on = np.clip(y,head.lo+1e-6,hang)
        n = head.outward(bend,on)
        p = head.place(bend,on)+n*(lift*np.sqrt(t))[:,None]
        p[:,1] = y
        out = np.c_[np.sin(bend),np.zeros(8),np.cos(bend)]
        p += out*(flick*t**5)[:,None]
        face = n+out*.3
        locks.append(dict(path=p.tolist(),face=face.tolist(),width=(width*SHAPE*(1+.12*np.sin(j*3.1))).tolist()))
    return locks
