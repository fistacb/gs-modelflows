"""Everything that is read off the drawing once the parts are known. One file holds it: measurements.json.

Nothing is guessed here. What a view does not show is null, together with the reason, and is left to the estimation.
Lengths are pixels of the sheet: X to the viewer's right from the middle of the front view, Y down, Z toward the viewer.
"""
import numpy as np
from scipy import ndimage as nd
import solid

FACE = dict(outline=range(0,5),brow_right=range(5,8),brow_left=range(8,11),eye_right=range(11,17),eye_left=range(17,23),nose=[23],mouth=range(24,28))


def rows(sheet, view, name):
    """Per row where the part begins and ends, null where another part hides that end, and how far it is seen at least."""
    out = []
    for y in np.flatnonzero((sheet.owner[view]==sheet.id[name]).any(1)):
        r = solid.runs(sheet,view,name,int(y))
        if r: out.append([int(y),r[0][0] if r[0][2] else None,r[-1][1] if r[-1][3] else None,r[0][0],r[-1][1]])
    return out


def ends(sheet, view, name):
    """The first and the last row, and which part hides the end there if it is not a real one."""
    o = sheet.owner[view]; me = sheet.id[name]; q = np.flatnonzero((o==me).any(1)); over = np.r_[False,sheet.hides[:,me-1]]; out = {}
    for key,y,beyond in (("top",q[0],q[0]-1),("bottom",q[-1],q[-1]+1)):
        next_ = o[beyond][o[y]==me] if 0<=beyond<len(o) else np.zeros(1,int)
        hid = next_[over[next_]]; real = len(hid)<=len(next_)/2
        out[key] = dict(y=int(y) if real else None,seen=int(y),hidden_by=None if real else sheet.names[np.bincount(hid).argmax()-1])
    return out


def openings(sheet, view, name, inner, line):
    """Where a part that may be open shows what lies inside it: the rows of every opening."""
    own = sheet.owner[view]==sheet.id[name]; q = np.flatnonzero(own.any(1)); seen = np.isin(sheet.owner[view],[sheet.id[n] for n in inner])
    seen[:q[0]] = False; seen[q[-1]+1:] = False
    seen = nd.binary_opening(seen,iterations=max(1,round(line/2))); lab,k = nd.label(seen); out = []
    for i,s in enumerate(nd.find_objects(lab)):
        m = lab[s]==i+1; r = [np.flatnonzero(m[j]) for j in range(len(m))]
        span = [np.sort(sheet.across(view,np.array([a[0],a[-1]+1.])+s[1].start)) for a in r]
        out.append([[int(s[0].start+j),*map(float,e)] for j,e in enumerate(span)])
    return out


def pieces(sheet, view, name):
    """Separate pieces of a small part: middle, size and area."""
    lab,k = nd.label(sheet.owner[view]==sheet.id[name],np.ones((3,3))); out = []
    for i in range(1,k+1):
        y,x = np.nonzero(lab==i)
        if len(y)>=12: out.append(dict(at=[float(sheet.across(view,x.mean()+.5)),float(y.mean()+.5)],size=[int(np.ptp(x)+1),int(np.ptp(y)+1)],area=len(y)))
    return out


def color(sheet, view, name, line):
    got = sheet.ink(view,name,line)
    if got is None: return None
    box,full,own = got; return np.median(full[own[box]],axis=0).round(1).tolist()


def face(sheet, points, eyes):
    """The points of the face the detector found in front, and the places both views show."""
    pick = lambda ids: [[float(v) for v in points[f"face0_{i}"]] for i in ids if f"face0_{i}" in points]
    out = dict(front={k:pick(v) for k,v in FACE.items()},eyes={v:[[float(a) for a in e] for e in q["eye"]] for v,q in eyes.items()},ear=None)
    ear = [n for n in sheet.names if n.startswith("ear") and sheet.seen("side",n)] if "side" in sheet.owner else []
    if ear:
        y,x = np.nonzero(np.isin(sheet.owner["side"],[sheet.id[n] for n in ear])); z = np.sort(sheet.across("side",np.array([x.min(),x.max()+1.])))
        out["ear"] = dict(z=z.tolist(),y=[int(y.min()),int(y.max()+1)])
    return out


def take(sheet, roles, base, points, eyes, line):
    parts = {}; missing = []
    for n in sheet.names:
        r = roles[base(n)]; views = [v for v in sheet.views() if sheet.seen(v,n)]
        if not views: missing.append(dict(part=n,what="all",why="no view shows it")); continue
        d = parts[n] = dict(views={})
        for v in views:
            q = dict(rows=rows(sheet,v,n),ends=ends(sheet,v,n),color=color(sheet,v,n,line))
            if r.get("open"):
                q["openings"] = openings(sheet,v,n,[k for k in sheet.names if k!=n and (roles[base(k)].get("skin") or k=="face" or roles[base(k)]["layer"]<r["layer"] and roles[base(k)]["on"] in r["covers"])],line)
            if r["shape"]=="ornament": q["pieces"] = pieces(sheet,v,n)
            d["views"][v] = q
        # What is asked of every part: its width from the front, its thickness from the side, and where it ends.
        for what,v in (("width","front"),("thickness","side")):
            got = d["views"].get(v,{}).get("rows",[])
            if not got: missing.append(dict(part=n,what=what,why=f"not in the {v} view")); continue
            for side,k in (("first",1),("second",2)):
                hid = [q[0] for q in got if q[k] is None]
                if hid: missing.append(dict(part=n,what=f"{what}, {side} edge",why="hidden",rows=[[int(a[0]),int(a[-1])] for a in np.split(np.array(hid),np.flatnonzero(np.diff(hid)>1)+1)]))
        for key in ("top","bottom"):
            e = d["views"].get("front",{}).get("ends",{}).get(key)
            if e and e["y"] is None: missing.append(dict(part=n,what=key,why="hidden by "+e["hidden_by"]))
        # How far the back disagrees with the front about the same edges. The front counts.
        if {"front","back"}<=set(views):
            a,b = ({q[0]:q for q in d["views"][v]["rows"]} for v in ("front","back"))
            off = [abs(a[y][k]-b[y][k]) for y in a.keys()&b.keys() for k in (1,2) if a[y][k] is not None and b[y][k] is not None]
            d["back_differs"] = round(float(np.median(off)),2) if off else None
    return dict(line=line,parts=parts,face=face(sheet,points,eyes),missing=missing)
