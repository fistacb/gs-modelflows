"""The clothes of one character on the body of another: from the placed/ and surface/ of two WORK folders to those of a third one."""
import numpy as np
from scipy.spatial import cKDTree
import mesh
from names import further_in
from schema import read,save,save_surfaces,surfaces,there


def refuse_unknown(work, asked, parts):
    """The units that are worn there. A unit that nobody wears is refused."""
    have = {q["unit"] for q in parts.values()}-{"body"}
    if {*asked}-have: raise SystemExit(f"{work.name} has no unit {', '.join(sorted({*asked}-have))}. It has: {', '.join(sorted(have))}")
    return have


def fit(source, wearer, out, units, keep):
    """The clothes of one character on the body of another. shared/fit.py gives them the size and the place for that body. Then they
    are layered again on it, from the inside out, so that nothing comes through. The body of the wearer stays as it is. source, wearer: WORK folders that have their surfaces. units: none stands for all."""
    from shared.fit import Body,Fit
    a,b = (read(w/"placed/placement.json") for w in (source,wearer)); rows = a["parts"]; own = surfaces(source,rows); have = refuse_unknown(source,units,rows); refuse_unknown(wearer,keep,b["parts"]); units = {*units}
    if not units: units = have
    parts = {n:q for n,q in b["parts"].items() if q["unit"] in {"body",*keep}}; got = surfaces(wearer,parts); top = max(q["layer"] for q in parts.values()); mine = {n for n,q in rows.items() if q["unit"] in units}
    called = {n:f"{n}_{source.name}" for n in {*parts,*(q["unit"] for q in parts.values())}}; new = lambda n: called.get(n,n); names = {n:new(n) for n in mine}; known = {*parts,*names.values()}; skin = lambda cfg: [n for n,q in cfg["parts"].items() if q["unit"]=="body"]
    def body(cfg, face):
        lines,at,q = {},0,[]
        for n in skin(cfg): k = mesh.lay(face[n],1.)[0]; lines[n] = dict(bone=cfg["parts"][n]["bone"],start=at,stop=at+len(k)); at += len(k); q.append(k)
        q = np.vstack(q); return Body(np.c_[q[:,0],-q[:,2],cfg["floor"]-q[:,1]]/100,[0,cfg["floor"],100],lines)
    move = Fit(body(a,own),body(b,got)); went,left = {},{}
    def below(n):
        """The garments under this one: those further in that go around the same limb. What is fixed to one of them lies below too."""
        around = {*rows[n]["around"]}; further = sorted(mine&{*further_in(n,rows)}); inner = [k for k in further if rows[k]["shape"]!="separate" and rows[k]["host"] is None and ({k,*rows[k]["around"]}&around)]; return inner+[k for k in further if rows[k]["host"] in inner]
    def held(n, m, chain):
        """A thing that is held does not bend with the body. The place where it is held moves, and it keeps its form around that."""
        at = m["p"][np.linalg.norm(m["p"]-own.get("body_"+rows[n]["bone"],m)["p"].mean(0),axis=1).argmin()]; p = move.points(chain,at)[0]+(m["p"]-at)*move.scale(chain); return {**m,"p":p,"n":mesh.facing(p,m["f"])}
    def worn(n, m, chain):
        """It keeps the room it had on its own body, up to the gap of its cloth. On the same body nothing moves."""
        q = rows[n]; size = q["spacing"]; first = move.points(chain,m["p"]); inner = below(n); around = {*q["around"]}
        for at,shift in [went[k] for k in (q["host"],q["grows"]) if k in went][:1]: first = first+shift[cKDTree(at).query(first,k=8)[1]].mean(1) # What is fixed to a garment goes along with it.
        out_ = {**m,"p":first,"n":mesh.facing(first,m["f"])}; went[n] = first,np.zeros(first.shape)
        if not around: return out_
        others = [k for k,p in b["parts"].items() if p["unit"] in keep and p["shape"]!="separate" and around&{*p["around"]}]; main = [k for k in inner if k in around and rows[k]["host"] is None and rows[k]["shape"]!="attached"]
        # A place that lay inside an ornament or a neighbour was not outside of everything. It still has to stay outside of what the garment goes around.
        for things in (inner,main):
            had = mesh.Under([own[k] for k in [*(k for k in skin(a) if k in around),*things]])(m["p"])[0]
            out_,shift,rest = mesh.over(out_,had,mesh.Under([got[k] for k in [*(k for k in skin(b) if k in around),*map(new,things),*others]]),max(q["gap"],size),move.scale(chain),size); went[n] = first,went[n][1]+shift; left[n] = max(rest,left.get(n,rest))
        return out_
    for n in sorted(mine,key=lambda n:(rows[n]["layer"],n)):
        q = k = rows[n]
        for _ in rows: k = rows.get(k["host"],k) # What is fixed to another part goes where that part goes, whichever limb is nearest to it.
        got[new(n)] = mesh.refine(dict(separate=held).get(q["shape"],worn)(n,own[n],move.chain(k["bone"])),q["spacing"])
        parts[new(n)] = {**q,"unit":new(q["unit"]),"layer":q["layer"]+top,"around":[names.get(k,k) for k in q["around"] if names.get(k,k) in known],"host":there(names.get(q["host"],q["host"]),known),"origin":"estimated"}
    d = out/"placed"; d.mkdir(parents=True); save_surfaces(out,got)
    save(d/"placement.json",dict(floor=b["floor"],parts=parts,fitted=dict(source=source.name,wearer=wearer.name,units=sorted(units),keep=sorted(keep)),problems=[f"{new(n)}: something below still comes out by {q:.1f} px" for n,q in left.items() if q>rows[n]["spacing"]/2]))
