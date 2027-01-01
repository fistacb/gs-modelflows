"""The rim of a plate that stands out all around: one closed curve that runs along the lines that the views draw of it.

A place of the rim is given by its angle t: x = cx+hx*cos(t), and z runs from the widest place to the front for sin(t)>0 and to the back for sin(t)<0.
So it has a near half and a far one. In front the one is the upper line of the plate and the other its lower line. Which is which follows from the side view: the half whose end lies higher there is the upper line."""
from __future__ import annotations
import numpy as np
import geometry.form as form

from common.solid import fill_gaps


def baseline(at, sides, tip, middle, width):
    """Tilted ellipse through both lateral ends and one depth tip."""
    u = np.clip((at-middle)/(width/2),-1.,1.)
    base = sides[0]+(sides[1]-sides[0])*(u+1)/2
    if np.isfinite(tip): base = base+(tip-(sides[0]+sides[1])/2)*np.sqrt(np.maximum(1.-u*u,0.))
    return base


def half(at, seen, sides, tip, middle):
    """The height of one half of the rim at the places at, which are its left end, then the middle of every column, then its right end. seen: per view, the first one first, the places of its columns and the height of the line there, nothing (nan) where that is no edge of the plate.
    A column that the first view does not tell is that of the next. What none of them tells is joined smoothly as a residual from the tilted 3D ellipse through the left end, right end, and side-view tip."""
    y = np.full(len(at),np.nan)
    for x,line in seen: own = np.full(len(at),np.nan); own[np.clip(np.rint(x-at[1]).astype(int)+1,0,len(at)-1)] = line; y = np.where(np.isnan(y),own,y)
    y[[0,-1]] = sides
    base = baseline(at,sides,tip,middle,max(float(at[-1]-at[0]),np.finfo(float).tiny))
    r = y-base; return base+fill_gaps(at,r,np.isfinite(r),[(middle,0.) for q in [tip] if np.isfinite(q) and np.isnan(np.interp(middle,at,y))])


def heights(plan, seen, sides, tips, line, count):
    """The rim as places all around, evenly by their angle: first the near half from the right end to the left one, then the far half back. count: how many, an even number.
    plan: see place. seen: per view that looks from in front or from behind, the places of its columns, the upper line and the lower line. sides: the heights of the left and the right end. tips: those of the foremost and the hindmost place, nan where no side view shows them. Then the near half is the lower line. line: the width of a drawn line, over which the curve is smoothed."""
    cx,hx = plan[:2]; at = np.r_[cx-hx,np.arange(int(np.rint(2*hx)))+.5+cx-hx,cx+hx]; t = np.arange(count)*2*np.pi/count; x,z = form.rim_place(t,plan); near = 1-int(tips[0]<tips[1]) # Heights are counted downward.
    y = np.hstack([np.interp(q,at,half(at,[(k[0],k[1+which]) for k in order],sides,tip,cx)) for q,which,tip,order in ((x[:count//2],near,tips[0],seen),(x[count//2:],1-near,tips[1],seen[::-1]))])
    return y


def closed(plan, seen, sides, tips, line, count):
    """The inferred heights on the finished ellipse."""
    return form.rim_curve(plan,heights(plan,seen,sides,tips,line,count),line)
