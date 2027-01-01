"""The color of a part, from values. What the views show of it is in solid.Views.

A color is a dict of numbers, names and tables. by: which of the ways below gives it.
"""
import numpy as np
from scipy import ndimage as nd

import geometry.form as form
import common.solid as solid


def same(q, view, p):
    """A place has the color of its own row."""
    return p[:,1]


def hem(q, view, p):
    """Every view draws the hem at its own height. A color is read at the same share of the way down to it.
    form: see form.line_at. ends: the line the part ends at in every view. deep: how far its section goes to the front and back at every height."""
    f = q["form"]; ys = f["ys"]; i = solid.ALONG[view]; c = np.interp(p[:,1],ys,{0:f["cx"],2:f["cz"]}[i]); far = np.maximum(np.interp(p[:,1],ys,{0:f["half"],2:q["deep"]}[i])-f["blur"],0); u = c+np.clip(p[:,i]-c,-far,far)
    low = form.line_at(f,"end",p); return p[:,1]+np.clip((p[:,1]-ys[0])/np.maximum(low-ys[0],1.),0,1)*(np.interp(u,*q["ends"][view])-low) # Shifted, not stretched, so a trim keeps its width.


def turned(q, view, p):
    """The side view shows a hand at other heights than the front view. at: the first row and the height of it in front, and the same at the side."""
    y0,high,y1,high_ = q["at"]; y = p[:,1]; return dict(front=y,back=y,side=y1+(y-.5-y0)/max(high,1)*high_+.5)[view]


ROWS = dict(same=same,hem=hem,turned=turned) # The row of a view that shows a place.


def paint(q, sheet, line, p, n):
    """As the views show it, see solid.paint."""
    row = q["row"]; return solid.paint(sheet,q["name"],p,n,line,q["views"],own=q["own"],row=lambda view,k: ROWS[row["by"]](row,view,k))


def face(q, sheet, line, p, n):
    """Drawn for the front view. What turns away from it has the usual color of skin."""
    x,y = sheet.place("front",p); f = np.clip(n[:,2:]/.3,0,1)
    return np.stack([nd.map_coordinates(q["picture"][...,k],[y-.5,x-.5],order=1,mode="nearest") for k in range(3)],-1)*f+q["skin"]*(1-f)


def skin(q, sheet, line, p, n):
    """One color all over."""
    return np.tile(q["skin"],(len(p),1))


def bare(q, sheet, line, p, n):
    """Skin has the color it is drawn with where it shows, and the most usual color of the face elsewhere. drawn: the skin that is drawn on the same limb."""
    usual = np.tile(np.r_[0.,0.,q["skin"]],(1,len(p),1))
    got = np.concatenate([usual,solid.looks(sheet,q["drawn"],p,n,line)]); best = got[got[...,0].argmax(0),np.arange(len(p))]; sure = best[:,1:2]; return sure*best[:,2:]+(1-sure)*q["skin"]


def mirror(q, sheet, line, p, n):
    """The color of a part, for its mirror image: what lay at x lies at across-x there."""
    return color(q["of"],sheet,line,p*[-1,1,1]+[q["across"],0,0],n*[-1,1,1])


KINDS = dict(paint=paint,face=face,skin=skin,bare=bare,mirror=mirror)


def color(q, sheet, line, p, n):
    """The color of places p with these directions n. sheet: solid.Views. line: how wide a drawn line is."""
    return KINDS[q["by"]](q,sheet,line,p,n)
