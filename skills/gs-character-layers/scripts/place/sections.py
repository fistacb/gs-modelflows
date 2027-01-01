"""Project preselected edges against the actual skull at placement time."""
import numpy as np


def reaches(sheet, views, name, ys, k):
    ys = np.asarray(ys,int)
    got = []
    for v in views:
        profile = sheet.edges.get(v,{}).get(name)
        if profile is None:
            continue
        indices = np.clip(ys+1,0,len(profile)+1)
        at,real,col = np.pad(profile[:,k],((1,1),(0,0)),constant_values=np.nan)[indices].T
        skull = sheet.skull.get(v,np.zeros((1,1),bool))
        inside = skull[np.clip(ys,0,len(skull)-1),
                       np.clip(np.nan_to_num(col).astype(int),0,skull.shape[1]-1)]
        got.append((np.where(np.isfinite(col)&~inside,at,real),at))
    real,at = np.array(got).reshape(-1,2,len(ys)).transpose(1,0,2); real,at = (np.r_[q,np.full((1,len(ys)),np.nan)] for q in (real,at))
    return real[np.isfinite(real).argmax(0),np.arange(len(ys))],(np.fmin,np.fmax)[k].reduce(at)
