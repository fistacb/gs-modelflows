"""Interpolate measured strips in view coordinates."""
import numpy as np
from common.solid import smooth


class Strips:
    def strips(self, view, name, ys):
        """The strips of a shape and its bands in a view: (first row, last row, one side, other side), the sides given for all rows. An edge that something hides goes on as it was last seen."""
        q = self.told("strips",view,name); out = []
        for i in np.unique(q[:,0]):
            k = q[q[:,0]==i]; both = []
            for at,real,under,sign in ((*k[:,2:5].T,1),(*k[:,5:8].T,-1)):
                known = real>0; known |= not known.any(); e = at+sign*self.gap*(under>0) # Under a band the shape ends just below the surface of the band.
                both.append(smooth(np.interp(ys,k[known,1],self.sheet.across(view,e)[known]),1.))
            both = np.array(both); out.append((int(k[0,1]),int(k[-1,1]),both.min(0),both.max(0)))
        return out
