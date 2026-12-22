"""Surface details in source-pixel and local garment coordinates."""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion


def bytes_to_rgb(code):
    r,g,b = bytes.fromhex(code)
    return r,g,b


def relief(front, rule):
    mask = front["mask"]
    y,x = np.nonzero(mask)
    width = np.ptp(x)+1
    u = 2*(x-(x.min()+x.max())*.5)/width
    v = y/len(mask)
    depth = width*float(rule["depth_ratio"])
    if not 0<depth<=width:
        raise ValueError("Check relief depth")
    rgb = front["rgb"][y,x]
    edge = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1][y,x]
    border = (mask & ~binary_erosion(mask))[y,x]
    kind = rule["construction"]
    if kind=="gusset":
        # Rounded front and back boards, piping, perimeter stitching and side wall.
        seam = np.exp(-((edge-2.2)/.82)**2)
        cap = np.clip((v-.08)*20,.14,1)
        high = depth*(.43+.11*np.tanh(edge/5)+.045*seam)*cap
        low = -depth*(.38+.08*np.tanh(edge/6))*cap
        side = border
        light = 1-.11*np.exp(-edge/2)+.05*seam-.035*u
    elif kind=="loop":
        end = float(rule["loop_end"])
        if not .05<end<.95:
            raise ValueError("loop_end must separate loops and tails")
        # Join upper and return bands at the outer bend, leave open edges.
        wing = v<end
        knot = (abs(u)<.15)&(v<end*.72)
        r = np.clip((abs(u)-.12)/.89,0,1)
        arch = np.sqrt(np.maximum(0,4*r*(1-r)))
        phase = 2*np.pi*(v/end+.08*u)
        crease = np.cos(phase*1.6)*np.exp(-r*3)
        tail = -.05+.065*np.sin(10*v+u*2)
        high = depth*np.where(knot,.72-.13*(u/.15)**2,
            np.where(wing,.10+.49*arch+.14*crease,tail))
        low = depth*np.where(knot,-.12,np.where(wing,.01-.33*arch,tail-.075))
        fold = (v>=end-.035)&(v<=end+.035)&(abs(u)<.21)
        low[fold] = np.minimum(low[fold],depth*(tail[fold]-.075))
        high[fold] = np.maximum(high[fold],depth*.12)
        high = np.maximum(high,low+.7)
        side = (border & ((abs(u)>.83)|(~wing)|knot)) | (fold & border)
        # Curve the exposed lower edge into the return without a solid crossbar.
        curl = np.clip((v-end+.13)/.13,0,1)*wing*(~knot)
        high -= .36*curl*(high-low)
        light = 1+.08*np.where(wing,crease-.48*np.cos(phase),np.sin(13*v+u))-.035*u
    else:
        raise ValueError("Unknown relief construction")
    pts = [np.c_[x,y,high],np.c_[x,y,low]]
    colors = [rgb*light[:,None],rgb*.72]
    # Keep the outline ink on the face. The wall has its own material.
    wall = np.median(rgb,axis=0) if "edge_color" not in rule else np.array(bytes_to_rgb(rule["edge_color"]))
    for t in np.linspace(.02,.98,max(3,int(depth*1.4))):
        z = low+(high-low)*t
        pts.append(np.c_[x[side],y[side],z[side]])
        colors.append(np.broadcast_to(wall,(int(side.sum()),3))*(.62+.23*t+.28*np.exp(-((t-.83)/.055)**2)+.16*np.exp(-((t-.15)/.05)**2)))
    return np.vstack(pts),np.clip(np.vstack(colors),0,255)


def fabric(color,tone,p,normal,waist,amount):
    if not 0<=amount<=1:
        raise ValueError("fabric_finish must be in [0,1]")
    x,y,z = (p/waist).T
    weave = np.sin(238*x+136*z)*np.cos(281*y+70*z)
    wash = np.sin(24*x+18*y)*np.sin(32*z-14*y)+.5*np.sin(48*x-31*z)
    light = normal@np.array([-.45,-.48,.75])
    shade = np.clip(.42-light,0,1)
    tone *= 1+amount*(.035*weave+.039*wash+.13*light-.038)
    color[:,0] *= 1-.07*amount*shade
    color[:,2] += .045*amount*shade


def link(source, dest, spec, frame, children=()):
    """Bend the last segment toward a measured socket, preserving its cross-section."""
    a,b = source[:,:3].astype(float),dest[:,:3]
    point = np.asarray(spec["socket"],float)
    if point.shape!=(3,) or not np.all((point>=0)&(point<=1)):
        raise ValueError("Normalized XYZ socket required")
    goal = b.min(0)+point*np.ptp(b,axis=0)
    socket = b[np.linalg.norm(b-goal,axis=1).argmin()]
    axis = int(spec.get("axis",2))
    f = float(spec.get("reach",.35))
    if not 0<f<=1 or axis not in (0,1,2) or np.ptp(a[:,axis])<=0:
        raise ValueError("Invalid link direction")
    if spec.get("end","min") not in ("min","max"):
        raise ValueError("Invalid link end")
    u = (a[:,axis]-a[:,axis].min())/np.ptp(a[:,axis])
    if spec.get("end","min")=="max":
        u = 1-u
    end = a[u<.04].mean(0)
    t = np.clip(1-u/f,0,1)
    source[:,:3] = a+(socket-end)*(t*t*(3-2*t))[:,None]
    for child in children:
        pos = (child[:,axis].mean()-a[:,axis].min())/np.ptp(a[:,axis])
        if spec.get("end","min")=="max":
            pos = 1-pos
        k = np.clip(1-pos/f,0,1)
        child[:,:3] += (socket-end)*(k*k*(3-2*k))
    error = np.linalg.norm(source[:,:3]-socket,axis=1).min()
    return dict(nearest=float(error*frame[2]),initial=float(np.linalg.norm(socket-end)*frame[2]))
