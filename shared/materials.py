"""Deterministic local-space pigment patterns. Colors are sRGB."""
import numpy as np
from .texture_sampling import rgb


def pigment(p, material, rng):
    base = rgb(material["color"])/255
    if base.shape != (3,):
        raise ValueError("Use a six-digit RGB color")
    kind = material.get("kind", "solid")
    pitch = float(material.get("pitch", .035))
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch must be positive")
    x, y, z = (p / pitch).T
    a = np.arctan2(y, x)
    noise = rng.normal(size=len(p))
    if kind == "wood":
        u = x + .68*y + .12*np.sin(z*.97+x) + .04*np.sin(z*2.6)
        tone = .09*np.sin(6*u) + .04*np.sin(14*u) + .025*noise
        staves = material.get("staves", 0)
        if staves:
            if not isinstance(staves, int) or staves < 2:
                raise ValueError("staves must be an integer >= 2")
            phase = a*staves/(2*np.pi)
            tone += .12*np.sin(4*np.floor(phase))
            tone -= .56*np.exp(-((phase-np.round(phase))/.065)**2)
    elif kind == "paper":
        tone = .045*noise - .27*np.maximum(0,np.cos(z*2*np.pi))**4
    elif kind == "metal":
        tone = .045*noise + .06*np.cos(1.8*z+3*a)
    elif kind == "stone":
        tone = .1*noise + .09*np.sin(x+np.sin(z*2))*np.cos(1.5*y+z)
    elif kind == "solid":
        tone = np.zeros(len(p))
    else:
        raise ValueError(f"Unknown material: {kind}")
    return np.clip(base*(1+tone[:, None]), 0, 1)
