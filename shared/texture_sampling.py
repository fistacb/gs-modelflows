"""Image-space color helpers for layered Gaussian models."""
import numpy as np
from scipy.ndimage import map_coordinates


def rgb(s):
    return np.array(list(bytes.fromhex(s.lstrip('#'))),float)

def sample(image,x,y):
    if image is None:
        raise ValueError('Texture requested without a front image')
    return np.stack([map_coordinates(ch,[y,x],order=1,mode='nearest') for ch in image.transpose(2,0,1)],1)
