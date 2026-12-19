"""Image-space color helpers for layered Gaussian models."""
import numpy as np
from scipy.ndimage import map_coordinates


def rgb(s):
    return np.array(list(bytes.fromhex(s.lstrip('#'))),float)

def sample(image,x,y):
    if image is None:
        raise ValueError('Texture requested without a front image')
    return np.stack([map_coordinates(ch,[y,x],order=1,mode='nearest') for ch in image.transpose(2,0,1)],1)


def prepare_texture(image, white_threshold=None):
    """Extend nearest foreground RGB under alpha before interpolation."""
    from scipy.ndimage import binary_propagation, distance_transform_edt
    rgba = np.array(image, dtype=np.uint8, copy=True)
    alpha = rgba[:, :, 3]
    if white_threshold is not None:
        if not isinstance(white_threshold, int) or not 1 <= white_threshold <= 255:
            raise ValueError("white_threshold must be 1..255")
        white = (rgba[:, :, :3].min(2) >= white_threshold) | (alpha == 0)
        border = np.zeros_like(white)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        alpha[binary_propagation(border & white, mask=white)] = 0
    if not alpha.any():
        raise ValueError("Empty texture: check alpha or white_threshold")
    missing = alpha == 0
    if missing.any():
        indices = distance_transform_edt(missing, return_distances=False, return_indices=True)
        rgba[missing, :3] = rgba[tuple(indices[:, missing])][:, :3]
    return rgba
