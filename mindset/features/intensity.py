"""Image-level inputs besides the SSC bank: windowed HU intensities (context for the descriptor network, which the
contrast-normalised bank cannot provide) and the lung fill used for thoracic CT."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HU_WINDOWS = [(-1000., 1500.), (-160., 240.), (80., 400.)]           # body, soft tissue, contrast / vessels


def intensity_channels(hu, pool=2):
    """(1, 1, X, Y, Z) HU at full resolution -> (1, 3, ...) windowed intensities on the feature grid"""
    x = torch.cat([(hu.clamp(lo, hi) - lo) / (hi - lo) for lo, hi in HU_WINDOWS], 1)
    return F.avg_pool3d(x, pool)


def lung_fill(img, mask):
    """ConvexAdam's masking (convex_adam_MIND, use_mask): the mask is eroded by one voxel (replicate-padded 3^3 mean
    > 0.9) and every voxel outside it takes the intensity of its nearest in-mask voxel (EDT indices at half
    resolution, trilinearly upsampled); inside, the original intensity is kept. Descriptors computed on the filled
    image see no lung / chest-wall edge, so sliding at the pleura does not pull the lung surface along.
    img (X, Y, Z) float32 numpy, mask (X, Y, Z) bool -> filled image"""
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    m = (F.avg_pool3d(F.pad(m, [1] * 6, mode='replicate'), 3, 1) > .9)[0, 0].numpy()
    _, idx = ndimage.distance_transform_edt(~m[::2, ::2, ::2], return_indices=True)
    half = img[::2, ::2, ::2][idx[0], idx[1], idx[2]]
    up = F.interpolate(torch.from_numpy(np.ascontiguousarray(half))[None, None], scale_factor=2, mode='trilinear')[0, 0].numpy()
    out = np.zeros_like(img)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(img.shape, up.shape))
    out[sl] = up[sl]
    if any(a > b for a, b in zip(img.shape, up.shape)):              # odd sizes: edge-pad the upsampled image
        out = np.pad(up, [(0, max(0, a - b)) for a, b in zip(img.shape, up.shape)], mode='edge')[:img.shape[0], :img.shape[1], :img.shape[2]]
    out[m] = img[m]
    return out.astype(np.float32)
