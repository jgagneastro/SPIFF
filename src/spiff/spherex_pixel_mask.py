"""Native-detector vetoes shared by SPHEREx aperture and PSF photometry."""

import numpy as np


def isolated_negative_mask(image, variance=None, bad=None):
    """Find extreme low detector samples, even if a source flag is present.

    Require a deficit of at least ten sigma against both the robust cutout
    background and the local neighborhood. Use the larger of the measured
    scatter and reported pixel noise. This is deliberately one-sided: an
    undersampled source can put almost all its light in a single pixel.
    No flux in any other wavelength channel enters this decision.
    """
    image = np.asarray(image, dtype=float)
    valid = np.isfinite(image)
    if bad is not None:
        valid &= ~np.asarray(bad, dtype=bool)
    if variance is not None:
        variance = np.asarray(variance, dtype=float)
        valid &= np.isfinite(variance) & (variance > 0)
    result = np.zeros_like(valid)
    sample = image[valid]
    if sample.size < 9:
        return result
    sky = np.median(sample)
    scatter = 1.4826 * np.median(np.abs(sample - sky))
    if variance is None and scatter == 0:
        return result
    threshold = np.full_like(image, 10 * scatter)
    if variance is not None:
        threshold[valid] = np.maximum(threshold[valid], 10 * np.sqrt(variance[valid]))
    candidates = valid & (image < sky - threshold)
    for y, x in zip(*np.nonzero(candidates)):
        region = np.s_[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        # Require three independent neighbors, and leave coherent low patches alone.
        neighbors = image[region][valid[region] & ~candidates[region]]
        if neighbors.size >= 3 and candidates[region].sum() == 1:
            result[y, x] = np.median(neighbors) - image[y, x] > threshold[y, x]
    return result
