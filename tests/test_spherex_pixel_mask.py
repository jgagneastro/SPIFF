import numpy as np

from spiff.spherex_pixel_mask import isolated_negative_mask


def test_isolated_negative_requires_both_noise_estimates_and_valid_neighbors():
    image = np.ones((15, 15))
    variance = np.full_like(image, 0.01)
    image[6, 8] = -32.7
    image[2, 1] = -2.0
    variance[2, 1] = 1.0  # This one is only three sigma.
    image[10, 10:12] = -2.0  # Coherent structure is not an isolated defect.
    image[6, 12] = 200  # An unresolved positive source is never a negative spike.
    result = isolated_negative_mask(image, variance)
    assert np.array_equal(np.argwhere(result), [[6, 8]])
    # The per-pixel variance can also underestimate the actual background scatter.
    background = np.arange(225, dtype=float).reshape(15, 15)
    background[6, 8] = -32.7
    assert not isolated_negative_mask(background, variance).any()
    bad = np.zeros_like(image, dtype=bool)
    bad[5:8, 7:10] = True
    bad[6, 8] = False
    assert not isolated_negative_mask(image, variance, bad).any()


def test_low_flux_and_psf_injections_remain_unbiased():
    rng = np.random.default_rng(42)
    y, x = np.indices((15, 15), dtype=float)
    variance = np.ones_like(x)
    for flux in (0, 5, 500):
        for _ in range(20):
            dx, dy = rng.uniform(-0.5, 0.5, 2)
            psf = np.exp(-((x - 7 - dx)**2 + (y - 7 - dy)**2) / (2 * 0.6**2))
            image = rng.normal(size=x.shape) + flux * psf
            assert not isolated_negative_mask(image, variance).any()
            image[7, 6] = -100.0
            mask = isolated_negative_mask(image, variance)
            assert np.array_equal(np.argwhere(mask), [[7, 6]])


def test_missing_variance_and_sparse_cutouts_are_safe():
    image = np.tile(np.arange(9, dtype=float), (9, 1))
    image[2, 2] = -200
    assert isolated_negative_mask(image)[2, 2]
    assert not isolated_negative_mask(image[:2, :2]).any()
    assert not isolated_negative_mask(np.full_like(image, np.nan)).any()
