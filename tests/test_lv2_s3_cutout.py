import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from spiff import lv2, single_fit


def _sample_hdul(nx=80, ny=64):
    primary = fits.PrimaryHDU()
    detector_hdus = [
        fits.ImageHDU(np.zeros((ny, nx), dtype=np.float32), name="IMAGE"),
        fits.ImageHDU(np.zeros((ny, nx), dtype=np.int32), name="FLAGS"),
        fits.ImageHDU(np.ones((ny, nx), dtype=np.float32), name="VARIANCE"),
        fits.ImageHDU(np.zeros((ny, nx), dtype=np.float32), name="ZODI"),
    ]
    detector_hdus[0].header["CRPIX1"] = 40.5
    detector_hdus[0].header["CRPIX2"] = 32.5
    psf = fits.ImageHDU(np.ones((3, 7, 7), dtype=np.float32), name="PSF")
    columns = [
        fits.Column(name="X", format="1J", array=[[1]]),
        fits.Column(name="Y", format="1J", array=[[1]]),
        fits.Column(name="VALUES", format="2E", array=[[1.0, 2.0]]),
    ]
    wave = fits.BinTableHDU.from_columns(columns, name="WCS-WAVE")
    return fits.HDUList([primary, *detector_hdus, psf, wave])


def test_lv2_defaults_to_20_pixel_s3_cutouts():
    args = lv2.build_parser().parse_args(
        [
            "--ra", "10",
            "--dec", "20",
            "--reference-crd-epoch-yr", "2016",
            "--reference-pmra-masyr", "0",
            "--reference-pmdec-masyr", "0",
        ]
    )

    assert args.downloader == "s3"
    assert args.s3_cutout is True
    assert args.s3_cutout_size_px == lv2.DEFAULT_S3_CUTOUT_SIZE_PX == 20


def test_coerce_finite_float_accepts_numeric_strings_and_rejects_missing_values():
    assert lv2._coerce_finite_float("1.1033e-06") == 1.1033e-06
    assert lv2._coerce_finite_float(np.float64(1.6499e-06)) == 1.6499e-06
    assert np.isnan(lv2._coerce_finite_float("not available"))
    assert np.isnan(lv2._coerce_finite_float(pd.NA))
    assert np.isnan(lv2._coerce_finite_float(["1.0"]))


def test_sia_csv_extra_trailing_field_does_not_shift_wavelength_columns(monkeypatch):
    csv_text = (
        "obs_collection,access_url,em_min,em_max\n"
        "spherex_dr1,https://example.test/image.fits,1.1033e-06,1.6499e-06,extra\n"
    )

    def query(params):
        assert [value for key, value in params if key == "COLLECTION"] == [
            "spherex_dr1", "spherex_dr1_deep", "spherex_qr3", "spherex_qr3_deep",
        ]
        return csv_text

    monkeypatch.setattr(lv2, "_irsa_query_sia_csv_with_retries", query)

    result = lv2.query_obscore_sia2(10.0, 20.0)

    assert result.loc[0, "access_url"] == "https://example.test/image.fits"
    assert result.loc[0, "em_min"] == 1.1033e-06
    assert result.loc[0, "em_max"] == 1.6499e-06


def test_tap_collection_filter_preserves_deep_fields_and_excludes_qr2():
    rows = pd.DataFrame(
        [
            ("spherex_dr1_deep", "", "https://example.test/spherex/dr1/level2/image.fits"),
            ("exposure", "ivo://irsa.ipac/spherex_qr3_deep?2026W31_2D_0001_2/D4", ""),
            ("", "", "https://example.test/spherex/qr3/level2/image.fits"),
            ("spherex_qr2", "", ""),
        ],
        columns=["obs_collection", "obs_publisher_did", "access_url"],
    )
    result = lv2._filter_tap_collections(rows, lv2.DEFAULT_COLLECTIONS)
    assert result["obs_collection"].tolist() == ["spherex_dr1_deep", "spherex_qr3_deep", "spherex_qr3"]
    assert lv2._filter_tap_collections(rows, ["spherex_qr3"]).index.tolist() == [2]
    assert lv2._derive_obsidbp_from_row(rows.iloc[1]) == "2026W31_2D_0001_2D4"
    assert lv2._derive_obsidbp_from_row(
        {"obs_id": "2026W31_2D_0001_2", "energy_bandpassname": "SPHEREx-D4"}
    ) == "2026W31_2D_0001_2D4"


def test_cutout_crops_every_detector_plane_and_preserves_auxiliary_hdus(tmp_path):
    source_path = tmp_path / "source.fits"
    out_path = tmp_path / "cutout.fits"
    _sample_hdul().writeto(source_path)

    with fits.open(source_path) as hdul:
        bounds = lv2._write_fits_cutout(
            hdul,
            str(out_path),
            xpix=79,
            ypix=63,
        )

    assert bounds == (60, 80, 44, 64)
    with fits.open(out_path) as cutout:
        assert [cutout[idx].data.shape for idx in range(1, 5)] == [(20, 20)] * 4
        assert cutout[5].data.shape == (3, 7, 7)
        assert cutout[6].data["VALUES"][0].tolist() == [1.0, 2.0]
        assert cutout[1].header["SPXORX0"] == 60
        assert cutout[1].header["SPXORY0"] == 44
        assert cutout[1].header["SPXNX"] == 80
        assert cutout[1].header["SPXNY"] == 64
        assert cutout[1].header["CRPIX1"] == -19.5
        assert cutout[1].header["CRPIX2"] == -11.5


def test_dr1_epsf_cutout_recovers_native_pixel_flux(tmp_path):
    hdul = _sample_hdul()
    x, y, oversamp = 50, 40, 5
    axis = np.arange(-20, 21) / oversamp
    width = 0.8
    epsf = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2 * width**2))
    normalization = epsf.sum()
    epsf /= normalization
    hdul[5] = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="BINX", format="J", array=[0, 1]),
            fits.Column(name="BINY", format="J", array=[0, 0]),
            fits.Column(name="XCENTER", format="E", array=[10, x]),
            fits.Column(name="YCENTER", format="E", array=[10, y]),
            fits.Column(name="EPSF", format="1681D", dim="(41,41)", array=[epsf, epsf]),
        ],
        name="EPSF",
    )
    hdul[5].header.update(OVSMPX=oversamp, OVSMPY=oversamp)
    wave_grid = np.broadcast_to([1.25, 0.02], (1, 3, 3, 2))
    hdul[6] = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="X", format="3J", array=[[1, 40, 80]]),
            fits.Column(name="Y", format="3J", array=[[1, 32, 64]]),
            fits.Column(name="VALUES", format="18E", dim="(2,3,3)", array=wave_grid),
        ],
        name="WCS-WAVE",
    )
    amplitude = 100.0
    yy, xx = np.indices(hdul[1].data.shape)
    radius_squared = (xx - x - 0.2) ** 2 + (yy - y + 0.2) ** 2
    hdul[1].data[:] = 10 + amplitude * np.exp(-radius_squared / (2 * width**2)) / normalization
    hdul[3].data.fill(0.02)
    pixel_scale = 6.15
    hdul[1].header.update(
        CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=10.0, CRVAL2=20.0,
        CRPIX1=x + 1, CRPIX2=y + 1, CDELT1=-pixel_scale / 3600, CDELT2=pixel_scale / 3600,
    )
    hdul[1].header["HIERARCH OMEGA_MEDIAN"] = pixel_scale**2
    source_path = tmp_path / "epsf-image.fits"
    hdul.writeto(source_path)
    path = tmp_path / "epsf-cutout.fits"
    with fits.open(source_path) as source:
        lv2._write_fits_cutout(source, str(path), xpix=x, ypix=y)

    result = single_fit.analyze_file(str(path), 10.0, 20.0, debug=False, show_figs=False, use_ultranest=False)

    omega_sr = (pixel_scale * np.pi / (180 * 3600)) ** 2
    assert result["psf_index"] == 1
    assert result["psf_scipy_flux_uJy"] == pytest.approx(amplitude * omega_sr * 1e12 / oversamp**2, rel=1e-3)
    assert np.isfinite(result["psf_scipy_flux_uJy_err"])
    assert result["psf_scipy_wv_um"] == pytest.approx(1.25)
