"""Versioned normalization contract for SPIFF-like spectrum result tables."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd


RAW_RESULT_FAMILIES: Final = (
    (
        "ultranest",
        "psf_un_wv_um",
        "psf_un_flux_uJy",
        "psf_un_flux_uJy_err",
        "psf_un_snr",
    ),
    (
        "scipy",
        "psf_scipy_wv_um",
        "psf_scipy_flux_uJy",
        "psf_scipy_flux_uJy_err",
        "psf_scipy_snr",
    ),
    (
        "input",
        "wavelength_um",
        "flux_ujy",
        "flux_err_ujy",
        "snr",
    ),
)


def normalize_ignored(values: pd.Series, *, index: pd.Index) -> pd.Series:
    """Normalize nullable numeric/bool ignored values to a 0/1 integer series."""
    series = pd.Series(values, index=index)
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(int)
    numeric = pd.to_numeric(series, errors="coerce").fillna(0)
    return (numeric != 0).astype(int)


def normalize_spiff_result_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Coalesce valid fit results row-wise, preferring UltraNest over SciPy.

    A result is valid only when wavelength/flux/error are finite, wavelength is
    positive, and uncertainty is positive. The output records the family chosen
    for every row in ``fit_method_used`` and preserves ``ignored``.
    """
    columns = set(frame.columns)
    recognized = [family for family in RAW_RESULT_FAMILIES if set(family[1:4]).issubset(columns)]
    if not recognized:
        raise ValueError(
            "Spectrum requires an UltraNest, SciPy, or wavelength_um/flux_ujy/flux_err_ujy column family."
        )

    output = pd.DataFrame(index=frame.index)
    output["wavelength_um"] = np.nan
    output["flux_ujy"] = np.nan
    output["flux_err_ujy"] = np.nan
    output["snr"] = np.nan
    output["fit_method_used"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    unresolved = np.ones(len(frame), dtype=bool)

    for method, wavelength_col, flux_col, error_col, snr_col in recognized:
        wavelength = pd.to_numeric(frame[wavelength_col], errors="coerce").to_numpy(dtype=float)
        flux = pd.to_numeric(frame[flux_col], errors="coerce").to_numpy(dtype=float)
        error = pd.to_numeric(frame[error_col], errors="coerce").to_numpy(dtype=float)
        valid = unresolved & np.isfinite(wavelength) & np.isfinite(flux) & np.isfinite(error)
        valid &= (wavelength > 0) & (error > 0)
        if not np.any(valid):
            continue
        output.loc[valid, "wavelength_um"] = wavelength[valid]
        output.loc[valid, "flux_ujy"] = flux[valid]
        output.loc[valid, "flux_err_ujy"] = error[valid]
        if snr_col in columns:
            snr = pd.to_numeric(frame[snr_col], errors="coerce").to_numpy(dtype=float)
        elif method == "input" and "flux_snr" in columns:
            snr = pd.to_numeric(frame["flux_snr"], errors="coerce").to_numpy(dtype=float)
        else:
            snr = np.divide(flux, error, out=np.full(len(frame), np.nan), where=error > 0)
        output.loc[valid, "snr"] = snr[valid]
        output.loc[valid, "fit_method_used"] = method
        unresolved[valid] = False

    if "n_pix_used_in_fit" in columns:
        output["n_pix_used_in_fit"] = pd.to_numeric(frame["n_pix_used_in_fit"], errors="coerce")
    if "ignored" in columns:
        output["ignored"] = normalize_ignored(frame["ignored"], index=frame.index)
    else:
        output["ignored"] = 0
    return output
