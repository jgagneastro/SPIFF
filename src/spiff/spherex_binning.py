"""Shared SPHEREx binning helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:  # Package import in public SPIFF.
    from .artifact_io import atomic_write_dataframe
    from .spectrum_contract import normalize_spiff_result_rows
except ImportError:  # Script import in the development pipeline.
    from artifact_io import atomic_write_dataframe
    from spectrum_contract import normalize_spiff_result_rows


SPEED_OF_LIGHT = 299792458.0
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_BINS_PATH = MODULE_DIR / "data" / "spherex_bins.csv"
if not DEFAULT_BINS_PATH.exists():
    DEFAULT_BINS_PATH = MODULE_DIR / "tables" / "pcat_spherex_bins_bandpasses_fulltable.csv"


def load_spherex_bins() -> pd.DataFrame:
    bins = pd.read_csv(DEFAULT_BINS_PATH)
    if bins.empty:
        raise ValueError("No local SPHEREx bin rows found.")
    bins = bins.rename(
        columns={
            "index": "id",
            "wavelength_center_um": "wavelength_um",
            "wavelength_width_um": "wavelength_wid_um",
        }
    )
    bins["id"] = pd.to_numeric(bins["id"], errors="coerce").astype(int)
    bins["wavelength_um"] = pd.to_numeric(bins["wavelength_um"], errors="coerce")
    if "wavelength_wid_um" in bins.columns:
        bins["wavelength_wid_um"] = pd.to_numeric(bins["wavelength_wid_um"], errors="coerce")
    bins = bins.dropna(subset=["wavelength_um"]).sort_values("wavelength_um", kind="stable").reset_index(drop=True)
    if bins.empty:
        raise ValueError("No valid local SPHEREx bin wavelengths found.")
    return bins


def nearest_bin_indices(bin_centers_um: np.ndarray, wavelengths_um: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(bin_centers_um, wavelengths_um)
    idx = np.clip(idx, 1, len(bin_centers_um) - 1)
    left = idx - 1
    right = idx
    dist_left = np.abs(bin_centers_um[left] - wavelengths_um)
    dist_right = np.abs(bin_centers_um[right] - wavelengths_um)
    return np.where(dist_right < dist_left, right, left)


def _to_flambda_from_ujy(wavelength_um: np.ndarray, flux_ujy: np.ndarray) -> np.ndarray:
    wavelength_m = wavelength_um * 1e-6
    flux_jy = flux_ujy * 1e-6
    return flux_jy * 1e-32 * SPEED_OF_LIGHT / np.square(wavelength_m) * 1e-10


def _resolve_input_columns(frame: pd.DataFrame) -> tuple[str, str, str, str | None, str | None]:
    """Compatibility helper returning the normalized contract columns."""
    normalize_spiff_result_rows(frame)
    n_pix_col = "n_pix_used_in_fit" if "n_pix_used_in_fit" in frame.columns else None
    return "wavelength_um", "flux_ujy", "flux_err_ujy", "snr", n_pix_col


def build_binned_spherex_spectrum(
    frame: pd.DataFrame,
    *,
    min_snr: float = 0.1,
    min_n_pix_used_in_fit: int = 3,
    include_ignored: bool = False,
) -> pd.DataFrame:
    """Bin normalized rows with nearest-bin inverse-variance weighting."""
    work = normalize_spiff_result_rows(frame)
    keep = work["fit_method_used"].notna().to_numpy(copy=True)
    if not include_ignored:
        keep &= work["ignored"].to_numpy(dtype=int) == 0
    if "n_pix_used_in_fit" in work.columns:
        keep &= np.isfinite(work["n_pix_used_in_fit"].to_numpy(dtype=float))
        keep &= work["n_pix_used_in_fit"].to_numpy(dtype=float) >= float(min_n_pix_used_in_fit)
    if "snr" in work.columns:
        keep &= np.isfinite(work["snr"].to_numpy(dtype=float))
        keep &= work["snr"].to_numpy(dtype=float) >= float(min_snr)
    work = work.loc[keep].copy()
    if work.empty:
        raise ValueError("No valid non-ignored SPIFF-like rows remain after filtering.")

    bins = load_spherex_bins()
    bin_centers = bins["wavelength_um"].to_numpy(dtype=float)
    if len(bin_centers) < 2:
        raise ValueError("Need at least two local SPHEREx bins.")

    work["bin_idx"] = nearest_bin_indices(bin_centers, work["wavelength_um"].to_numpy(dtype=float))
    work["weight"] = 1.0 / np.square(work["flux_err_ujy"].to_numpy(dtype=float))
    work["flux_over_var"] = work["flux_ujy"].to_numpy(dtype=float) * work["weight"].to_numpy(dtype=float)
    grouped = (
        work.groupby("bin_idx", sort=True, as_index=False)
        .agg(
            sum_w=("weight", "sum"),
            sum_fw=("flux_over_var", "sum"),
            n_points=("bin_idx", "size"),
            fit_methods_used=("fit_method_used", lambda values: ",".join(sorted(set(map(str, values))))),
        )
        .sort_values("bin_idx", kind="stable")
        .reset_index(drop=True)
    )
    grouped = grouped[grouped["sum_w"] > 0].copy()
    grouped["flux_ujy_weighted_mean"] = grouped["sum_fw"] / grouped["sum_w"]
    grouped["flux_ujy_weighted_sem"] = np.sqrt(1.0 / grouped["sum_w"])
    selected_bins = bins.iloc[grouped["bin_idx"].to_numpy(dtype=int)]
    grouped["bin_id"] = selected_bins["id"].to_numpy(dtype=int)
    grouped["bin_center_um"] = selected_bins["wavelength_um"].to_numpy(dtype=float)
    grouped["bin_width_um"] = (
        selected_bins["wavelength_wid_um"].to_numpy(dtype=float)
        if "wavelength_wid_um" in bins.columns
        else np.nan
    )
    grouped["wavelength_angstrom"] = grouped["bin_center_um"] * 1e4
    grouped["flux_flambda"] = _to_flambda_from_ujy(
        grouped["bin_center_um"].to_numpy(dtype=float),
        grouped["flux_ujy_weighted_mean"].to_numpy(dtype=float),
    )
    grouped["flux_flambda_unc"] = _to_flambda_from_ujy(
        grouped["bin_center_um"].to_numpy(dtype=float),
        grouped["flux_ujy_weighted_sem"].to_numpy(dtype=float),
    )
    grouped["ignored"] = 0
    return grouped[
        [
            "bin_id",
            "bin_center_um",
            "bin_width_um",
            "n_points",
            "fit_methods_used",
            "wavelength_angstrom",
            "flux_ujy_weighted_mean",
            "flux_ujy_weighted_sem",
            "flux_flambda",
            "flux_flambda_unc",
            "ignored",
        ]
    ].reset_index(drop=True)


def write_binned_spherex_spectrum_csv(frame: pd.DataFrame, output_csv: str | Path) -> str:
    out_path = Path(output_csv).expanduser().resolve()
    binned = build_binned_spherex_spectrum(frame)
    atomic_write_dataframe(binned, out_path, index=False)
    return str(out_path)
