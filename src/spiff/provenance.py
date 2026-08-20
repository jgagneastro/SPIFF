"""Version and SPHEREx source-product provenance shared by pipeline entry points."""

from __future__ import annotations

import re
from typing import Iterable, Mapping


OUTPUT_SCHEMA_NAME = "spiff-spectrum-products"
OUTPUT_SCHEMA_VERSION = 1
SPHEREX_PIPELINE_VERSION = "spiff-2026.08.20-contract1"
SPIFFSTACKER_PIPELINE_VERSION = "spiffstacker-2026.08.20-contract1"


def _nonempty_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def spherex_l2_product_version(source: object) -> str | None:
    """Extract an L2 build label such as ``l2b-v21`` from a URL or path."""
    text = str(source or "")
    match = re.search(
        r"(?<![0-9A-Za-z])(l2[ab]-v[0-9A-Za-z.+]+)(?=[-_/]|$)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).lower() if match else None


def spherex_psf_calibration_reference(headers: Iterable[object]) -> str | None:
    """Return the ``average_psf`` calibration UUID recorded in FITS HISTORY."""
    for header in headers:
        if header is None:
            continue
        try:
            cards = header.cards
        except AttributeError:
            continue
        for card in cards:
            if str(card.keyword).upper() != "HISTORY":
                continue
            match = re.search(
                r"\[CALIB\]\s+average_psf\s+([^\s;]+)",
                str(card.value),
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1)
    return None


def spherex_fits_provenance(hdul: object, source: object = None) -> dict[str, str | None]:
    """Read SSDC software, L2 product, and PSF calibration identifiers."""
    try:
        primary_header = hdul[0].header
    except (IndexError, AttributeError, TypeError):
        primary_header = None
    try:
        headers = [hdu.header for hdu in hdul]
    except (AttributeError, TypeError):
        headers = [primary_header] if primary_header is not None else []
    ssdc_version = None
    if primary_header is not None:
        try:
            ssdc_version = _nonempty_text(primary_header.get("VERSION"))
        except AttributeError:
            pass
    return {
        "spherex_ssdc_pipeline_version": ssdc_version,
        "spherex_l2_product_version": spherex_l2_product_version(source),
        "spherex_psf_calibration_reference": spherex_psf_calibration_reference(headers),
    }


def canonical_version_list(values: Iterable[object]) -> list[str]:
    """Return sorted, unique, non-empty version/reference strings."""
    return sorted({text for value in values if (text := _nonempty_text(value)) is not None})


def manifest_source_versions(manifest: Mapping[str, object]) -> dict[str, list[str]]:
    """Aggregate per-exposure provenance from a SPIFFStacker manifest."""
    raw_exposures = manifest.get("exposures", []) if isinstance(manifest, Mapping) else []
    exposures = raw_exposures if isinstance(raw_exposures, list) else []
    return {
        "spherex_ssdc_pipeline_versions": canonical_version_list(
            item.get("spherex_ssdc_pipeline_version") for item in exposures if isinstance(item, Mapping)
        ),
        "spherex_l2_product_versions": canonical_version_list(
            item.get("spherex_l2_product_version") for item in exposures if isinstance(item, Mapping)
        ),
        "spherex_psf_calibration_references": canonical_version_list(
            item.get("spherex_psf_calibration_reference") for item in exposures if isinstance(item, Mapping)
        ),
    }
