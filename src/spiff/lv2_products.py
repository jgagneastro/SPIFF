"""Shared Level-2 row and completion-manifest contract."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

try:
    from .artifact_io import atomic_write_json, json_dumps, product_record
    from .provenance import (
        OUTPUT_SCHEMA_NAME,
        OUTPUT_SCHEMA_VERSION,
        SPHEREX_PIPELINE_VERSION,
        canonical_version_list,
    )
except ImportError:
    from artifact_io import atomic_write_json, json_dumps, product_record
    from spiff_provenance import (
        OUTPUT_SCHEMA_NAME,
        OUTPUT_SCHEMA_VERSION,
        SPHEREX_PIPELINE_VERSION,
        canonical_version_list,
    )


LV2_CONTRACT_FIELDS = [
    "output_schema_name",
    "output_schema_version",
    "run_id",
    "pipeline_name",
    "pipeline_version",
    "spherex_ssdc_pipeline_version",
    "spherex_l2_product_version",
    "spherex_psf_calibration_reference",
]


def new_run_id() -> str:
    return uuid.uuid4().hex


def prepare_lv2_row(row: Mapping[str, Any], *, run_id: str) -> dict[str, Any]:
    prepared = dict(row)
    prepared["output_schema_name"] = OUTPUT_SCHEMA_NAME
    prepared["output_schema_version"] = OUTPUT_SCHEMA_VERSION
    prepared["run_id"] = str(run_id)
    prepared["pipeline_name"] = "spiff-lv2"
    prepared["pipeline_version"] = SPHEREX_PIPELINE_VERSION
    prepared.setdefault("spherex_ssdc_pipeline_version", None)
    prepared.setdefault("spherex_l2_product_version", None)
    prepared.setdefault("spherex_psf_calibration_reference", None)
    return prepared


def write_row_jsonl(handle: Any, row: Mapping[str, Any]) -> str:
    payload = json_dumps(row)
    handle.write(payload + "\n")
    handle.flush()
    return payload


def source_versions_from_frame(frame: pd.DataFrame) -> dict[str, list[str]]:
    def values(column: str):
        return frame[column] if column in frame.columns else []

    return {
        "spherex_ssdc_pipeline_versions": canonical_version_list(
            values("spherex_ssdc_pipeline_version")
        ),
        "spherex_l2_product_versions": canonical_version_list(
            values("spherex_l2_product_version")
        ),
        "spherex_psf_calibration_references": canonical_version_list(
            values("spherex_psf_calibration_reference")
        ),
    }


def write_lv2_manifest(
    manifest_path: str | Path,
    *,
    status: str,
    run_id: str,
    frame: pd.DataFrame,
    products: Mapping[str, tuple[str | Path, int | None] | None],
) -> Path:
    if status not in {"complete", "partial", "failed"}:
        raise ValueError(f"Invalid Level-2 completion status: {status}")
    product_records = {
        name: (None if value is None else product_record(value[0], rows=value[1]))
        for name, value in products.items()
    }
    manifest = {
        "schema_name": OUTPUT_SCHEMA_NAME,
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": status,
        "run_id": str(run_id),
        "pipeline": {"name": "spiff-lv2", "version": SPHEREX_PIPELINE_VERSION},
        "source_provenance": source_versions_from_frame(frame),
        "summary": {"rows": int(len(frame))},
        "products": product_records,
    }
    return atomic_write_json(manifest_path, manifest)
