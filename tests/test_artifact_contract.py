import json
from pathlib import Path

import pandas as pd

from spiff.artifact_io import AtomicTextWriter, atomic_write_text, validate_product_record
from spiff.lv2_products import prepare_lv2_row, write_lv2_manifest
from spiff.provenance import OUTPUT_SCHEMA_NAME, OUTPUT_SCHEMA_VERSION, SPHEREX_PIPELINE_VERSION


def test_atomic_writer_preserves_previous_product_until_commit(tmp_path: Path) -> None:
    target = tmp_path / "results.jsonl"
    atomic_write_text(target, "old\n")
    writer = AtomicTextWriter(target)
    writer.write('{"new": true}\n')
    writer.flush()

    assert target.read_text(encoding="utf-8") == "old\n"
    writer.close()
    assert target.read_text(encoding="utf-8") == '{"new": true}\n'


def test_lv2_manifest_is_written_last_with_hashes_and_provenance(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    jsonl_path = tmp_path / "results.jsonl"
    csv_path.write_text("pipeline_version,spherex_ssdc_pipeline_version\nversion-a,ssdc-a\n", encoding="utf-8")
    jsonl_path.write_text('{"row": 1}\n', encoding="utf-8")
    frame = pd.DataFrame(
        {
            "spherex_ssdc_pipeline_version": ["ssdc-a"],
            "spherex_l2_product_version": ["l2b-v1"],
            "spherex_psf_calibration_reference": ["psf-a"],
        }
    )
    manifest_path = tmp_path / "manifest.json"

    write_lv2_manifest(
        manifest_path,
        status="complete",
        run_id="run-1",
        frame=frame,
        products={"results_csv": (csv_path, 1), "results_jsonl": (jsonl_path, 1)},
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_name"] == OUTPUT_SCHEMA_NAME
    assert manifest["schema_version"] == OUTPUT_SCHEMA_VERSION
    assert manifest["pipeline"]["version"] == SPHEREX_PIPELINE_VERSION
    assert manifest["source_provenance"]["spherex_ssdc_pipeline_versions"] == ["ssdc-a"]
    assert validate_product_record(manifest["products"]["results_csv"]) == csv_path


def test_prepare_lv2_row_requires_shared_contract_fields() -> None:
    row = prepare_lv2_row({"obsid": "x"}, run_id="run-1")

    assert row["output_schema_name"] == OUTPUT_SCHEMA_NAME
    assert row["output_schema_version"] == OUTPUT_SCHEMA_VERSION
    assert row["pipeline_version"] == SPHEREX_PIPELINE_VERSION
    assert row["spherex_ssdc_pipeline_version"] is None
