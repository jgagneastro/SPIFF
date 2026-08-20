"""Atomic serializers and product-integrity helpers shared by SPIFF entry points."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


def to_jsonable(value: Any) -> Any:
    """Convert NumPy-like values and non-finite floats to strict JSON values."""
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return to_jsonable(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def json_dumps(value: Any, *, indent: int | None = None) -> str:
    """Serialize strict, portable JSON (NaN and Infinity become null)."""
    return json.dumps(
        to_jsonable(value),
        allow_nan=False,
        indent=indent,
        sort_keys=indent is not None,
    )


def _temporary_path(target: Path) -> tuple[int, Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    return descriptor, Path(raw_path)


class AtomicTextWriter:
    """Text handle whose close commits a durable same-directory replacement."""

    def __init__(self, path: str | Path, *, encoding: str = "utf-8") -> None:
        self.path = Path(path).expanduser().resolve()
        descriptor, self.temporary_path = _temporary_path(self.path)
        self._handle = os.fdopen(descriptor, "w", encoding=encoding, newline="")
        self._closed = False

    def write(self, text: str) -> int:
        return self._handle.write(text)

    def flush(self) -> None:
        self._handle.flush()

    def fileno(self) -> int:
        return self._handle.fileno()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
            os.replace(self.temporary_path, self.path)
        except BaseException:
            try:
                self._handle.close()
            finally:
                self.temporary_path.unlink(missing_ok=True)
            raise
        finally:
            self._closed = True

    def abort(self) -> None:
        if self._closed:
            return
        try:
            self._handle.close()
        finally:
            self.temporary_path.unlink(missing_ok=True)
            self._closed = True

    def __enter__(self) -> "AtomicTextWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def atomic_write_text(path: str | Path, text: str) -> Path:
    target = Path(path).expanduser().resolve()
    with AtomicTextWriter(target) as handle:
        handle.write(text)
    return target


def atomic_write_json(path: str | Path, value: Any) -> Path:
    return atomic_write_text(path, json_dumps(value, indent=2) + "\n")


def atomic_write_dataframe(frame: Any, path: str | Path, **to_csv_kwargs: Any) -> Path:
    """Write a Pandas-like frame to CSV and atomically publish it."""
    target = Path(path).expanduser().resolve()
    descriptor, temporary_path = _temporary_path(target)
    os.close(descriptor)
    try:
        frame.to_csv(temporary_path, **to_csv_kwargs)
        with temporary_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return target


def atomic_binary_target(path: str | Path) -> tuple[Path, Path]:
    """Return target/temp paths for a caller-managed binary write."""
    target = Path(path).expanduser().resolve()
    descriptor, temporary_path = _temporary_path(target)
    os.close(descriptor)
    return target, temporary_path


def commit_atomic_binary(target: str | Path, temporary_path: str | Path) -> Path:
    target_path = Path(target).expanduser().resolve()
    temporary = Path(temporary_path)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, target_path)
    return target_path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def product_record(path: str | Path, *, rows: int | None = None) -> dict[str, Any]:
    product_path = Path(path).expanduser().resolve()
    record: dict[str, Any] = {
        "path": str(product_path),
        "bytes": product_path.stat().st_size,
        "sha256": sha256_file(product_path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def validate_product_record(record: Mapping[str, Any]) -> Path:
    product_path = Path(str(record.get("path", ""))).expanduser().resolve()
    if not product_path.is_file():
        raise ValueError(f"Product is missing: {product_path}")
    expected_bytes = int(record.get("bytes", -1))
    if product_path.stat().st_size != expected_bytes:
        raise ValueError(f"Product byte count changed: {product_path}")
    expected_hash = str(record.get("sha256", ""))
    if not expected_hash or sha256_file(product_path) != expected_hash:
        raise ValueError(f"Product checksum changed: {product_path}")
    return product_path
