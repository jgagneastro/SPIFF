#!/usr/bin/env python3
"""Reject new credential-like literals while allowing an explicit hashed baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


PATTERNS = {
    "sensitive_assignment": re.compile(
        r"(?i)\b(?:default_)?(?:password|passwd|pwd|secret|token|api_key)\b\s*=\s*['\"]([^'\"]{8,})['\"]"
    ),
    "sensitive_env_default": re.compile(
        r"(?i)_env\(\s*['\"][^'\"]*(?:password|passwd|pwd|secret|token|api_key)[^'\"]*['\"]\s*,\s*['\"]([^'\"]{8,})['\"]"
    ),
    "aws_access_key": re.compile(r"\b((?:AKIA|ASIA)[A-Z0-9]{16})\b"),
    "github_token": re.compile(r"\b((?:ghp|github_pat)_[A-Za-z0-9_]{20,})\b"),
}
SCANNED_SUFFIXES = {".py", ".sh", ".sbatch", ".yml", ".yaml", ".toml", ".json", ".md"}
PLACEHOLDERS = {"changeme", "password", "your-password", "example-secret", "placeholder"}


def _tracked_files(root: Path) -> list[Path]:
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return [root / item.decode() for item in output.split(b"\0") if item]


def _findings(root: Path) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for path in _tracked_files(root):
        if path.suffix.lower() not in SCANNED_SUFFIXES or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(root).as_posix()
        for line_number, line in enumerate(lines, start=1):
            for pattern_name, pattern in PATTERNS.items():
                for match_index, match in enumerate(pattern.finditer(line), start=1):
                    value = match.group(1)
                    if value.strip().lower() in PLACEHOLDERS:
                        continue
                    # Line numbers are report metadata, not identity: harmless edits
                    # above a finding must not invalidate the acknowledged baseline.
                    digest_input = f"{relative}:{pattern_name}:{match_index}:{value}"
                    findings.append(
                        {
                            "digest": hashlib.sha256(digest_input.encode()).hexdigest(),
                            "path": relative,
                            "line": line_number,
                            "pattern": pattern_name,
                        }
                    )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="quality/secret-baseline.json")
    parser.add_argument("--emit-baseline", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    findings = _findings(root)
    if args.emit_baseline:
        print(json.dumps({"findings": findings}, indent=2, sort_keys=True))
        return 0
    baseline_path = root / args.baseline
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    allowed = {str(item["digest"]) for item in baseline.get("findings", [])}
    new_findings = [item for item in findings if str(item["digest"]) not in allowed]
    if new_findings:
        locations = ", ".join(
            f"{item['path']}:{item['line']} ({item['pattern']})" for item in new_findings
        )
        raise SystemExit(f"New credential-like literals detected: {locations}")
    print(f"Secret baseline check passed ({len(findings)} acknowledged finding(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
