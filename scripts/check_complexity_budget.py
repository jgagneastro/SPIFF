#!/usr/bin/env python3
"""Fail when ratcheted function-length or broad-catch budgets regress."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def _metrics(path: Path) -> tuple[str, int, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    longest = max(functions, key=lambda node: int(node.end_lineno or node.lineno) - node.lineno + 1)
    longest_lines = int(longest.end_lineno or longest.lineno) - longest.lineno + 1
    broad_catches = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and (
            node.type is None
            or isinstance(node.type, ast.Name)
            and node.type.id in {"Exception", "BaseException"}
        )
    )
    return longest.name, longest_lines, broad_catches


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="quality/complexity-budget.json")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    root = config_path.parents[1]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for relative_path, budget in config["files"].items():
        path = root / relative_path
        longest_name, longest_lines, broad_catches = _metrics(path)
        print(
            f"{relative_path}: longest={longest_name}:{longest_lines} "
            f"broad_catches={broad_catches}"
        )
        if longest_lines > int(budget["max_function_lines"]):
            failures.append(
                f"{relative_path}: longest function grew to {longest_lines} lines "
                f"(budget {budget['max_function_lines']})"
            )
        if broad_catches > int(budget["max_broad_catches"]):
            failures.append(
                f"{relative_path}: broad catches grew to {broad_catches} "
                f"(budget {budget['max_broad_catches']})"
            )
    if failures:
        raise SystemExit("Complexity budget regressions:\n- " + "\n- ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
