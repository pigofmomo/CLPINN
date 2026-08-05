"""Compare archived and reproduced aggregate test-error rows."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


def _last_row(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line and not line.startswith("#"):
            try:
                rows.append([float(value) for value in line.split()])
            except ValueError:
                pass
    return rows[-1][1:] if rows else []


def _runs(root: Path):
    result = {}
    for path in root.glob("*/multi_params/*/run_*/test_errors.txt"):
        relative = path.relative_to(root)
        case, _, method, run = relative.parts[:4]
        result[(case, method, run)] = _last_row(path)
    return result


def compare(archived: Path, reproduced: Path, output: Path):
    old, new = _runs(archived), _runs(reproduced)
    rows = []
    for key in sorted(old.keys() & new.keys()):
        for index, (old_value, new_value) in enumerate(zip(old[key], new[key]), 1):
            rows.append(
                {
                    "case": key[0],
                    "method": key[1],
                    "run": key[2],
                    "metric_index": index,
                    "archived": old_value,
                    "reproduced": new_value,
                    "reproduced_over_archived": (
                        new_value / old_value if old_value != 0 else math.nan
                    ),
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    grouped = {}
    for row in rows:
        grouped.setdefault((row["case"], row["method"], row["metric_index"]), []).append(row)
    lines = [
        "# Archived vs reproduced results",
        "",
        "Ratios below are `reproduced / archived`; values below 1 indicate a",
        "smaller reproduced error. Metric meanings follow each case's",
        "`test_errors.txt` header.",
        "",
        "| Case | Method | Metric | Matched runs | Old mean | New mean | Ratio |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, values in sorted(grouped.items()):
        old_mean = statistics.fmean(item["archived"] for item in values)
        new_mean = statistics.fmean(item["reproduced"] for item in values)
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {len(values)} | "
            f"{old_mean:.6g} | {new_mean:.6g} | {new_mean / old_mean:.6g} |"
        )
    lines.extend(
        [
            "",
            f"Matched run directories: {len({(r['case'], r['method'], r['run']) for r in rows})}",
            f"Archived-only run directories: {len(old.keys() - new.keys())}",
            f"Reproduced-only run directories: {len(new.keys() - old.keys())}",
        ]
    )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived", type=Path)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    compare(args.archived, args.reproduced, args.output)


if __name__ == "__main__":
    main()
