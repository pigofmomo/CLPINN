"""检查并登记参数 PDE 评估所需的仿真参考真值。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cl_pinn.experiments.reproduce_legacy import CASES
from cl_pinn.paths import REFERENCE_TRUTH_ROOT, case_data_dir, project_relative


def prepare_case(case, output_root):
    data_directory = case_data_dir(case)
    output_directory = Path(output_root) / case
    output_directory.mkdir(parents=True, exist_ok=True)
    files = []
    if data_directory is not None and data_directory.is_dir():
        for path in sorted(item for item in data_directory.iterdir() if item.is_file()):
            item = {
                "name": path.name,
                "path": project_relative(path),
                "bytes": path.stat().st_size,
            }
            if path.suffix == ".npy":
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                item.update({"shape": list(array.shape), "dtype": str(array.dtype)})
            files.append(item)
    payload = {
        "schema_version": 1,
        "case": case,
        "reference_kind": "precomputed_simulation" if files else "analytic",
        "source_directory": project_relative(data_directory) if files else None,
        "file_count": len(files),
        "files": files,
        "evaluation_dtype": "float32",
    }
    destination = output_directory / "参考真值清单.json"
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return destination, len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *sorted(CASES)], default="all")
    parser.add_argument(
        "--output-root", type=Path, default=REFERENCE_TRUTH_ROOT
    )
    args = parser.parse_args(argv)
    cases = sorted(CASES) if args.case == "all" else [args.case]
    for case in cases:
        destination, count = prepare_case(case, args.output_root)
        print(f"{case}: {count} reference files -> {destination}")


if __name__ == "__main__":
    main()
