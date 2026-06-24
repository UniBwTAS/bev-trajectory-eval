#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Leon Pohl <leon.pohl@unibw.de>
# SPDX-FileCopyrightText: 2026 Martin Frauendorfer
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCENES = [105, 80, 95, 110, 40, 30, 31]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    script_dir = repo_root / "scripts" / "trajectory_evaluation"
    data_dir = repo_root / "data" / "raw" / "trajectory_evaluation"
    output_dir = repo_root / "results" / "generated" / "scenarios"
    output_dir.mkdir(parents=True, exist_ok=True)

    for scene in SCENES:
        scene_output_dir = output_dir / f"scene_{scene}"
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "trajectory_evaluation.py",
            "--load-scene",
            str(scene),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(scene_output_dir),
        ]
        subprocess.run(cmd, cwd=script_dir, check=True)

    print(f"Generated scenario outputs in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
