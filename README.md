<!--
SPDX-FileCopyrightText: 2026 Leon Pohl <leon.pohl@unibw.de>


SPDX-License-Identifier: Apache-2.0
-->

# Safety-Oriented Trajectory Ranking from BEV Perception Outputs

This repository contains only the code and input material needed to reproduce the
trajectory-evaluation workflow.

![Teaser GIF](assets/teaser.gif)

This teaser GIF is assembled from the seven scenario videos and gives a quick preview of the survey scenarios used in the paper.

## What is included

- `scripts/trajectory_evaluation/trajectory_evaluation.py`
  Copied evaluator, adapted to use repository-relative paths and a non-interactive
  `--load-scene` mode.
- `scripts/trajectory_evaluation/save_bevfusion_data.py`
  Upstream helper for exporting BEVFusion outputs into the pickle format expected
  by the evaluator.
- `scripts/reproduce_scenarios.py`
  Batch runner for the seven publication scenarios.
- `scripts/summarize_survey.py`
  Survey-summary extractor that reads the raw spreadsheet directly.
- `assets/teaser.gif`
  Animated preview assembled from the seven scenario videos.
- `data/raw/trajectory_evaluation/`
  Detection pickles, segmentation pickles, and saved scenario states for scenes
  `30`, `31`, `40`, `80`, `95`, `105`, and `110`.
- `data/raw/survey/Trajectory Evaluation Survey (Responses).xlsx`
  Raw survey responses used for the agreement summary.

## Environment

The upstream submission notes recommend Python `3.8.10`. That is still the safest
target for reproducing the evaluator workflow because the pinned package versions
are older scientific-stack dependencies.

Create the Conda environment:

```sh
conda env create -f environment.yml
conda activate bev-trajectory-eval
```

The package list is also kept in `requirements.txt`. If you prefer, you can update
an existing Conda environment with:

```sh
pip install -r requirements.txt
```

If Python `3.8.10` is not available in your Conda setup, use another interpreter
only if it is known to be compatible with the pinned dependencies.

## Verify included files

To verify the checksums of the included scripts and data files, run:

```sh
sha256sum -c checksums.txt
```

## Reproduce the scenario outputs

The seven saved scenes correspond to the seven scenarios described in the paper as follows:

| Paper scenario | Description | Saved scene ID | YouTube video |
| --- | --- | --- | --- |
| 1 | Vehicle collision | `105` | <https://youtu.be/x4uvEB7jLpU> |
| 2 | Walkway intrusion | `80` | <https://youtu.be/mvEWt2SEubA> |
| 3 | Path efficiency | `95` | <https://youtu.be/qW9yjanGKQI> |
| 4 | Target proximity | `110` | <https://youtu.be/IJuCkFj-04Q> |
| 5 | Final target distance | `40` | <https://youtu.be/brmJPQvcg6s> |
| 6 | Pedestrian collision | `30` | <https://youtu.be/eQEP9aaJ4dw> |
| 7 | Cyclist collision | `31` | <https://youtu.be/QjwUlXoYgOA> |

The videos above are the scenario videos used for the survey so readers can watch
the same trajectory comparisons that were shown to participants.

Run all seven saved scenarios in batch:

```sh
python scripts/reproduce_scenarios.py
```

This writes PNG outputs under:

- `results/generated/scenarios/scene_105/`
- `results/generated/scenarios/scene_80/`
- `results/generated/scenarios/scene_95/`
- `results/generated/scenarios/scene_110/`
- `results/generated/scenarios/scene_40/`
- `results/generated/scenarios/scene_30/`
- `results/generated/scenarios/scene_31/`

Run a single saved scenario directly:

```sh
python scripts/trajectory_evaluation/trajectory_evaluation.py \
  --load-scene 105 \
  --data-dir data/raw/trajectory_evaluation \
  --output-dir results/generated/scenarios/scene_105
```

## Generate the survey results summary

```sh
python scripts/summarize_survey.py
```

This writes:

- `results/generated/survey/survey_agreement_summary.csv`
- `results/generated/survey/survey_agreement_summary.txt`

---

## Citation

This repository includes a draft [CITATION.cff](CITATION.cff). It is suitable for
the software artifact now and will be updated later once an official paper version is available.


## License

This project is mainly licensed under the Apache License 2.0 - see the [LICENSE_NOTES](./LICENSE_NOTES.md) file for details.
