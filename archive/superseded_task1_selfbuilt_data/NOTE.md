# Superseded Task 1 results (self-built data) — NOT for reporting

These files come from an earlier Task 1 notebook that **built its own data selections**: it sampled the C4
calibration/development windows, the WikiText-2 and C4 evaluation windows, and the HellaSwag rows itself, using seed 6304.
It did **not** use the locked files supplied by the course repository
([`AbDu11aHHH/atml-pa4-datasets`](https://github.com/AbDu11aHHH/atml-pa4-datasets), prepared with `scripts/setup_data.py --public`).

* These results therefore **do not follow the assignment manual**.
* They must **NOT be reported** as results in the PA4 report or anywhere else.
* They may only be used **privately, as a sanity comparison** against the results obtained with the supplied locked data.

## How this generation was identified

* The notebook text contains "were not available when this was written" and defines `build_c4_calib_dev`, `wikitext_docs`
  and `hellaswag_rows`.
* Each output folder contains `manifests/manifests.json` (the self-built selections), not `manifests/data_used.json`.
* Each `environment.json` has no `data_source_revisions` key.

## Contents

| Path | What it is |
|---|---|
| `atml-pa4-task1.ipynb` | The last version of the superseded notebook. It added per-group Q3 allocation and freed the AWQ fold-check logits. It produced `results_v2/`. |
| `results_v1/` | Outputs of Kaggle `atml-pa4-task1` version 2. That run used the notebook as of commit `1b1bf4f` (then named `atmt-pa4-task1.ipynb`, still in git history). |
| `results_v2/` | Outputs of Kaggle `atml-pa4-task1` version 3, made with `atml-pa4-task1.ipynb` above. |
| `README.md` | The write-up of the v1/v2 runs, kept unchanged for reference. |

Nothing in this folder was edited when it was archived. It was only moved here from `task1/`.
