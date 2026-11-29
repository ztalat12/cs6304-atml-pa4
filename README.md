# ATML (EE-5102 / CS-6304) — Programming Assignment 4

Code, configurations and results for PA4. Every experiment is a Kaggle notebook run on one Tesla T4 GPU, using only the data
supplied by the course data repository, prepared with that repository's own scripts.

| Status | |
|---|---|
| Task 1 — pruning and quantization of Qwen2.5-1.5B | run |
| Task 2 A — exact attention operators | run |
| Task 2 B — associative recall (B1, B2) | run |
| Task 2 B3 — controlled intervention | run (reachable-first curriculum at K = 16 for the window and local/dilated models) |
| Task 2 C — KV-cache compression | run |
| Task 3 — draft-model distillation for speculative decoding | **not done yet** (its data, including the prefix banks, are prepared) |

[`STATUS.md`](STATUS.md) lists every required output as present / missing / failed, checked against the files.

## Repository layout

```
notebooks/                 the notebooks (run on Kaggle)
kaggle/<notebook>/         kernel-metadata.json used to run each notebook with the Kaggle CLI
results/data_setup/        local_source_revisions.json (locked revisions), SHA-256 of every data file, notebook 0 logs
results/task1/             Task 1 outputs (t1_outputs/ of the Kaggle run)
results/task2ab/           Task 2 A+B outputs (t2ab_outputs/), incl. the 39 final MQAR checkpoints (runs/*.pt)
results/task2c/            Task 2 C outputs (t2c_outputs/)
results/task2b_diagnostic/ Task 2 B diagnostic (not a PA4 condition): mask checks, near-only dilated runs
results/task2b3/           Task 2 B3 outputs (t2b3_outputs/), incl. the 6 final checkpoints
archive/superseded_task1_selfbuilt_data/   an earlier Task 1 run on self-built data: NOT for reporting (see its NOTE.md)
requirements.txt           dependency specification
STATUS.md                  completeness of every required output
```

Raw datasets and model weights are not committed (`.gitignore`). The IDs and windows actually used are recorded instead:
`results/task1/manifests/data_used.json` (Task 1 calibration/development rows, evaluation windows, HellaSwag rows),
`results/task2ab/mqar_sets.json` and `results/task2c/prompt_lengths.json` (Task 2 uses the frozen files bundled in the course
repository at the commit below), and `results/data_setup/data_files_sha256.json` (SHA-256 of every prepared data file).

## Notebooks

| Notebook | What it does |
|---|---|
| [`ATML_PA4_0_Data_Setup.ipynb`](notebooks/ATML_PA4_0_Data_Setup.ipynb) | Clones the course data repository at commit `6a0a9ec`, installs its `requirements-public.txt`, runs its own checks (`validate_assets.py`, unit tests, checksums), then `setup_data.py --public` (Task 1 data + GSM8K rows and `data/local_source_revisions.json`) and `setup_data.py --prefix-banks` (Task 3 teacher / original-draft prefix banks), and `check_setup.py`. Its output (`atml-pa4-datasets/`) is the input of every other notebook. |
| [`ATML_PA4_Task1_Compression.ipynb`](notebooks/ATML_PA4_Task1_Compression.ipynb) | Task 1 on `Qwen/Qwen2.5-1.5B` (base, FP16): FP16 baseline; P1 magnitude and P2 Wanda pruning at 25/50/75%; P3 non-uniform Wanda (sensitivity + allocation chosen on the development set); 2:4 diagnostic; Q1 group-wise asymmetric RTN and Q2 AWQ-style quantization at 8/4/3 bits; Q3 mixed precision under the Q2 INT4/INT3 packed-byte budgets; perplexity on WikiText-2 and C4, zero-shot HellaSwag, storage, latency and memory, paired bootstrap intervals, figures. |
| [`ATML_PA4_Task2_AB_Attention_MQAR.ipynb`](notebooks/ATML_PA4_Task2_AB_Attention_MQAR.ipynb) | Part A: dense, tiled online-softmax and SDPA causal attention (correctness, gradients, latency, memory, dispatched backend). Part B: two-layer Transformers trained from scratch on the supplied MQAR data (dense, sliding window, ELU+1 linear, local/dilated) for seeds 6304–6306, test-time mask controls, theoretical vs measured costs. |
| [`ATML_PA4_Task2_B_Diagnostic.ipynb`](notebooks/ATML_PA4_Task2_B_Diagnostic.ipynb) | Not a PA4 condition. Built from the Task 2 A+B notebook's own cells: checks that the window and dilated masks give exactly the manual's access sets, trains the same local/dilated model on near-only data (seed 6304, K = 4 and 16), and evaluates the trained dense models with the dilated mask imposed at test time only. It shows that the B1/B2 failures to learn are not a code bug. |
| [`ATML_PA4_Task2_B3_Curriculum.ipynb`](notebooks/ATML_PA4_Task2_B3_Curriculum.ipynb) | B3, the controlled intervention: a reachable-first curriculum at K = 16 (near-only examples for updates 1–1,000, a linear ramp to mixed by 2,000, then the baseline's mixed examples) for the W = 64 window and local/dilated models, seeds 6304–6306, with everything else as in B1/B2. Writes its prediction before training, then compares with the B1/B2 baselines. |
| [`ATML_PA4_Task2_C_KVcache.ipynb`](notebooks/ATML_PA4_Task2_C_KVcache.ipynb) | Part C on `Qwen/Qwen2.5-1.5B-Instruct`: validated cache editing, then sink+recent and question-aware FP16 eviction, token-wise and KIVI-layout INT4, and an FP16/INT2 hybrid, all at one matched INT4 byte budget per prompt on the 180 frozen retrieval prompts; packed-cache encode/decode benchmark. |

## Data: course repository and locked revisions

All data come from [`AbDu11aHHH/atml-pa4-datasets`](https://github.com/AbDu11aHHH/atml-pa4-datasets) at commit
`6a0a9ec9da7ef3d313ee3036cfec493886723644`, prepared by its own `scripts/setup_data.py --public` and `--prefix-banks`.
On its first run `setup_data.py` resolved every Hugging Face source to a commit and saved them in
[`results/data_setup/local_source_revisions.json`](results/data_setup/local_source_revisions.json) (copied unchanged):

| Source | Hugging Face repository | Locked revision |
|---|---|---|
| `c4` | `allenai/c4` | `1588ec454efa1a09f29cd18ddd04fe05fc8653a2` |
| `wikitext` | `Salesforce/wikitext` | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| `hellaswag` | `Rowan/hellaswag` | `218ec52e09a7e7462a5400043bb9a69a41d06b76` |
| `gsm8k` | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` |
| `model_base` | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` |
| `model_target` | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| `model_draft` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` |

## Reproducing the runs on Kaggle

Every notebook: **Accelerator GPU T4, Internet ON, *Save Version → Save & Run All*.**

1. **Notebook 0 first.** Run `ATML_PA4_0_Data_Setup.ipynb`. A fresh run resolves the *current* Hugging Face commits; to reuse
   the revisions above, attach an earlier output of notebook 0 as an input (*Add Input → Your Work*). Its lock and generated
   files are then reused, exactly as `setup_data.py` reuses the lock on later runs of a checkout.
2. **Then the task notebooks.** For Task 1, Task 2 A+B and Task 2 C: *Add Input → Your Work →* the output of notebook 0, then
   run. Task 2 A+B and Task 2 C can run at the same time (Kaggle allows two GPU sessions).
   **Task 2 B3** and the Task 2 B diagnostic also need the output of Task 2 A+B (the B1/B2 baselines) as a second input.
3. Download each notebook's output folder (`t1_outputs/`, `t2ab_outputs/`, `t2c_outputs/`) into `results/task1`,
   `results/task2ab`, `results/task2c`.

With the Kaggle CLI: copy a notebook into `kaggle/<notebook>/`, replace `YOUR_KAGGLE_USERNAME` in its
`kernel-metadata.json`, and run `kaggle kernels push -p kaggle/<notebook>`. The notebook 0 metadata attaches its own earlier
output (that is how its prefix-bank run reused the lock); remove that `kernel_sources` entry for a very first run.

Runs that produced the committed results:

| Run | Kaggle notebook | Version | Run time | Results |
|---|---|---|---|---|
| Notebook 0 — data setup (`--public`) | `atml-pa4-0-data-setup` | 1 | 2 min | `results/data_setup/` |
| Notebook 0 — data setup (`--prefix-banks`) | `atml-pa4-0-data-setup` | 2 | 22 min | `results/data_setup/` |
| Task 1 — compression | `atml-pa4-task1` | 5 | 3.8 h | `results/task1/` |
| Task 2 A+B — attention operators, MQAR | `atml-pa4-task2-ab` | 1 | 69 min | `results/task2ab/` |
| Task 2 C — KV cache | `atml-pa4-task2-c` | 2 | 25 min | `results/task2c/` |
| Task 2 B diagnostic (not a PA4 condition) | `atml-pa4-task2-b-diag` | 1 | 3 min | `results/task2b_diagnostic/` |
| Task 2 B3 — curriculum intervention | `atml-pa4-task2-b3` | 1 | 13 min | `results/task2b3/` |

`atml-pa4-task2-c` version 1 is superseded by version 2. Its packed-cache benchmark ran decode steps with autograd enabled and
completed only one of the four required shapes. All its accuracy results were identical to version 2.

## Environment

See [`requirements.txt`](requirements.txt): `transformers==4.57.1`, `huggingface_hub==0.36.2` (pinned by the manual), `datasets>=3,<5`
(course data repository); `torch` is the CUDA build of the Kaggle image. Recorded by the runs: torch 2.11.0+cu130,
CUDA 13.0, Python 3.13.16, Tesla T4, datasets 4.8.5. Seed 6304 everywhere
(MQAR training also 6305 and 6306).

## Changes made to the notebooks before the runs

Each change is a separate commit on this branch.

* **Notebook 0:** clones the pinned commit `6a0a9ec`; reuses an attached earlier output's lock and files; and runs
  `setup_data.py --prefix-banks`, which fails under the pinned `transformers==4.57.1` because it passes `generator=` to
  `generate()`, through a shim. The course script runs **unchanged** (its checksum still matches); the per-prompt seed it stores
  in that generator is applied to PyTorch's default CUDA/CPU generators right before the same `generate()` call. A CPU test
  confirmed this gives the same samples as seeding a generator with that seed. As the course README notes, seeded samples
  can still differ across hardware and software.
* **Task 1:**
  - a CPU/GPU device fix in the layer-output error, which otherwise crashed;
  - unique HellaSwag IDs (`source_row_index`; the `ind` field repeats);
  - the AWQ fold-check logits are freed, so peak-memory measurements are no longer inflated by about 1.2 GB;
  - Q3 allocates bits per input-sharing projection group (q/k/v, o, gate/up, down) with an exact byte-budget knapsack.
    Per-block allocation with bits {2, 3, 4, 8} collapses to the uniform allocation. Its probe uses all 128 calibration
    sequences, the same IDs as Wanda/AWQ.
* **Task 2 A+B:** the distance-by-load heatmap keeps the near-trained and mixed-trained window models apart.
* **Task 2 C:** the packed-cache benchmark's decode steps run under `torch.no_grad()`.

## Known notes

* The course repository's `SHA256SUMS.json` still lists `scripts/check_release_STAFF_LEGACY.py`, which the staff deleted in
  commit `6a0a9ec` ("Delete scripts/check_release_STAFF_LEGACY.py"). All other 22 checksummed files matched.
* The Task 2 A+B notebook's header mentions "14 configurations"; B1 + B2 are 13 configurations × 3 seeds = 39 runs. The
  14th is the B3 intervention, which is in its own notebook (`ATML_PA4_Task2_B3_Curriculum.ipynb`).
* Task 2 B1/B2: the W = 64 window model trained on mixed K = 16 examples and the local/dilated model trained on mixed K = 4 / 16
  examples did not learn, even on near queries. This is reported as a failure to learn under the manual's fixed training
  protocol, not a code bug: the Task 2 B diagnostic checks the masks and shows the same code learning near queries perfectly
  when trained on near-only data. B3 is the intervention motivated by it.
* Task 1 runs every pruned and quantized model with dense FP16 kernels (masked or de-quantized weights); no sparse or low-bit
  kernels are used. Storage is therefore the packed / sparse-format size, while latency and peak memory stay at the FP16
  baseline level (prefill-2048 730–779 ms, decode 34.8–36.5 ms/token; peak memory within
  3.0 MB of the baseline, from `results/task1/summary_all_conditions.csv` and `checks.json`). These are not measured speedups.

## Attribution

* The notebooks were written with help from an AI assistant (Claude, by Anthropic). I am responsible for every line of code
  and for every result in this repository.
* The data scripts (`setup_data.py`, `check_setup.py`, `mqar_generator.py`, …) are the course staff's, from
  `atml-pa4-datasets`, and are used unchanged.
* HellaSwag formatting (`hs_preprocess` / `hs_format`) follows the `hellaswag` task of EleutherAI's lm-evaluation-harness
  (MIT licence): the same text preprocessing, `' ' + ending` continuations, and the character-length `acc_norm`.
* Methods implemented from their papers' descriptions:
  - Wanda (Sun et al., 2024);
  - an AWQ-style per-channel scale search (Lin et al., 2024), which is not the full AWQ inference engine;
  - OWL outlier-ratio allocation (Yin et al., 2024);
  - FlashAttention's online softmax (Dao et al., 2022);
  - causal ELU+1 linear attention (Katharopoulos et al., 2020);
  - MQAR (Arora et al., 2024);
  - SnapKV-inspired question-aware scoring (Li et al., 2024), a simplified fixed policy;
  - the KIVI channel-wise-K / token-wise-V layout (Liu et al., 2024).
* Libraries: PyTorch, Hugging Face Transformers / Datasets / Hub (including `apply_rotary_pos_emb` and `repeat_kv` from
  Transformers' Qwen2 code), NumPy, pandas, Matplotlib. Models: Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct.
