# Task 1 — Model compression of Qwen2.5-1.5B (base)

Notebook: [`atml-pa4-task1.ipynb`](atml-pa4-task1.ipynb) (Kaggle: `atml-pa4-task1`).

| Run | Kaggle version | Notebook | Results |
|---|---|---|---|
| v1 — first full run | 2 | commit `1b1bf4f` (then named `atmt-pa4-task1.ipynb`) | [`results_v1/`](results_v1/) |
| v2 — per-group Q3 + memory fix | 3 | current [`atml-pa4-task1.ipynb`](atml-pa4-task1.ipynb) | [`results_v2/`](results_v2/) |

## v2 results (per-group Q3, memory fix)

Same notebook, data, seed and environment as v1 (Tesla T4, torch 2.11.0, transformers 4.57.1). Total run time 2.4 h.
**69/69 checks passed** ([`results_v2/checks.json`](results_v2/checks.json)). v2 adds five checks:

* The per-group code path reproduces v1's uniform INT4 block bit-for-bit.
* The model is restored after the Q3 probes.
* Byte cost is linear in bits.
* Every Q3 allocation fits the Q2 byte budget.
* Peak memory matches the baseline for every condition.

**What changed:**

1. **Q3 allocates bits per input-sharing projection group** instead of per block. There are 112 units: 28 blocks × {qkv, o,
   gate/up, down}. The probe quantizes one group at a time (32 calibration sequences, bits {2, 3, 4, 8}), and an exact
   multiple-choice knapsack DP picks the bits under the same packed-byte budget as uniform Q2.
2. **The AWQ fold check now frees its reference logits.** Memory after that cell is 2,957 MB, against the target of
   2,954 ± 50 MB.

**Everything except Q3 is bit-identical to v1**: perplexity, HellaSwag, calibration and dev NLL for all 23 shared conditions.
The only changes are in Q3, memory and timing, shown below.

### Q3 now mixes precisions, but is slightly worse than uniform AWQ

| Condition | Units at 2 / 3 / 4 / 8 bits | Eligible MB | WikiText-2 PPL | C4 PPL | acc_norm (n) | Calib ΔNLL | Dev NLL |
|---|---|---|---|---|---|---|---|
| Q2 AWQ INT4 (uniform) | 0 / 0 / 112 / 0 | 654.1 | **12.87** | **17.54** | **0.678** (2000) | 0.0530 | **3.0973** |
| Q3 INT4 budget, probe DP (selected) | 0 / 15 / 89 / 8 | 654.0 | 13.00 | 17.75 | 0.670 (2000) | **0.0504** | 3.1054 |
| Q3 INT4 budget, AWQ-proxy DP | 5 / 5 / 74 / 28 | 653.8 | 16.66 | 22.29 | 0.648 (512) | 0.2464 | 3.2750 |
| Q2 AWQ INT3 (uniform) | 0 / 112 / 0 / 0 | 497.9 | **18.08** | **23.29** | **0.608** (2000) | **0.2965** | **3.3445** |
| Q3 INT3 budget, probe DP (selected) | 4 / 86 / 22 / 0 | 497.9 | 18.39 | 23.81 | 0.607 (2000) | 0.3368 | 3.3615 |
| Q3 INT3 budget, AWQ-proxy DP | 8 / 48 / 56 / 0 | 497.9 | 24.28 | 31.74 | 0.592 (512) | 0.5590 | 3.5879 |

Paired 95% bootstrap intervals ([`results_v2/paired_bootstrap.csv`](results_v2/paired_bootstrap.csv)):

| Comparison | ΔPPL WikiText-2 [CI] | ΔPPL C4 [CI] | Δacc_norm, pp [CI] |
|---|---|---|---|
| Q3 − Q2 @INT4 budget | +0.12 [+0.06, +0.18] | +0.21 [+0.13, +0.30] | −0.75 [−1.6, +0.15] |
| Q3 − Q2 @INT3 budget | +0.30 [+0.13, +0.48] | +0.53 [+0.33, +0.74] | −0.10 [−1.3, +1.1] |

**Allocations chosen** ([fig4](results_v2/figures/fig4_q3_sensitivity_allocation.png),
[`q3_selection_groups.json`](results_v2/q3_selection_groups.json)):

* **INT4 budget:** 8-bit goes to qkv in blocks 0, 5 and 17–19, o in block 0, and down in blocks 2 and 26. That is paid for by
  15 groups at 3 bits, mostly gate/up, down and o in blocks 0, 1, 6, 9 and 12.
* **INT3 budget:** 22 groups go up to 4 bits: 13 qkv, 6 o, and down in blocks 2, 26 and 27. That is paid for by 4 MLP groups dropping to 2 bits
  (gate/up in blocks 0, 2 and 12, down in block 13).

**Why the per-group DP lost:**

* **The predicted gains were tiny.** By the probe's own numbers, the DP should have lowered summed ΔNLL by only 0.0059 nats at
  INT4 (0.0491 → 0.0432) and 0.0161 at INT3 (0.2487 → 0.2325).
* **Many unit effects are at the noise floor.** 16 of the 112 isolated 4-bit ΔNLLs are negative (as low as −0.0005), so
  32 probe sequences can't rank many groups reliably.
* **Errors don't add up.** The probe quantizes one group with everything else in FP16, but in the real model all groups are
  quantized together, and their errors compound:
  - Uniform INT3's isolated ΔNLLs sum to 0.249, while its joint calibration ΔNLL is 0.297. The probe's 32 sequences are a
    different set from the 128 calibration sequences, so this comparison is approximate.
  - The INT3 plan's four 2-bit MLP groups, two of them in blocks 0 and 2, cost much more jointly than in isolation. Calibration
    ΔNLL rose 0.040 instead of falling 0.016.
* **Uniform wasn't in the running.** Dev NLL would have rejected both mixed allocations (3.1054 vs 3.0973 at INT4, 3.3615 vs
  3.3445 at INT3), but uniform was not one of the dev candidates.
* **Gains don't carry to held-out data.** At INT4 the chosen plan does reduce calibration ΔNLL (0.0504 vs 0.0530), but the gain
  doesn't transfer.

Conclusion: at this model size, with AWQ scales and these bit widths, uniform allocation is already near-optimal. A mixed
allocation chosen from isolated sensitivities makes it slightly worse.

**Fixes for a v3:**

* Add uniform as a dev-selection candidate, or accept a mixed plan only if it beats uniform on dev.
* Probe each group's sensitivity by restoring it to FP16 in a fully quantized model, rather than quantizing it alone.
* Restrict the choices to {3, 4} or {4, 8} so no group drops to 2 bits.
* Use more probe sequences.
* Re-search AWQ α for each group at the bit width it is given.

### Memory and latency

| | v1 peak MB (prefill 2048) | v2 peak MB |
|---|---|---|
| FP16 baseline and all pruned conditions | 3,535 | 3,535 |
| All quantized conditions (Q1/Q2/Q3) | 4,738 (leftover fold-check logits) | 3,538 |

* **Memory:** every condition is now within 3 MB of the baseline, as expected for dense FP16 execution of dequantized or
  masked weights. Use the v2 column for memory.
* **Latency:** v2 ran on a different T4 host. The baseline is 784 ms prefill (v1: 908 ms) and 38.8 ms/token decode
  (v1: 37.0 ms). Across all conditions prefill is 743–798 ms and decode is 37.6–39.1 ms/token, so there is still no speedup
  from sparsity or quantization. Only compare timings within one run.
* **Q3 probe time:** 32.6 min (v1: 38 min).


## v1 results

Run on Kaggle, Tesla T4, FP16, SDPA,
transformers 4.57.1, huggingface_hub 0.36.2, torch 2.11.0, model revision `8faed761`, seed 6304. Total run time 2.7 h.
**64/64 built-in intended-vs-actual checks passed** ([`results_v1/checks.json`](results_v1/checks.json)).

Data: the official `atml-pa4-datasets` manifests were not available, so the notebook builds equivalent fixed selections
with seed 6304 and saves every ID and token window in [`results_v1/manifests/manifests.json`](results_v1/manifests/manifests.json):
128×512 C4-train calibration windows, 32 disjoint dev windows, 50,000 scored tokens each of WikiText-2 test and C4
validation, and 2,000 HellaSwag validation rows (IDs are row positions, because the `ind` field repeats).

### Main results

| Condition | Eligible sparsity / bits | Eligible MB (packed or sparse-16) | WikiText-2 PPL | C4 PPL | HellaSwag acc_norm (n) |
|---|---|---|---|---|---|
| FP16 baseline | 0 / 16 | 2499 | 11.94 | 16.49 | 0.684 (2000) |
| P1 magnitude 25% | 0.25 | 2030 | 14.90 | 19.77 | 0.697 (512) |
| P1 magnitude 50% | 0.50 | 1406 | 95.67 | 110.24 | 0.406 (2000) |
| P1 magnitude 75% | 0.75 | 781 | 1.5e6 | 2.0e6 | 0.272 (512) |
| P2 Wanda 25% | 0.25 | 2030 | 12.35 | 16.98 | 0.690 (512) |
| P2 Wanda 50% | 0.50 | 1406 | 18.69 | 23.61 | 0.579 (2000) |
| P2 Wanda 75% | 0.75 | 781 | 1685 | 1442 | 0.281 (512) |
| P3 non-uniform Wanda 50% (OWL, λ=0.04) | 0.50 | 1406 | 18.52 | 23.14 | 0.577 (2000) |
| P3 non-uniform Wanda 75% (OWL, λ=0.08) | 0.75 | 781 | 1010 | 605 | 0.289 (512) |
| Wanda 2:4 | 0.50 | 1406 | 50.24 | 60.63 | 0.438 (512) |
| Q1 RTN INT8 | 8 | 1279 | 11.93 | 16.50 | 0.688 (512) |
| Q1 RTN INT4 | 4 | 654 | 13.47 | 18.39 | 0.671 (2000) |
| Q1 RTN INT3 | 3 | 498 | 28.10 | 33.28 | 0.563 (2000) |
| Q2 AWQ-style INT8 | 8 | 1279 | 11.94 | 16.50 | 0.688 (512) |
| Q2 AWQ-style INT4 | 4 | 654 | 12.87 | 17.54 | 0.678 (2000) |
| Q2 AWQ-style INT3 | 3 | 498 | 18.08 | 23.29 | 0.608 (2000) |
| Q3 mixed, INT4 budget | all blocks 4-bit | 654 | 12.87 | 17.54 | 0.678 (2000) |
| Q3 mixed, INT3 budget | all blocks 3-bit | 498 | 18.08 | 23.29 | 0.608 (2000) |

Full table (incl. HellaSwag acc, calibration ΔNLL, dev NLL, layer error, timing): [`results_v1/summary_all_conditions.csv`](results_v1/summary_all_conditions.csv).
Packed bytes include FP16 scales + uint8 zero-points per 128-group; the sparse format is 1 mask bit per weight + 16 bits per nonzero.

### Paired 95% bootstrap intervals ([`results_v1/paired_bootstrap.csv`](results_v1/paired_bootstrap.csv))

| Comparison | ΔPPL WikiText-2 [CI] | ΔPPL C4 [CI] | Δacc_norm, pp [CI] |
|---|---|---|---|
| P3 − P2 @50% | −0.16 [−0.21, −0.11] | −0.48 [−0.61, −0.37] | −0.2 [−1.0, +0.6] |
| P3 − P2 @75% | −675 [−805, −548] | −837 [−965, −719] | +0.8 [−2.5, +3.9] |
| Wanda − magnitude @50% | −77.0 [−85.0, −70.0] | −86.6 [−101.4, −75.1] | +17.3 [+15.2, +19.4] |
| AWQ − RTN @INT4 | −0.60 [−0.70, −0.51] | −0.85 [−1.00, −0.72] | +0.7 [−0.5, +1.8] |
| AWQ − RTN @INT3 | −10.0 [−11.0, −9.2] | −10.0 [−11.5, −8.7] | +4.6 [+2.9, +6.3] |
| 2:4 − unstructured @50% | +31.6 [+28.2, +35.4] | +37.0 [+30.7, +45.4] | −15.8 [−19.9, −11.9] |
| Q3 − Q2 (INT4 and INT3) | 0 (identical allocation) | 0 | 0 |

### Figures
`results_v1/figures/`: pruning quality vs sparsity (fig1), quantization quality vs packed MB (fig2), P3 sensitivity + allocation (fig3),
Q3 sensitivity + allocation (fig4), calibration-to-held-out transfer (fig5), Wanda/magnitude mask overlap (fig6), layer-error maps (fig7).

### Known issues in this run
* **Q3 collapsed to the uniform allocation.** Under both sensitivity measures the exact DP picked all-4-bit (INT4 budget) and all-3-bit
  (INT3 budget), so Q3 equals Q2. With block granularity and bits {2,3,4,8}, raising one block to 8 bits costs four blocks dropping 4→3,
  and the summed probe ΔNLL of that trade is always worse. This is a property of the allocation granularity, not a crash.
* **Peak-memory column for quantized conditions is inflated by ~1.2 GB.** The AWQ fold-check cell leaves `ref_logits`
  (4×512×151,936 FP32 ≈ 1,187 MiB) on the GPU; every Q condition is measured after it. Pruned and quantized models run the same dense
  FP16 kernels, so their true peak memory should equal the baseline's. Fix: `del ref_logits` at the end of that cell.
* Latency: all conditions use dense FP16 kernels (prefill-2048 ≈ 850–930 ms, decode ≈ 37 ms/token). Storage savings are packed-format
  estimates, not measured speedups.

Raw per-example scores are in `results_v1/per_example/`, per-condition records in `results_v1/results/`, the stdout of the run in
[`results_v1/run_log.txt`](results_v1/run_log.txt), and the AWQ scales/alphas in `results_v1/awq_search.pt`.
