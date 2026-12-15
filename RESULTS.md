# MI-Peaks control experiment - results (2026-11-27)

Paper: "Thinking Tokens are Information Peaks" (arXiv 2506.02867), code ChnQ/MI-Peaks at `bcee82c9`. Claim tested: the per-token HSIC "mutual information" between a reasoning step's hidden state and the gold-solution vector peaks at specific tokens because those tokens carry information about the correct answer.

## Setup
- DeepSeek-R1-Distill-Qwen-1.5B (rev `ad9f0ae0`), first 100 problems of the authors' `math_train_12k.csv`, greedy generation capped at 512 tokens (median 512), layer 27 hidden states, CPU float32, transformers 5.3.0.
- Score: the authors' `estimate_mi_hsic` from their `mi_estimators.py`, imported unmodified; `scripts/score.py` asserts agreement with it on the first two tokens of every problem.
- Peaks: top-20 tokens per problem (the authors' notebook rule).
- Controls, each scored with the same function in place of the problem's own gold vector:
  - (a) the gold vector of a different problem (fixed derangement, seed 0)
  - (b) the hidden state of a nonsense string
  - (c) a Gaussian vector with the gold vector's mean and std

## Measured (`results/ext100.txt`, n = 100 problems)

| Control vs true gold curve | Spearman median (IQR) | Top-20 peaks shared (median) | Peak height, true / control |
|---|---|---|---|
| (a) another problem's gold | 0.894 (0.768-0.941) | 12 of 20 (0.60) | 1.01 |
| (b) nonsense string | 0.262 (0.111-0.470) | 0 of 20 | 1.30 |
| (c) Gaussian | 0.032 (-0.012-0.132) | 0 of 20 | about 100 |

Random top-20 overlap would be about 0.8 of 20 (expected Jaccard 0.02).

- With another problem's solution in place of the right one, the curve keeps its shape (93 of 100 problems above Spearman 0.5) and the peaks are just as high.
- The most frequent peak tokens are nearly the same list either way: 18 of the top 20 peak tokens are shared (" So", " To", " Therefore", " Let", "\n\n").
- The curve tracks the hidden state's L2 norm (Spearman 0.37), not position (-0.01).
- Gold vectors of different problems are close to each other (cosine 0.84), and that is the mechanism: the score measures likeness to "a math solution" in general, not to this problem's answer.
- The nonsense control shows the score is not fully generic: a math solution as reference gives a different curve and 1.3 times higher peaks.

Second route: Spearman and top-20 overlap were recomputed from `scores100/*.npz` with a hand-written rank correlation (no scipy). The medians match: 0.894, 0.262, 0.032; overlap 0.60 and 0.00.

## Precision check (exact float64 rescore, 2026-11-27)
The authors' estimator inverts an m x m matrix per token (m = hidden size) in float32. `scripts/hsic_exact.py` computes the same quantity exactly in float64 via a Taylor feature map and the Woodbury identity. It matches a direct float64 computation to 6 decimals on real 1.5B vectors and on synthetic 4096-d ones.
- 1.5B (m = 1536): the float32 curves agree with exact (Spearman median 1.000, min 0.999; max relative difference 0.5%). With exact scores (`results/ext100_exact.txt`), control (a) is unchanged: Spearman 0.893, peaks shared 0.60, height ratio 1.01. Control (b) is unchanged at 0.263. Only the Gaussian control moves (0.03 -> 0.14), because its values are near zero, where float32 error dominates.
- 8B (m = 4096): on problem 0, token 0, the authors' float32 CPU code gives 0.268 where the exact value is 0.379 (`results/diag_f32_8b_full.npy`, first row). An earlier note here said 0.320 on CPU and 1.041 from a float32 GPU port; those values were seen in a Kaggle assertion message that was not saved, and the CPU value does not reproduce, so they are withdrawn. `scripts/check_exact.py` (output `results/check_exact.txt`) confirms the exact estimator against a direct float64 computation on three 8B tokens (difference at most 2.2e-11). On synthetic 4096-d vectors, float32 gives 0.026 where the exact value is 0.0002. The 8B run is scored exactly (`kaggle/run8b_full.py`), and it measures float32 against exact on 120 tokens.

## 8B replication (DeepSeek-R1-Distill-Llama-8B, layer 31, the authors' model and layer; 2026-11-27)
Generation on Kaggle (2x T4, fp16, `kaggle/run8b_full.py`), all 100 problems: no non-finite states, max |h| 158, n = 512 tokens except 5 problems that stopped early (lengths 303, 388, 438, 489, 510; corrected 2026-11-28, earlier text said 6). The Kaggle run ended before scoring. Scoring was done locally with the exact float64 estimator (`scripts/rescore_exact.py`, data in `kaggle/run1/out`, scores in `kaggle/run1/scores_exact`, analysis in `results/ext100_8b_exact.txt`).

| Control vs true gold curve | Spearman median (IQR) | Top-20 peaks shared (median) | Peak height, true / control |
|---|---|---|---|
| (a) another problem's gold | 0.937 (0.883-0.970) | 12 of 20 (0.60) | 1.10 (IQR 0.77-1.27; above 1 in 59 of 100) |
| (b) nonsense string | 0.779 (0.677-0.846) | 0 of 20 | 3.62 |
| (c) Gaussian | 0.181 (0.077-0.337) | 0 of 20 | about 195 |

- Control (a) is above Spearman 0.5 in all 100 problems.
- The most frequent peak tokens are the paper's thinking tokens (" So", " Let", " Hmm", "Okay"). 17 of the top 20 are the same with the wrong problem's gold.
- The curve tracks the hidden-state L2 norm more strongly than at 1.5B (Spearman 0.62). Gold vectors of different problems are less alike (cosine 0.71, vs 0.84 at 1.5B), yet the curves still match.
- Second route: hand-written rank correlation on the score files gives the same medians (0.937, 0.779; overlap 0.60; height 1.10).

Float32 diagnostic at 8B: the authors' unmodified float32 function vs exact.
- First pass, 40 tokens on each of 3 problems (`results/diag_f32_8b.txt`): median absolute error 0.043, maximum 0.112, Spearman 0.85, 0.83, 0.57.
- Full curves, all 512 tokens of the same 3 problems (`results/diag_f32_8b_full.txt`, about 80 CPU minutes per problem):
  - Median absolute error 0.036; maximum 0.112. Exact values span 0.00-0.44.
  - Spearman between the float32 and exact curves: 0.93, 0.89, 0.62.
  - Top-20 peaks shared, float32 vs exact: 17, 19 and 19 of 20.
  - Float32 gives negative values (down to -0.07) where the exact value is positive.
- So float32 shifts the curve values but keeps nearly all of the peak positions. The peak-position findings do not depend on which estimator is used; curve values from float32 at d=4096 carry an error of about a tenth of their range. Measured on one machine's CPU float32; other hardware may round differently.

## Layer sweep (8B)
All 8 layers of the same 100 traces, scored exactly (`kaggle/sweep8b.py` on Kaggle, analysis `scripts/sweep_layers.py`, output `results/sweep8b_layers.txt` and `.json`). Medians over 100 problems; peaks are top-20.

| Layer | (a) Spearman (above 0.5) | (a) peaks shared | (a) height ratio (above 1) | (b) Spearman | (b) peaks | (c) Spearman | Own curve vs L2 norm |
|---|---|---|---|---|---|---|---|
| 4 | 0.889 (98) | 13 | 1.07 (54) | 0.213 | 1 | -0.030 | -0.27 |
| 8 | 0.880 (98) | 13 | 1.24 (82) | 0.415 | 3 | -0.006 | -0.11 |
| 12 | 0.934 (100) | 14 | 1.17 (67) | 0.651 | 6 | -0.015 | 0.36 |
| 16 | 0.921 (99) | 14 | 1.07 (63) | 0.605 | 7 | -0.001 | 0.28 |
| 20 | 0.850 (98) | 14 | 1.08 (64) | 0.466 | 4 | 0.009 | 0.12 |
| 23 | 0.914 (97) | 14 | 1.05 (54) | 0.775 | 6 | 0.011 | -0.02 |
| 27 | 0.982 (100) | 16 | 1.02 (51) | 0.964 | 13 | 0.099 | 0.35 |
| 31 | 0.937 (100) | 12 | 1.10 (59) | 0.779 | 0 | 0.181 | 0.62 |

- Control (a) reproduces the curve at every layer: median Spearman 0.85-0.98, above 0.5 in 97-100 of 100 problems, 12-16 of 20 peaks shared, height ratio 1.02-1.24.
- Layer 23 (the layer issue #5 asks about) behaves like the rest: 0.914, 14 of 20 peaks.
- At layer 27 even the nonsense string reproduces the curve (Spearman 0.964, 13 of 20 peaks).
- The Gaussian control stays near zero at every layer, so the agreement comes from structure shared by real hidden states, not from the estimator alone.
- Correlation with the L2 norm changes sign across layers (-0.27 to 0.62), so the shared curve is not just the norm.
- Checks: layer 31 in the sweep equals the earlier 8B run (same generated tokens; curves equal to 1.8e-12; earlier text said 7.6e-13, recomputed 2026-11-28), and its row matches the 8B table above. A second route (Pearson on hand-made ranks, argpartition overlap) gives identical numbers at every layer (maximum difference 0, 0 overlap mismatches).

## Question-only and fluent-text controls (8B, layer 31)
Reference vectors from a Kaggle rerun (`kaggle/refs8b.py`), scored on the laptop against run1's saved states (`scripts/score_refs.py`, output `results/refs8b_L31.txt`). The rerun's gold vectors match run1's (minimum cosine 1.000000 over 100), so the two runs are comparable.
- Question-only: the problem statement with no solution.
- Fluent: five original non-math paragraphs written for this control (a river, a soup recipe, a short story, appliance instructions, a market scene). They are 136-155 tokens long; the median gold solution is 136.

| Reference | Spearman with true curve (above 0.5) | Peaks shared of 20 (mean) | Height ratio (above 1) |
|---|---|---|---|
| Another problem's gold (a) | 0.937 (100) | 12 (11.5) | 1.10 (59) |
| Question only | 0.903 (94) | 12 (11.4) | 1.17 (63) |
| Fluent: river | 0.696 (76) | 12 (11.8) | 2.28 (99) |
| Fluent: recipe | 0.112 (7) | 12 (10.9) | 5.17 (100) |
| Fluent: story | 0.186 (5) | 12 (11.2) | 3.95 (100) |
| Fluent: instructions | 0.364 (15) | 12 (11.4) | 2.71 (100) |
| Fluent: market | 0.511 (52) | 12 (11.7) | 2.24 (99) |
| Nonsense string (b) | 0.779 (97) | 0 (1.6) | 3.62 (100) |
| Gaussian (c) | 0.181 (6) | 0 | about 195 |

- Peak positions: every fluent paragraph with no math in it picks 11-12 of the same 20 peak tokens as the true answer. Chance is about 0.8. Excluding token positions 0 and 1 (position 0 is a true peak in 89 of 100 problems) leaves 11-12 shared (`results/refs8b_L31_skip2.txt`). A second overlap route (boolean masks) gives identical counts.
- The question alone, with no solution, reproduces the curve as well as the true solution's own neighbours do (0.903, 12 of 20, height 1.17).
- Peak height is what separates the references: true gold, a wrong problem's gold and the question alone sit at the same height (ratio 1.10-1.17); fluent non-math text gives peaks 2-5 times lower. So the height tracks "math text" vs "other text", not the correct answer.
- The whole-curve shape away from the peaks differs for fluent text (Spearman 0.11-0.70), but the positions of the peaks, which carry the paper's thinking-token claim, do not.

## Question-only and fluent-text controls across layers (8B, layers 4-27)
The same references at the other 7 layers. `kaggle/fluent8b_layers.py` regenerates the 100 traces on Kaggle and scores each layer exactly in float64 against the question text and the five paragraphs (Version 4 of the notebook, 2026-11-28). Analysis: `scripts/fluent_layers.py`, output `results/fluent8b_layers.txt` (per paragraph, with means and the count excluding positions 0-1).

Rerun check: the generated tokens equal the layer sweep's in 100 of 100 problems, and the own curves equal the sweep's at all 7 layers (maximum difference 0.0). So these rows describe the same traces as the layer-sweep table.

| Layer | (a) peaks shared, from the sweep | Question only: Spearman / peaks / height | Fluent x5: Spearman | Fluent x5: peaks shared | Fluent x5: height ratio |
|---|---|---|---|---|---|
| 4 | 13 | 0.756 / 7 / 0.79 | 0.791-0.858 | 11-12 | 1.76-2.06 |
| 8 | 13 | 0.797 / 7.5 / 0.55 | 0.525-0.816 | 8-11 | 2.06-4.06 |
| 12 | 14 | 0.893 / 9 / 0.66 | 0.825-0.906 | 10-13 | 1.12-3.19 |
| 16 | 14 | 0.868 / 11 / 0.59 | 0.759-0.875 | 10-13 | 1.65-2.95 |
| 20 | 14 | 0.757 / 8 / 0.52 | 0.676-0.803 | 10-14 | 1.51-2.64 |
| 23 | 14 | 0.830 / 10 / 0.57 | 0.763-0.897 | 10-14 | 1.01-3.00 |
| 27 | 16 | 0.959 / 13 / 0.92 | 0.945-0.986 | 13-16 | 0.88-3.44 |
| 31 (section above) | 12 | 0.903 / 12 / 1.17 | 0.112-0.696 | 12 | 2.24-5.17 |

Medians over 100 problems; ranges are over the five paragraphs. Height ratio is the true curve's top-20 mean over the reference's; below 1 means the reference's peaks are higher.

- Peak positions: at every layer, every non-math paragraph shares 8-16 of the true curve's 20 peaks (chance about 0.8), and at every layer its best paragraph comes within 0-2 peaks of another problem's solution (a). Excluding positions 0-1 changes any mean by at most 1.1.
- Curve shape: away from layer 31, fluent text also reproduces the whole curve (median Spearman 0.52-0.99; 0.95-0.99 at layer 27). Layer 31, the authors' layer, is where fluent text agrees least.
- Height tracks the kind of text, not the answer. At layers 4, 8, 16, 20 and 31 all five paragraphs give lower peaks than the true solution (ratio 1.5-5.2, against 1.02-1.24 for another problem's solution). At layers 12 and 23 one or two paragraphs come close (1.01-1.12), and at layer 27 two paragraphs (river, market) give peaks as high as the true solution (0.88 and 0.91). The question alone, which contains no solution, gives higher peaks than the true solution at layers 4-27 (ratio 0.52-0.79 at layers 4-23, above 1 in only 4-22 of 100; 0.92 at layer 27, above 1 in 44 of 100). (Corrected 2026-11-28: an earlier version said the height gap was specific to layer 31; an independent check showed it holds at most layers.)

## Question-only and fluent-text controls (1.5B, layer 27)
Same five paragraphs and the question text, through DeepSeek-R1-Distill-Qwen-1.5B on the laptop (`SMOKE=1 N=100 kaggle/refs8b.py`, then `scripts/score_refs.py --layer 27`; output `results/refs15b_L27.txt`, `results/refs15b_L27_skip2.txt`). Gold vectors match the stored 1.5B run (minimum cosine 1.000000) once the same CRLF CSV is used (see Deviations).

| Reference | Spearman with true curve (above 0.5) | Peaks shared of 20 (mean; excluding positions 0-1) | Height ratio (above 1) |
|---|---|---|---|
| Another problem's gold (a) | 0.893 (93) | 12 (11.0; 11.1) | 1.01 (56) |
| Question only | 0.873 (96) | 12 (11.2; 11.3) | 1.09 (80) |
| Fluent: river | 0.593 (72) | 10 (9.5; 9.3) | 1.32 (99) |
| Fluent: recipe | 0.281 (21) | 5 (6.2; 5.8) | 2.38 (100) |
| Fluent: story | 0.459 (43) | 5.5 (6.8; 6.4) | 1.60 (100) |
| Fluent: instructions | 0.493 (49) | 9 (8.7; 8.4) | 1.85 (100) |
| Fluent: market | 0.485 (45) | 6 (7.0; 6.6) | 1.95 (100) |
| Nonsense string (b) | 0.263 (19) | 0 (0.6; 0.6) | 1.30 (97) |
| Gaussian (c) | 0.144 (7) | 0 (1.4; 1.4) | 138 (100) |

- The question alone again matches a solution (0.873, 12 of 20 peaks, height 1.09).
- Fluent text keeps fewer peaks on the smaller model (6-9.5 of 20 against 11-12 on 8B), still about 8-12 times chance (about 0.8), with peaks 1.3-2.4 times lower.
- So on both models the peak positions are largely shared by any fluent text, and shared by any math text about as much as by another problem's solution (12 of 20); height mostly separates math from non-math text, but not the answer.

## Coordinate controls (8B, layer 31; exploratory, added 2026-12-15)

Chosen after the results above, to test the hypothesis in the old "Why this might happen" paragraph. Scripts `scripts/score_perm.py` and `scripts/score_outliers.py`; per-problem curves in `kaggle/perm_run/scores_exact/` and `kaggle/outlier_run/scores_exact/`; summaries in the matching `.txt` files. Metrics as in score_refs.py (medians over 100 problems).

| reference | Spearman with true curve (above 0.5) | peaks shared of 20 | height ratio (above 1) |
|---|---|---|---|
| wrong problem's gold (a100) | 0.937 (100) | 12 | 1.10 (59) |
| true gold, coordinates shuffled (one fixed permutation, seed 20261215) | 0.105 (5) | 1 | 200.80 (100) |
| true gold without the 4 shared outlier coordinates | 0.671 (82) | 15 | 2.05 (100) |
| only the 4 shared outlier coordinates | 0.849 (99) | 4 | 0.77 (25) |

Shared outlier coordinates (in the top 10 by |value| for at least 95 of the 100 gold vectors): 641, 2352, 3773, 4080; the largest |value| is a median 26 times the median |value|. Reading: the curve needs the reference's coordinates aligned with h_t (shuffling removes it); a few large dimensions common to every real hidden state carry its shape, and the remaining coordinates carry the peak positions. Neither needs the correct answer.

## Reading
The result holds on the authors' own 8B model at every one of 8 layers, scored exactly. At their layer 31: another problem's solution reproduces the curve (Spearman 0.94), the peaks, and the thinking-token list. Within this setup, the MI peaks are not specific to the problem's correct answer: swapping in a wrong problem's solution reproduces 12 of the 20 peaks at a similar height (ratio 1.10, IQR 0.77-1.27). The "thinking tokens are information peaks" pattern is reproduced, but the control shows it does not need answer information to appear. The question alone gives the same curve, and a fluent paragraph with no math picks most of the same peak positions at every layer (8-16 of 20, chance about 0.8). Mathematical text gives higher peaks than non-mathematical text at most layers, and a wrong problem's answer gives them just as high as the right one; the question alone, with no solution, gives higher peaks than the true solution at layers 4-27. What the curve reflects is mostly the trace's own hidden states, not information about the answer.

## Deviations and limits
- The first run used a 1.5B model at one layer; the 8B run and the 8-layer sweep cover the paper's DeepSeek-R1-Distill-Llama-8B. Other models in the paper were not rerun.
- CPU float32 instead of GPU bf16, and transformers 5.3.0 instead of 4.46.1.
- Generation stops at 512 tokens, as in the authors' `generate_activation.py`, so most traces are truncated before the answer; this matches their setup and is not a deviation.
- Line endings (found 2026-11-28): the 1.5B runs read the authors' CSV from a Windows git checkout (`repo/`), which converted line endings to CRLF. Of the first 100 rows, 50 gold solutions and 20 problem statements contain `

` where the original has `
`, so those 1.5B prompts and gold vectors differ slightly from the authors' data (1-2 tokens; gold-vector cosine with the LF version down to 0.95). All 8B runs (run1, the sweep, the question-only and fluent references) downloaded the original LF file from GitHub at commit bcee82c9 and are not affected. The 1.5B question-only and fluent references use the same CRLF file as the 1.5B states, so they are consistent with that run.
- The authors load the model without a dtype (float32 by default); the 8B rerun on Kaggle (`kaggle/run8b.py`) uses fp16 because two T4s hold 30 GB.
- 100 training-set problems, greedy decoding, one prompt format.
- The 30-problem pilot step crashed (segfault in `gen.py`, `logs/chain.log`); the 100-problem run covers the same 30 problems and supersedes it. `results/pilot30.txt` is that failed step's traceback, not a result.
- Prior work (checked 2026-11-27):
  - Paper full text (31 pages): no reference-swap control. Its controls are token suppression vs random tokens and reasoning vs base models.
  - ChnQ/MI-Peaks issues #1-#8: none run this control. #7 asks how MI is defined from a single sample (unanswered); #5 asks why layer 23.
  - 78 citing papers (Semantic Scholar): none re-examines the MI measure; they build on it.
  - OpenReview (NeurIPS 2025 poster, forum E1FrjgaG1J): reviewer DDE5 raised the closest concern. They suspected the peaks may be sentence-onset artifacts, and that the MI signal may be "partly driven by artifacts of how unconditioned the answer is". They asked for "a more causally grounded and controlled experiment". The authors answered with token-frequency tables, not with a reference-swap control.
  - pith.science (auto-generated summary) proposes the wrong-answer control but reports no result.
  - So the concern was raised in review and this control was not run, as far as found.

## Reproduce
`bash scripts/run_all.sh` (venv path inside); outputs `results/ext100.txt` and `results/ext100.json`.
