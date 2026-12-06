# MI-Peaks reference-swap control

The MI-Peaks paper (arXiv 2506.02867, NeurIPS 2025) reports that the mutual information between a reasoning model's hidden states and the correct answer spikes at "thinking tokens". This repo tests whether those peaks need the correct answer at all, by swapping the answer for other references and rescoring with the authors' own estimator (computed exactly in float64).

They do not. On the authors' DeepSeek-R1-Distill-Llama-8B, another problem's solution reproduces the curve at all 8 layers tested (median Spearman 0.85-0.98, 12-16 of 20 peaks shared, similar height), the question text alone reproduces it, and five non-math English paragraphs pick 8-16 of the same 20 peak positions at every layer (chance about 0.8). Peak height tracks math vs non-math text at most layers, but not the answer: the question alone gives higher peaks than the true solution at 7 of 8 layers. Full numbers, checks, prior-work search and limits: [RESULTS.md](RESULTS.md).

## Layout
- `scripts/hsic_exact.py`: the authors' HSIC score computed exactly (Taylor features + Woodbury), validated against direct float64.
- `scripts/`: generation, scoring and analysis for the 1.5B local runs; `sweep_layers.py` and `score_refs.py` analyse the 8B runs.
- `kaggle/`: the 8B scripts run on Kaggle (2x T4): `sweep8b.py` (8-layer sweep), `refs8b.py` (question-only and fluent references, scored at layer 31 by `scripts/score_refs.py`), `fluent8b_layers.py` (the same references at layers 4-27, analysed by `scripts/fluent_layers.py`).
- `paper/`: `main.tex` (plain draft) and `tmlr/main_tmlr.tex` (anonymous TMLR version) share `body.tex`, `refs.tex` and `numbers.tex`. Every number in the paper is a macro in `numbers.tex`, written by `scripts/paper_numbers.py` from the per-problem curves (it also reads the local-only `data/`, `kaggle/run1/out/` and `kaggle/refs_run/`). Rerun it after any analysis change, then `pdflatex` twice in `paper/` and `paper/tmlr/`.
- `results/`, `scores100_exact/`, `kaggle/run1/scores_exact/`, `kaggle/sweep_run/`, `kaggle/fluent_run/`: per-problem curves and summary tables behind every number in RESULTS.md.

## Not in the repo
Hidden states (`data/`, `kaggle/run1/out/`, about 1.1 GB) and the authors' code checkout (`repo/`, ChnQ/MI-Peaks at bcee82c9). The scripts regenerate the states with greedy decoding; a rerun reproduced the stored gold vectors to cosine 1.000000.

## Reproduce
`PYTHON=<interpreter> bash scripts/run_all.sh` runs the 1.5B chain (default interpreter: `python` on PATH). Packages: numpy, scipy, pandas, torch, transformers (runs used transformers 5.3.0). `scripts/paper_numbers.py` needs only numpy and scipy.

## Before submitting
- `paper/tmlr/main_tmlr.tex` still links `https://anonymous.4open.science/r/PLACEHOLDER` (the `\coderepo` macro). Create the anonymous mirror of this repo and replace the placeholder, then rebuild the PDF.
