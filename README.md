# MI-Peaks reference-swap control

The MI-Peaks paper (arXiv 2506.02867, NeurIPS 2025) reports that the mutual information between a reasoning model's hidden states and the correct answer spikes at "thinking tokens". This repo tests whether those peaks need the correct answer at all, by swapping the answer for other references and rescoring with the authors' own estimator (computed exactly in float64).

They do not. On the authors' DeepSeek-R1-Distill-Llama-8B, another problem's solution reproduces the curve at all 8 layers tested (median Spearman 0.85-0.98, 12-16 of 20 peaks shared, similar height), the question text alone largely reproduces it (weakest at layers 4 and 8, 7 and 7.5 of 20 peaks), and five non-math English paragraphs pick 8-16 of the same 20 peak positions at every layer (chance about 0.8). Peak height tracks math vs non-math text at most layers, but not the answer: the question alone gives higher median peaks than the true solution at 7 of 8 layers (only narrowly at layer 27, 56 of 100 problems). Full numbers, checks, prior-work search and limits: [RESULTS.md](RESULTS.md).

## Layout
- `scripts/hsic_exact.py`: the authors' HSIC score computed exactly (Taylor features + Woodbury), validated against direct float64.
- `scripts/`: generation, scoring and analysis for the 1.5B local runs; `sweep_layers.py` and `score_refs.py` analyse the 8B runs.
- `kaggle/`: the 8B scripts run on Kaggle (2x T4): `sweep8b.py` (8-layer sweep), `refs8b.py` (question-only and fluent references, scored at layer 31 by `scripts/score_refs.py`), `fluent8b_layers.py` (the same references at layers 4-27, analysed by `scripts/fluent_layers.py`).
- `scripts/score_perm.py`, `scripts/score_outliers.py` (2026-12-15, exploratory): coordinate-shuffle and outlier-coordinate controls at 8B layer 31; curves in `kaggle/perm_run/` and `kaggle/outlier_run/`. Shuffling the reference's coordinates removes the curve; the 4 large coordinates shared by every gold vector carry its shape. `scripts/make_fig_curves.py` draws `paper/fig_curves.pdf` and writes `paper/fig_numbers.tex`.
- `paper/`: `main.tex` (plain draft) and `tmlr/main_tmlr.tex` (anonymous TMLR version) share `body.tex`, `refs.tex` and `numbers.tex`. Every number in the paper is a macro in `numbers.tex`, written by `scripts/paper_numbers.py` from the per-problem curves (it also reads the local-only `data/`, `kaggle/run1/out/` and `kaggle/refs_run/`). Rerun it after any analysis change, then `pdflatex` twice in `paper/` and `paper/tmlr/`.
- `results/`, `scores100_exact/`, `kaggle/run1/scores_exact/`, `kaggle/sweep_run/`, `kaggle/fluent_run/`: per-problem curves and summary tables behind every number in RESULTS.md.

## Not in the repo
Hidden states (`data/`, `kaggle/run1/out/`, about 1.1 GB) and the authors' code checkout (`repo/`, ChnQ/MI-Peaks at bcee82c9). The scripts regenerate the states with greedy decoding; a rerun reproduced the stored gold vectors to cosine 1.000000.

## Reproduce
`PYTHON=<interpreter> bash scripts/run_all.sh` runs the 1.5B chain (default interpreter: `python` on PATH). Packages: numpy, scipy, pandas, torch, transformers (runs used transformers 5.3.0). `scripts/paper_numbers.py` needs only numpy and scipy.

## Before submitting
- Anonymous mirror (2026-12-15): https://anonymous.4open.science/r/mi-peaks-control-E8BF/ (commit 3c30ab2; names redacted; PDF serving off so the named `paper/main.pdf` is not reachable). Both anonymous builds link it. Older note: create the anonymous mirror of this repo and replace the placeholder, then rebuild the PDF.

## NAACL SRW version
`paper/acl/main_acl.tex` is the anonymous ACL short paper for the NAACL 2027 Student Research Workshop (non-archival track; deadline 11 January 2027 AoE). It uses its own condensed text, `paper/acl/body_short.tex`, with the same claims and the same `numbers.tex` macros as `body.tex`, and `paper/acl/refs.bib` (the references of `refs.tex` with DOIs). Style files: `acl.sty` and `acl_natbib.bst` from acl-org/acl-style-files at commit d5adc823, unmodified; `lineno.sty` is CTAN lineno v5.9, vendored because TinyTeX lacks it. Content (both tables included) ends on page 3; the Limitations section and references follow and do not count toward the 4-page limit.

Build:

    cd paper/acl && pdflatex main_acl && bibtex main_acl && pdflatex main_acl && pdflatex main_acl

Left before submitting:
- Done 2026-12-15: `\coderepo` in `main_acl.tex` points at the anonymous mirror.
- Upload proof of student status, due with the paper.
- Submit on OpenReview, mark the paper non-archival (this cannot be changed after acceptance), and complete the forms the venue asks for there.
