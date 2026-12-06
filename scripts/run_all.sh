#!/bin/bash
# Full chain, run from the repo root. Sequential on purpose (RAM is tight: generation alone holds ~6 GB).
# Python: set PYTHON to the interpreter to use (default: python on PATH), e.g. PYTHON=.venv/Scripts/python.exe.
# Packages: numpy, scipy, pandas, torch, transformers (our runs used transformers 5.3.0; the authors used 4.46).
#   pip install numpy scipy pandas torch transformers==5.3.0
# Needs the authors' code at repo/ (ChnQ/MI-Peaks, commit bcee82c9) for the data CSV and mi_estimators.py.
PY="${PYTHON:-python}"
mkdir -p logs results
# wait for an already-running pilot generation process, if any (PID passed as $1)
if [ -n "$1" ]; then while tasklist //FI "PID eq $1" 2>/dev/null | grep -q "$1"; do sleep 30; done; fi
# 1. pilot generation (first 30 problems of math_train_12k.csv); resumable
"$PY" -X utf8 scripts/gen.py --n 30 --csv repo/src/data/math_train_12k.csv --out data >> logs/gen30.log 2>&1
# 2. pilot scoring + analysis (derangement over the 30 pilot problems)
"$PY" -X utf8 scripts/score.py --repo_src repo/src --data data --out scores --n 30 --part 0/1 >> logs/score30.log 2>&1
"$PY" -X utf8 scripts/analyze.py --data data --scores scores --n 30 --a_key a30 --der_n 30 --out results/pilot30.json > results/pilot30.txt 2>&1
# 3. extension to 100 problems (same settings), then score + analyze with derangement over 100
"$PY" -X utf8 scripts/gen.py --n 100 --csv repo/src/data/math_train_12k.csv --out data >> logs/gen100.log 2>&1
"$PY" -X utf8 scripts/score.py --repo_src repo/src --data data --out scores100 --n 100 --part 0/1 >> logs/score100.log 2>&1
"$PY" -X utf8 scripts/analyze.py --data data --scores scores100 --n 100 --a_key a100 --der_n 100 --out results/ext100.json > results/ext100.txt 2>&1
echo CHAIN_DONE
