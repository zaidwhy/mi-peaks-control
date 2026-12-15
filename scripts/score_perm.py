"""Permuted-coordinate control (8B, layer 31): is the MI curve a property of the reasoning states alone?

The estimator pairs coordinate j of h_t with coordinate j of the reference g. Shuffling g's coordinates
(one fixed permutation for every problem) keeps g's values and breaks that pairing. If the true curve's
peaks and shape survive the shuffle, they come from h_t, not from any relation between h_t and g.
Scores are resumable per problem in --out; the summary uses the metrics of score_refs.py.
"""
import argparse, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from hsic_exact import factor, pxy

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="kaggle/run1/out")
ap.add_argument("--exact", default="kaggle/run1/scores_exact")
ap.add_argument("--out", default="kaggle/perm_run/scores_exact")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=20261215)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
K = 20
perm = np.random.default_rng(a.seed).permutation(4096)

for i in range(a.n):
    f = f"{a.out}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); z = np.load(f"{a.data}/p{i:03d}.npz"); reps, gold = z["reps"], z["gold"]
    fy = factor(gold[perm]); res = np.zeros(len(reps))
    for t in range(len(reps)): res[t] = pxy(factor(reps[t]), fy)
    np.savez(f, perm_gold=res); print(f"s{i:03d} {time.time()-t0:.0f}s", flush=True)

def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())
rows = {k: {"sp": [], "ov": [], "ht": []} for k in ("a100", "perm_gold")}
for i in range(a.n):
    E = np.load(f"{a.exact}/s{i:03d}.npz"); S = np.load(f"{a.out}/s{i:03d}.npz"); own = E["own"]; P = top(own)
    for k in rows:
        c = E[k] if k in E.files else S[k]; Q = top(c)
        rows[k]["sp"].append(spearmanr(own, c)[0]); rows[k]["ov"].append(len(P & Q))
        rows[k]["ht"].append(own[list(P)].mean() / c[list(Q)].mean())
lines = [f"layer 31, {a.n} problems, permutation seed {a.seed}, medians | reference | Spearman with true curve (above 0.5) | peaks shared of 20 | height ratio (above 1)"]
for k in rows:
    sp, ov, ht = (np.asarray(rows[k][m]) for m in ("sp", "ov", "ht"))
    lines.append(f"{k} | {np.median(sp):.3f} ({int((sp > 0.5).sum())}) | {np.median(ov):.0f} | {np.median(ht):.2f} ({int((ht > 1).sum())})")
open(a.out + ".txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
