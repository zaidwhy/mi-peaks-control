"""Outlier-coordinate control (8B, layer 31), exploratory: do a few shared large coordinates carry the curve?

The coordinate-shuffle control (score_perm.py) shows the curve needs g's coordinates aligned with h_t's.
Every gold vector has the same few very large coordinates. Here "shared outliers" are the coordinates
that are in the top 10 by |value| for at least 95 of the 100 gold vectors (chosen from the data, before
scoring). Two references per problem: g with those coordinates set to 0 ("no_outliers"), and g with only
those coordinates kept and every other coordinate set to 0 ("outliers_only").
"""
import argparse, os, sys, time
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from hsic_exact import factor, pxy

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="kaggle/run1/out")
ap.add_argument("--exact", default="kaggle/run1/scores_exact")
ap.add_argument("--out", default="kaggle/outlier_run/scores_exact")
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
K = 20

golds = np.stack([np.load(f"{a.data}/p{i:03d}.npz")["gold"] for i in range(a.n)])
counts = Counter(np.argsort(-np.abs(golds), axis=1)[:, :10].ravel().tolist())
shared = sorted(d for d, c in counts.items() if c >= 0.95 * a.n)
print("shared outlier coordinates:", shared, flush=True)

for i in range(a.n):
    f = f"{a.out}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); reps = np.load(f"{a.data}/p{i:03d}.npz")["reps"]; g = golds[i]
    no_out = g.copy(); no_out[shared] = 0
    only = np.zeros_like(g); only[shared] = g[shared]
    fys = {"no_outliers": factor(no_out), "outliers_only": factor(only)}
    res = {k: np.zeros(len(reps)) for k in fys}
    for t in range(len(reps)):
        fx = factor(reps[t])
        for k in fys: res[k][t] = pxy(fx, fys[k])
    np.savez(f, **res); print(f"s{i:03d} {time.time()-t0:.0f}s", flush=True)

def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())
rows = {k: {"sp": [], "ov": [], "ht": []} for k in ("a100", "no_outliers", "outliers_only")}
for i in range(a.n):
    E = np.load(f"{a.exact}/s{i:03d}.npz"); S = np.load(f"{a.out}/s{i:03d}.npz"); own = E["own"]; P = top(own)
    for k in rows:
        c = E[k] if k in E.files else S[k]; Q = top(c)
        rows[k]["sp"].append(spearmanr(own, c)[0]); rows[k]["ov"].append(len(P & Q))
        rows[k]["ht"].append(own[list(P)].mean() / c[list(Q)].mean())
lines = [f"layer 31, {a.n} problems, shared outlier coordinates {shared}, medians | reference | Spearman with true curve (above 0.5) | peaks shared of 20 | height ratio (above 1)"]
for k in rows:
    sp, ov, ht = (np.asarray(rows[k][m]) for m in ("sp", "ov", "ht"))
    lines.append(f"{k} | {np.median(sp):.3f} ({int((sp > 0.5).sum())}) | {np.median(ov):.0f} | {np.median(ht):.2f} ({int((ht > 1).sum())})")
open(a.out + ".txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
