"""Question-only and fluent-text control per layer for the 8B run of kaggle/fluent8b_layers.py.

Rerun check first: each problem's generated tokens and own curve must match the layer sweep (kaggle/sweep_run),
so the two Kaggle runs describe the same traces. Metrics as in sweep_layers.py; peaks are top-20 by value.
"""
import argparse
import numpy as np
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--fluent", required=True); ap.add_argument("--sweep", required=True)
ap.add_argument("--n", type=int, default=100); ap.add_argument("--out", required=True)
a = ap.parse_args()
K, LAYERS = 20, [4, 8, 12, 16, 20, 23, 27]
REFS = ["problem"] + [f"fluent{j}" for j in range(5)]

def top(c, skip=0): return set((np.argsort(-c[skip:], kind="stable")[:K] + skip).tolist())

F = [np.load(f"{a.fluent}/p{i:03d}.npz") for i in range(a.n)]
S = [np.load(f"{a.sweep}/p{i:03d}.npz") for i in range(a.n)]
gen_same = sum(int(np.array_equal(f["gen"], s["gen"])) for f, s in zip(F, S))
own_diff = max(float(np.abs(f[f"L{L}_own"] - s[f"L{L}_own"]).max()) for f, s in zip(F, S) for L in LAYERS
               if len(f["gen"]) == len(s["gen"]))
lines = [f"rerun check: generated tokens identical in {gen_same} of {a.n}; max own-curve difference vs sweep {own_diff:.1e}",
         "layer | reference | Spearman with true curve (above 0.5) | peaks shared of 20 (mean; excluding positions 0-1) | height ratio (above 1)"]
for L in LAYERS:
    for k in REFS:
        sp, ov, ov2, ht = [], [], [], []
        for f in F:
            own, c = f[f"L{L}_own"], f[f"L{L}_{k}"]; P, Q = top(own), top(c)
            sp.append(spearmanr(own, c)[0]); ov.append(len(P & Q)); ov2.append(len(top(own, 2) & top(c, 2)))
            ht.append(own[list(P)].mean() / c[list(Q)].mean())
        sp, ov, ov2, ht = map(np.asarray, (sp, ov, ov2, ht))
        lines.append(f"{L} | {k} | {np.median(sp):.3f} ({int((sp > 0.5).sum())}) | {np.median(ov):.0f} ({ov.mean():.1f}; {ov2.mean():.1f}) | "
                     f"{np.median(ht):.2f} ({int((ht > 1).sum())})")
open(a.out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
