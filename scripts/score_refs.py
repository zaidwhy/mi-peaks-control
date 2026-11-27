"""Fluent-text control, step 2 (laptop): score the refs8b.py vectors against run1's saved layer-31 states.

References per problem: its own question text ("problem") and five non-math paragraphs ("fluent0".."fluent4").
Each is compared with the true curve (gold solution, kaggle/run1/scores_exact) by the same metrics as
sweep_layers.py. Before scoring, the rerun's gold vectors must match run1's (else the GPU run differs).
"""
import argparse, os, sys, time
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from hsic_exact import factor, pxy

ap = argparse.ArgumentParser()
ap.add_argument("--refs", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--exact", required=True, help="run1 exact scores (own, a100, b, c)")
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--layer", type=int, default=31, help="layer of the saved states in --data (31 for 8B run1, 27 for the 1.5B run)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
K, L = 20, a.layer
R = np.load(a.refs)

cosines = []
for i in range(a.n):
    g = np.load(f"{a.data}/p{i:03d}.npz")["gold"]; r = R[f"L{L}_gold"][i]
    cosines.append(float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r))))
print(f"rerun gold vs run1 gold, layer {L}: min cosine {min(cosines):.6f}", flush=True)
assert min(cosines) > 0.999, "the Kaggle rerun does not reproduce run1's gold vectors"

for i in range(a.n):
    f = f"{a.out}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); reps = np.load(f"{a.data}/p{i:03d}.npz")["reps"]
    ys = {"problem": R[f"L{L}_problem"][i], **{f"fluent{j}": v for j, v in enumerate(R[f"L{L}_fluent"])}}
    fy = {k: factor(v) for k, v in ys.items()}
    res = {k: np.zeros(len(reps)) for k in ys}
    for t in range(len(reps)):
        fx = factor(reps[t])
        for k in ys: res[k][t] = pxy(fx, fy[k])
    np.savez(f, **res); print(f"s{i:03d} {time.time()-t0:.0f}s", flush=True)

def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())
names = ["a100", "b", "c", "problem"] + [f"fluent{j}" for j in range(len(R[f"L{L}_fluent"]))]
rows = {k: {"sp": [], "ov": [], "ht": []} for k in names}
for i in range(a.n):
    E = np.load(f"{a.exact}/s{i:03d}.npz"); S = np.load(f"{a.out}/s{i:03d}.npz"); own = E["own"]; P = top(own)
    for k in names:
        c = E[k] if k in E.files else S[k]; Q = top(c)
        rows[k]["sp"].append(spearmanr(own, c)[0]); rows[k]["ov"].append(len(P & Q))
        rows[k]["ht"].append(own[list(P)].mean() / c[list(Q)].mean())
lines = [f"layer {L}, {a.n} problems, medians | reference | Spearman with true curve (above 0.5) | peaks shared of 20 | height ratio (above 1)"]
for k in names:
    sp, ov, ht = (np.asarray(rows[k][m]) for m in ("sp", "ov", "ht"))
    lines.append(f"{k} | {np.median(sp):.3f} ({int((sp > 0.5).sum())}) | {np.median(ov):.0f} | {np.median(ht):.2f} ({int((ht > 1).sum())})")
lines.append("fluent token counts " + str(R["fluent_ntok"].tolist()) + "; gold solution tokens median " + str(int(np.median(R["gold_ntok"]))))
open(a.out + ".txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
