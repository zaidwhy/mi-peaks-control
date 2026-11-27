"""Per-layer reference-swap result for the 8B sweep (kaggle/sweep8b.py output).

Same metrics and peak rule as analyze.py (top-20 by value). A second route recomputes
Spearman as Pearson on hand-made ranks and the overlap with argpartition, sharing no call with route one.
"""
import argparse, json
import numpy as np
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", required=True); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", required=True)
a = ap.parse_args()
K, LAYERS, CTRL = 20, [4, 8, 12, 16, 20, 23, 27, 31], {"a": "a100", "b": "b", "c": "c"}

def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())
def ranks(v):
    r = np.empty(len(v)); r[np.argsort(v, kind="stable")] = np.arange(len(v)); return r
def spearman2(x, y):
    rx, ry = ranks(x), ranks(y); return float(np.corrcoef(rx, ry)[0, 1])
def overlap2(x, y):
    return len(np.intersect1d(np.argpartition(-x, K)[:K], np.argpartition(-y, K)[:K]))

files = [np.load(f"{a.sweep}/p{i:03d}.npz") for i in range(a.n)]
report = {}
for L in LAYERS:
    row = {"own_vs_l2_spearman": [], "own_mean": [], "cos_gold_a": []}
    for cn in CTRL:
        row.update({f"{cn}_spearman": [], f"{cn}_overlap": [], f"{cn}_height": [], f"{cn}_spearman2": [], f"{cn}_overlap2": []})
    for D in files:
        own = D[f"L{L}_own"]
        row["own_vs_l2_spearman"].append(spearmanr(own, D[f"L{L}_l2"])[0])
        row["own_mean"].append(own.mean()); row["cos_gold_a"].append(float(D[f"L{L}_cos_gold_a"]))
        P = top(own)
        for cn, key in CTRL.items():
            c = D[f"L{L}_{key}"]; Q = top(c)
            row[f"{cn}_spearman"].append(spearmanr(own, c)[0])
            row[f"{cn}_overlap"].append(len(P & Q))
            row[f"{cn}_height"].append(own[list(P)].mean() / c[list(Q)].mean())
            row[f"{cn}_spearman2"].append(spearman2(own, c)); row[f"{cn}_overlap2"].append(overlap2(own, c))
    s = {}
    for k, v in row.items():
        v = np.asarray(v, dtype=float)
        s[k] = dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))
    s["a_spearman_gt_0.5"] = int((np.asarray(row["a_spearman"]) > 0.5).sum())
    s["a_height_gt_1"] = int((np.asarray(row["a_height"]) > 1).sum())
    s["route2_max_spearman_diff"] = max(abs(x - y) for cn in CTRL for x, y in zip(row[f"{cn}_spearman"], row[f"{cn}_spearman2"]))
    s["route2_overlap_mismatches"] = sum(int(x != y) for cn in CTRL for x, y in zip(row[f"{cn}_overlap"], row[f"{cn}_overlap2"]))
    report[L] = s

json.dump(report, open(a.out + ".json", "w"), indent=1)
hdr = "layer | a: spearman (>0.5 of 100) | a: peaks shared | a: height ratio (>1 of 100) | b: spearman | b: peaks | b: height | c: spearman | c: height | own vs L2 | cos gold-a | route2 max diff, overlap mismatches"
lines = [hdr]
for L, s in report.items():
    m = lambda k: s[k]["median"]
    lines.append(f"{L} | {m('a_spearman'):.3f} ({s['a_spearman_gt_0.5']}) | {m('a_overlap'):.0f} | {m('a_height'):.2f} ({s['a_height_gt_1']}) | "
                 f"{m('b_spearman'):.3f} | {m('b_overlap'):.0f} | {m('b_height'):.2f} | {m('c_spearman'):.3f} | {m('c_height'):.1f} | "
                 f"{m('own_vs_l2_spearman'):.2f} | {m('cos_gold_a'):.2f} | {s['route2_max_spearman_diff']:.1e}, {s['route2_overlap_mismatches']}")
open(a.out + ".txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
