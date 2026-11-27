"""Analysis. Peak rule = the authors' notebook: indices of the 20 largest values of the MI curve (top-20)."""
import argparse, collections, json
import numpy as np
from scipy.stats import spearmanr, pearsonr, hypergeom
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--scores", required=True)
ap.add_argument("--n", type=int, required=True); ap.add_argument("--a_key", required=True)
ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
ap.add_argument("--out", required=True)
ap.add_argument("--der_n", type=int, required=True, help="size used for the derangement of the a-control (30 for a30, 100 for a100)")
a = ap.parse_args()
K = 20
tok = AutoTokenizer.from_pretrained(a.model)
rng = np.random.default_rng(0)
ctrl = {"a": a.a_key, "b": "b", "c": "c"}

def chance_jaccard(n, k=K):
    k = min(k, n); i = np.arange(0, k + 1)
    return float((hypergeom.pmf(i, n, k, k) * i / (2 * k - i)).sum())
def boot(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    bs = [rng.choice(v, len(v)).mean() for _ in range(10000)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)
def summ(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    m, lo, hi, n = boot(v)
    return dict(n=n, median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)), mean=m, ci_lo=lo, ci_hi=hi)
def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
DER = derangement(a.der_n, 0)
def cos(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())

M = collections.defaultdict(lambda: collections.defaultdict(list))
tokc = {"true": collections.Counter(), "a": collections.Counter(), "true_in": collections.Counter(), "a_in": collections.Counter()}
for i in range(a.n):
    S = np.load(f"{a.scores}/s{i:03d}.npz"); D = np.load(f"{a.data}/p{i:03d}.npz")
    own = S["own"]; n = len(own); gen = D["gen"]; assert len(gen) == n, (i, len(gen), n)
    pos = np.arange(n); l2 = S["l2"]
    M["n_tokens"]["all"].append(n)
    M["tokstat"]["own_vs_l2_spearman"].append(spearmanr(own, l2)[0])
    M["tokstat"]["own_vs_l2_pearson"].append(pearsonr(own, l2)[0])
    M["tokstat"]["own_vs_pos_spearman"].append(spearmanr(own, pos)[0])
    M["tokstat"]["own_vs_pos_pearson"].append(pearsonr(own, pos)[0])
    M["own_cv"]["all"].append(own.std() / abs(own.mean()))
    g = D["gold"]; gp = np.load(f"{a.data}/p{int(DER[i]):03d}.npz")["gold"]
    M["vec"]["cos_gold_vs_a_gold"].append(cos(g, gp)); M["vec"]["cos_gold_vs_nonsense"].append(cos(g, D["nonsense"]))
    M["vec"]["cos_gold_vs_mean_reps"].append(cos(g, D["reps_mean"] if "reps_mean" in D.files else D["reps"].mean(0)))
    M["vec"]["gold_l2"].append(float(np.linalg.norm(g))); M["vec"]["gold_std"].append(float(g.std()))
    P = top(own)
    for cn, key in ctrl.items():
        c = S[key]
        M[cn]["spearman"].append(spearmanr(own, c)[0]); M[cn]["pearson"].append(pearsonr(own, c)[0])
        Q = top(c); j = len(P & Q) / len(P | Q)
        M[cn]["jaccard"].append(j); M[cn]["jaccard_chance"].append(chance_jaccard(n))
        M[cn]["overlap_frac"].append(len(P & Q) / K)
        M[cn]["peak_height_ratio_mean_top20"].append(own[list(P)].mean() / c[list(Q)].mean())
        M[cn]["peak_height_ratio_max"].append(own.max() / c.max())
        M[cn]["mean_level_ratio"].append(own.mean() / c.mean())
        M[cn]["ctrl_vs_l2_spearman"].append(spearmanr(c, l2)[0])
    for (x, y) in (("a", "b"), ("a", "c"), ("b", "c")):
        M["ctrlpair_" + x + y]["spearman"].append(spearmanr(S[ctrl[x]], S[ctrl[y]])[0])
    for name, c in (("true", own), ("a", S[a.a_key])):
        for t in sorted(top(c)):
            tokc[name][int(gen[t])] += 1          # authors' alignment: generated token at the same index
            tokc[name + "_in"][int(gen[t - 1]) if t > 0 else -1] += 1  # token whose hidden state is at that index
out = {k: {m: summ(v) for m, v in d.items()} for k, d in M.items()}
dec = lambda c: [(tok.decode([t]) if t >= 0 else "<prompt-last>", n) for t, n in c.most_common(20)]
out["tokens"] = {k: dec(c) for k, c in tokc.items()}
out["tokens_overlap_top20_true_vs_a"] = len({t for t, _ in tokc["true"].most_common(20)} & {t for t, _ in tokc["a"].most_common(20)})
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
for k, d in out.items():
    if k.startswith("tokens"): continue
    for m, s in d.items(): print(f"{k:14s}{m:30s} n={s['n']} med={s['median']:.3f} IQR[{s['q1']:.3f},{s['q3']:.3f}] mean={s['mean']:.3f} CI[{s['ci_lo']:.3f},{s['ci_hi']:.3f}]")
for k, v in out["tokens"].items(): print(k, v)
print("top20 token set overlap true vs a:", out["tokens_overlap_top20_true_vs_a"])
