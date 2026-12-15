"""Write paper/numbers.tex: one \\newcommand per number in paper/main.tex, recomputed from saved artifacts.

Every past mismatch in the paper was a hand-copied number, so the paper reads its numbers from here.
Inputs are the rawest saved outputs (per-problem score curves, not the summary .txt files):
  kaggle/run1/scores_exact/s*.npz   8B layer 31: true curve, (a) a100, (b), (c), L2 norm
  results/refs8b_L31/s*.npz         8B layer 31: (d) question and (e) five paragraphs
  kaggle/sweep_run/sweep/p*.npz     8B layers 4-31: true curve, (a), (b), (c), L2 norm, gold cosine, tokens
  kaggle/fluent_run/p*.npz          8B layers 4-27: true curve, (d), (e), tokens
  scores100_exact/s*.npz            1.5B layer 27, exact: true curve, (a), (b), (c)
  scores100/s*.npz                  1.5B layer 27, float32 (authors' code)
  results/refs15b_L27/s*.npz        1.5B layer 27: (d), (e)
  results/diag_f32_8b_full.npy      8B float32 vs exact, rows (problem, token, float32, exact)
  results/check_exact.txt           exact estimator vs direct float64 (the script saved only this text)
Local only (gitignored, regenerable by the scripts named in RESULTS.md):
  kaggle/run1/out/p*.npz, kaggle/refs_run/refs.npz, data/p*.npz, kaggle/refs15b_run/refs.npz
Metrics match sweep_layers.py / score_refs.py: Spearman (scipy), top-20 by value with a stable sort,
height ratio = mean of the true curve's top 20 over the reference's top 20, medians over problems.
Categorical claims in the text (which layers, how many paragraphs) are asserted here; the script stops
if the data no longer supports them.

Usage: python scripts/paper_numbers.py   (from the repo root; writes paper/numbers.tex)
"""
import collections, inspect, math, os, re, sys
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hsic_exact import factor  # noqa: E402  (estimator constants come from the code that scored)

def P(*a): return os.path.join(ROOT, *a)

K, N = 20, 100
LAYERS = [4, 8, 12, 16, 20, 23, 27, 31]
LNAME = {4: "Four", 8: "Eight", 12: "Twelve", 16: "Sixteen", 20: "Twenty", 23: "TwentyThree", 27: "TwentySeven", 31: "ThirtyOne"}
PARAS = ["River", "Recipe", "Story", "Instr", "Market"]  # fluent0..fluent4, order of kaggle/refs8b.py
REFS = {"Wrong": "a100", "Nonsense": "b", "Gauss": "c", "Question": "problem",
        **{p: f"fluent{j}" for j, p in enumerate(PARAS)}}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen twenty".split()

macros = collections.OrderedDict()
def put(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in macros, name
    macros[name] = str(value)

def fx(x, nd): return f"{x:.{nd}f}"
def fhalf(x):  # medians of integer counts: 12 or 7.5
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"
def ftrim(x, nd):  # 0.00 -> 0, 0.44 -> 0.44
    s = f"{x:.{nd}f}"; return s.rstrip("0").rstrip(".") if "." in s else s
def fsci(x):  # 1.8e-12 -> 1.8 \times 10^{-12}
    m, e = f"{x:.1e}".split("e"); return rf"{m} \times 10^{{{int(e)}}}"
def word(n): return WORDS[int(n)]

def top(c): return set(np.argsort(-c, kind="stable")[:K].tolist())
def stats(own_list, ref_list):
    sp, ov, ht = [], [], []
    for own, c in zip(own_list, ref_list):
        Pk, Q = top(own), top(c)
        sp.append(spearmanr(own, c)[0]); ov.append(len(Pk & Q)); ht.append(own[list(Pk)].mean() / c[list(Q)].mean())
    sp, ov, ht = map(np.asarray, (sp, ov, ht))
    return dict(sp=float(np.median(sp)), spn=int((sp > 0.5).sum()), pk=float(np.median(ov)), pkmean=float(ov.mean()),
                ht=float(np.median(ht)), htq1=float(np.percentile(ht, 25)), htq3=float(np.percentile(ht, 75)),
                htn=int((ht > 1).sum()), htl=int((ht < 1).sum()))

# ---------- load 8B curves ----------
R1 = [np.load(P("kaggle/run1/scores_exact", f"s{i:03d}.npz")) for i in range(N)]
REF31 = [np.load(P("results/refs8b_L31", f"s{i:03d}.npz")) for i in range(N)]
SW = [np.load(P("kaggle/sweep_run/sweep", f"p{i:03d}.npz")) for i in range(N)]
FL = [np.load(P("kaggle/fluent_run", f"p{i:03d}.npz")) for i in range(N)]

def curve(L, key, i):
    if L == 31:
        return R1[i][key] if key in ("own", "a100", "b", "c", "l2") else REF31[i][key]
    if key in ("a100", "b", "c", "l2"): return SW[i][f"L{L}_{key}"]
    return FL[i][f"L{L}_{key}"]

S = {}  # S[L][ref] -> stats
for L in LAYERS:
    owns = [curve(L, "own", i) for i in range(N)]
    S[L] = {r: stats(owns, [curve(L, k, i) for i in range(N)]) for r, k in REFS.items()}
    S[L]["l2"] = float(np.median([spearmanr(owns[i], curve(L, "l2", i))[0] for i in range(N)]))
    S[L]["cos"] = float(np.median([float(SW[i][f"L{L}_cos_gold_a"]) for i in range(N)]))
    for r in REFS:
        s, nm = S[L][r], f"L{LNAME[L]}{r}"
        put(nm + "Sp", fx(s["sp"], 3)); put(nm + "SpN", s["spn"]); put(nm + "Pk", fhalf(s["pk"]))
        put(nm + "Ht", fx(s["ht"], 2)); put(nm + "HtN", s["htn"])
    put(f"L{LNAME[L]}GaussHtRound", f"{S[L]['Gauss']['ht']:.0f}")
    put(f"L{LNAME[L]}NormSp", fx(S[L]["l2"], 2))

# Layer 31 from the sweep must give the same rounded table as run1 (same traces, curves equal to ~1e-12).
for r in ("Wrong", "Nonsense", "Gauss"):
    owns = [SW[i]["L31_own"] for i in range(N)]
    s2 = stats(owns, [SW[i][f"L31_{REFS[r]}"] for i in range(N)])
    for m, nd in (("sp", 3), ("ht", 2)):
        assert fx(s2[m], nd) == fx(S[31][r][m], nd), (r, m)
    assert s2["pk"] == S[31][r]["pk"] and s2["spn"] == S[31][r]["spn"]

lens8 = np.array([len(R1[i]["own"]) for i in range(N)])
chance8 = float(np.mean(K * K / lens8))
put("NProblems", N); put("MaxNewTokens", int(lens8.max()))
put("NEarlyStop", int((lens8 < lens8.max()).sum())); put("NEarlyStopWord", word((lens8 < lens8.max()).sum()))
put("ChanceOverlap", fx(chance8, 1))

# ---------- layer-31 extras ----------
put("LThirtyOneWrongHtQOne", fx(S[31]["Wrong"]["htq1"], 2)); put("LThirtyOneWrongHtQThree", fx(S[31]["Wrong"]["htq3"], 2))

# Most frequent peak tokens, true vs (a): same counting as analyze.py (token at the peak index, Counter order).
tc = {"true": collections.Counter(), "a": collections.Counter()}
for i in range(N):
    gen = SW[i]["gen"]
    for name, c in (("true", R1[i]["own"]), ("a", R1[i]["a100"])):
        for t in sorted(top(c)): tc[name][int(gen[t])] += 1
put("PeakTokenListShared", len({t for t, _ in tc["true"].most_common(K)} & {t for t, _ in tc["a"].most_common(K)}))

# ---------- (a) across layers ----------
wr = [S[L]["Wrong"] for L in LAYERS]
put("WrongSpMin", fx(min(s["sp"] for s in wr), 2)); put("WrongSpMax", fx(max(s["sp"] for s in wr), 2))
put("WrongSpNMin", min(s["spn"] for s in wr)); put("WrongSpNMax", max(s["spn"] for s in wr))
put("WrongPkMin", fhalf(min(s["pk"] for s in wr))); put("WrongPkMax", fhalf(max(s["pk"] for s in wr)))
hmin, hmax = fx(min(s["ht"] for s in wr), 2), fx(max(s["ht"] for s in wr), 2)
put("WrongHtMin", hmin); put("WrongHtMax", hmax)
put("WrongHtPctMin", round((float(hmin) - 1) * 100)); put("WrongHtPctMax", round((float(hmax) - 1) * 100))

# ---------- (d) question across layers ----------
q = {L: S[L]["Question"] for L in LAYERS}
put("QSpMin", fx(min(s["sp"] for s in q.values()), 2)); put("QSpMax", fx(max(s["sp"] for s in q.values()), 2))
put("QPkMin", fhalf(min(s["pk"] for s in q.values()))); put("QPkMax", fhalf(max(s["pk"] for s in q.values())))
qhigher = [L for L in LAYERS if q[L]["ht"] < 1]
assert qhigher == [4, 8, 12, 16, 20, 23, 27], qhigher  # text: "layers 4--27", "only at layer 31 lower"
put("QHigherLayersWord", word(len(qhigher))); put("NLayersWord", word(len(LAYERS)))
early = [4, 8, 12, 16, 20, 23]
put("QHtEarlyMin", fx(min(q[L]["ht"] for L in early), 2)); put("QHtEarlyMax", fx(max(q[L]["ht"] for L in early), 2))
put("QHtLowerMin", fx(min(q[L]["ht"] for L in qhigher), 2)); put("QHtLowerMax", fx(max(q[L]["ht"] for L in qhigher), 2))
# Per problem: in how many problems the question's peaks are higher (height ratio below 1). Text: strong at 4-23,
# near even at 27 (a median statement there, not a per-problem one).
put("QHtLowNEarlyMin", min(q[L]["htl"] for L in early)); put("QHtLowNEarlyMax", max(q[L]["htl"] for L in early))
put("LTwentySevenQuestionHtLowN", q[27]["htl"])
assert min(q[L]["htl"] for L in early) > 0.75 * N and q[27]["htl"] < 0.6 * N

# ---------- (e) paragraphs ----------
para = {L: [S[L][p] for p in PARAS] for L in LAYERS}
allpk = [s["pk"] for L in LAYERS for s in para[L]]
put("ParaPkMin", fhalf(min(allpk))); put("ParaPkMax", fhalf(max(allpk)))
put("ParaTimesChanceMinWord", word(round(min(allpk) / chance8))); put("ParaTimesChanceMaxWord", word(round(max(allpk) / chance8)))
off31 = [s["sp"] for L in LAYERS if L != 31 for s in para[L]]
put("ParaSpOffMin", fx(min(off31), 2)); put("ParaSpOffMax", fx(max(off31), 2))
for L in LAYERS:
    sp = [s["sp"] for s in para[L]]; pk = [s["pk"] for s in para[L]]
    put(f"L{LNAME[L]}ParaSpMin", fx(min(sp), 2)); put(f"L{LNAME[L]}ParaSpMax", fx(max(sp), 2))
    lo, hi = fhalf(min(pk)), fhalf(max(pk))
    put(f"L{LNAME[L]}ParaPkRange", lo if lo == hi else f"{lo}--{hi}")
# Height: "all five ... at layers 4, 8, 16, 20 and 31"; "layer 27, two paragraphs (river, market) as high";
# "layers 12 and 23, one or two paragraphs come close". Close = rounded ratio below 1.5.
low = [4, 8, 16, 20, 31]
lowh = [s["ht"] for L in low for s in para[L]]
assert all(float(fx(h, 1)) >= 1.5 for h in lowh)
assert all(min(s["ht"] for s in para[L]) < 1.5 for L in LAYERS if L not in low)
put("ParaHtLowMin", fx(min(lowh), 1)); put("ParaHtLowMax", fx(max(lowh), 1))
assert [p for p in PARAS if S[27][p]["ht"] < 1] == ["River", "Market"]
close = {L: [S[L][p]["ht"] for p in PARAS if S[L][p]["ht"] < 1.5] for L in (12, 23)}
assert all(min(v) >= 1 for v in close.values())
put("CloseCountMinWord", word(min(len(v) for v in close.values()))); put("CloseCountMaxWord", word(max(len(v) for v in close.values())))
put("CloseHtMin", fx(min(min(v) for v in close.values()), 2)); put("CloseHtMax", fx(max(max(v) for v in close.values()), 2))

# ---------- (c) Gaussian and L2 norm across layers ----------
put("GaussSpMin", fx(min(S[L]["Gauss"]["sp"] for L in LAYERS), 2)); put("GaussSpMax", fx(max(S[L]["Gauss"]["sp"] for L in LAYERS), 2))
put("GaussPkMin", fhalf(min(S[L]["Gauss"]["pk"] for L in LAYERS))); put("GaussPkMax", fhalf(max(S[L]["Gauss"]["pk"] for L in LAYERS)))
put("NormSpMin", fx(min(S[L]["l2"] for L in LAYERS), 2)); put("NormSpMax", fx(max(S[L]["l2"] for L in LAYERS), 2))
put("CosGoldMin", fx(min(S[L]["cos"] for L in LAYERS), 2)); put("CosGoldMax", fx(max(S[L]["cos"] for L in LAYERS), 2))

# ---------- 1.5B, layer 27 ----------
E15 = [np.load(P("scores100_exact", f"s{i:03d}.npz")) for i in range(N)]
F15 = [np.load(P("scores100", f"s{i:03d}.npz")) for i in range(N)]
REF15 = [np.load(P("results/refs15b_L27", f"s{i:03d}.npz")) for i in range(N)]
own15 = [e["own"] for e in E15]
def c15(k, i): return E15[i][k] if k in E15[i].files else REF15[i][k]
S15 = {r: stats(own15, [c15(k, i) for i in range(N)]) for r, k in REFS.items()}
for r in ("Wrong", "Question"):
    put(f"Small{r}Sp", fx(S15[r]["sp"], 3)); put(f"Small{r}Pk", fhalf(S15[r]["pk"]))
put("SmallWrongHt", fx(S15["Wrong"]["ht"], 2))
pm = [S15[p]["pkmean"] for p in PARAS]
chance15 = float(np.mean([K * K / len(o) for o in own15]))
put("SmallParaPkMeanMin", fx(min(pm), 1)); put("SmallParaPkMeanMax", fx(max(pm), 1))
put("SmallTimesChanceMinWord", word(round(min(pm) / chance15))); put("SmallTimesChanceMaxWord", word(round(max(pm) / chance15)))
put("SmallFThirtyTwoSp", fx(np.median([spearmanr(F15[i]["own"], E15[i]["own"])[0] for i in range(N)]), 3))

# Gold-vector cosine with the derangement partner, 1.5B (as analyze.py: derangement of 100, seed 0).
def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
DER = derangement(N, 0)
def cos(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
G15 = [np.load(P("data", f"p{i:03d}.npz"))["gold"] for i in range(N)]
put("SmallCosGold", fx(np.median([cos(G15[i], G15[DER[i]]) for i in range(N)]), 2))
put("SmallHidden", G15[0].shape[0])

# ---------- reference token counts and rerun checks ----------
RR = np.load(P("kaggle/refs_run/refs.npz"))
put("ParaTokMin", int(RR["fluent_ntok"].min())); put("ParaTokMax", int(RR["fluent_ntok"].max()))
put("GoldTokMedian", int(np.median(RR["gold_ntok"])))
put("Hidden", RR["L31_gold"].shape[1])
G8 = [np.load(P("kaggle/run1/out", f"p{i:03d}.npz")) for i in range(N)]
assert all(np.array_equal(G8[i]["gen"], SW[i]["gen"]) for i in range(N))  # token list above uses the same traces
R15 = np.load(P("kaggle/refs15b_run/refs.npz"))
cosmin = min(min(cos(G8[i]["gold"], RR["L31_gold"][i]) for i in range(N)),
             min(cos(G15[i], R15["L27_gold"][i]) for i in range(N)))
put("RerunGoldCosMin", fx(cosmin, 6))
put("SweepRunOneMaxDiff", fsci(max(float(np.abs(SW[i]["L31_own"] - R1[i]["own"]).max()) for i in range(N))))
put("FluentGenSame", sum(int(np.array_equal(FL[i]["gen"], SW[i]["gen"])) for i in range(N)))
assert max(float(np.abs(FL[i][f"L{L}_own"] - SW[i][f"L{L}_own"]).max()) for i in range(N) for L in LAYERS[:-1]) == 0.0

# Sweep second route (hand-made ranks, argpartition overlap) must give zero difference: text says so.
def ranks(v):
    r = np.empty(len(v)); r[np.argsort(v, kind="stable")] = np.arange(len(v)); return r
for L in LAYERS:
    for i in range(N):
        own = SW[i][f"L{L}_own"]; Pk = top(own)
        for k in ("a100", "b", "c"):
            c = SW[i][f"L{L}_{k}"]
            assert abs(spearmanr(own, c)[0] - np.corrcoef(ranks(own), ranks(c))[0, 1]) < 1e-12
            assert len(Pk & top(c)) == len(np.intersect1d(np.argpartition(-own, K)[:K], np.argpartition(-c, K)[:K]))

# Exact estimator vs direct float64: only the printed output of check_exact.py was saved.
diffs = [float(x) for x in re.findall(r"difference ([0-9.eE+-]+)", open(P("results/check_exact.txt")).read())]
assert len(diffs) == 3
b = max(diffs); e = math.floor(math.log10(b)); put("ExactCheckBound", rf"{math.ceil(b / 10**e)} \times 10^{{{e}}}")
sig = inspect.signature(factor).parameters
put("KernelSigma", ftrim(sig["sigma"].default, 0)); put("KernelEps", rf"10^{{{int(round(math.log10(sig['eps'].default)))}}}")

# ---------- float32 vs exact, 8B (rows: problem, token, float32, exact) ----------
D = np.load(P("results/diag_f32_8b_full.npy"))
assert D[0, 0] == 0 and D[0, 1] == 0
put("FThirtyTwoFirst", fx(D[0, 2], 3)); put("ExactFirst", fx(D[0, 3], 3))
put("FThirtyTwoMedAbsErr", fx(np.median(np.abs(D[:, 2] - D[:, 3])), 3))
put("ExactRangeMin", ftrim(D[:, 3].min(), 2)); put("ExactRangeMax", fx(D[:, 3].max(), 2))
assert ((D[:, 2] < 0) & (D[:, 3] > 0)).any()
# Conclusion: "at layer 31 each [wrong gold, question, river] shares a median of LThirtyOneWrongPk".
assert S[31]["Wrong"]["pk"] == S[31]["Question"]["pk"] == S[31]["River"]["pk"]
put("NFThirtyTwoProblemsWord", word(len(np.unique(D[:, 0]))))
fsp, fpk = [], []
for p in np.unique(D[:, 0]):
    d = D[D[:, 0] == p]; d = d[np.argsort(d[:, 1])]
    fsp.append(spearmanr(d[:, 2], d[:, 3])[0]); fpk.append(len(top(d[:, 2]) & top(d[:, 3])))
put("FThirtyTwoSpMin", fx(min(fsp), 2)); put("FThirtyTwoSpMax", fx(max(fsp), 2))
put("FThirtyTwoPkMin", min(fpk)); put("FThirtyTwoPkMax", max(fpk))

# ---------- coordinate controls, layer 31 (score_perm.py, score_outliers.py; added 2026-12-15) ----------
own31 = [R1[i]["own"] for i in range(N)]
PERM = [np.load(P("kaggle/perm_run/scores_exact", f"s{i:03d}.npz")) for i in range(N)]
OUTL = [np.load(P("kaggle/outlier_run/scores_exact", f"s{i:03d}.npz")) for i in range(N)]
for name, refs in (("Perm", [z["perm_gold"] for z in PERM]),
                   ("NoOut", [z["no_outliers"] for z in OUTL]),
                   ("OnlyOut", [z["outliers_only"] for z in OUTL])):
    s = stats(own31, refs)
    put(f"{name}Sp", fx(s["sp"], 2)); put(f"{name}SpN", s["spn"]); put(f"{name}Pk", fhalf(s["pk"]))
    put(f"{name}Ht", fx(s["ht"], 0 if name == "Perm" else 2)); put(f"{name}HtN", s["htn"])
golds31 = np.stack([np.load(P("kaggle/run1/out", f"p{i:03d}.npz"))["gold"] for i in range(N)])
top10 = collections.Counter(np.argsort(-np.abs(golds31), axis=1)[:, :10].ravel().tolist())
shared_out = sorted(d for d, c in top10.items() if c >= 0.95 * N)
put("NSharedOut", len(shared_out)); put("NSharedOutWord", word(len(shared_out)))
put("SharedOutDims", ", ".join(str(d) for d in shared_out))
put("OutlierRatio", fx(float(np.median(np.abs(golds31).max(1) / np.median(np.abs(golds31), 1))), 0))

# ---------- write ----------
HAND = """% Numbers left hand-written in main.tex (not regenerable from saved files, or design choices):
%   design: top-20 peak rule, the 0.5 Spearman threshold, layers 4/8/12/16/20/23/27/31, five paragraphs,
%     eight layers in the intro, 100 problems and 512 tokens as the authors' setting (also checked as macros)
%   provenance: commit bcee82c9, transformers 5.3 / 4.46, fp16 on two T4 GPUs, arXiv ids, citation years,
%     OpenReview forum id, draft date
%   "one or two tokens" changed by the CRLF copy (RESULTS.md, Deviations; needs both CSV copies, not saved)
%   peak-token names (So, Let, Hmm, Okay) need the tokenizer; their count (PeakTokenListShared) is generated"""
out = ["% Generated by scripts/paper_numbers.py. Do not edit by hand; rerun the script.", HAND, ""]
out += [rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in macros.items()]
open(P("paper", "numbers.tex"), "w", newline="\n").write("\n".join(out) + "\n")
print(f"{len(macros)} macros -> paper/numbers.tex")
for k, v in macros.items(): print(f"  \\n{k} = {v}")
