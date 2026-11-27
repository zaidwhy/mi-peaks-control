"""Per-token HSIC score using the authors' own mi_estimators.py (imported from the cloned repo),
for true gold vector and three controls. Rx (depends only on the token vector) is computed once per token and
Ry once per y-vector; Pxy = sum(Rx * Ry^T) is exactly the last line of the authors' hsic_normalized_cca.
The first tokens of problems are cross-checked against the authors' unmodified estimate_mi_hsic."""
import argparse, glob, importlib.util, os, sys, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--repo_src", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--part", default="0/1", help="k/m: process problems i with i%m==k")
a = ap.parse_args()
k, m_parts = map(int, a.part.split("/"))
torch.set_num_threads(max(1, 8 // m_parts))
os.makedirs(a.out, exist_ok=True)

spec = importlib.util.spec_from_file_location("mi_estimators", os.path.join(a.repo_src, "mi_estimators.py"))
mie = importlib.util.module_from_spec(spec); spec.loader.exec_module(mie)

def derangement(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any(): return p
der30, der100 = derangement(30, 0), derangement(a.n, 0)
D = {i: np.load(f"{a.data}/p{i:03d}.npz") for i in range(a.n)}
gold = {i: D[i]["gold"] for i in range(a.n)}

def Ry_of(y, sigma=50., eps=1e-5):  # mirrors hsic_normalized_cca for the y side
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    m = y.shape[0]
    Kyc = mie.kernelmat(y, sigma=sigma, ktype="gaussian")
    Kyc_i = torch.inverse(Kyc + eps * m * torch.eye(m))
    return Kyc.mm(Kyc_i)
def Rx_of(x, sigma=50., eps=1e-5):
    return Ry_of(x, sigma, eps)

for i in range(a.n):
    if i % m_parts != k: continue
    f = f"{a.out}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time()
    reps = D[i]["reps"]; n, d = reps.shape
    g = gold[i]
    gen = torch.Generator().manual_seed(1000 + i)
    gauss = (torch.randn(d, generator=gen) * float(g.std()) + float(g.mean())).numpy()
    ys = {"own": g, "b": D[i]["nonsense"], "c": gauss, "a100": gold[int(der100[i])]}
    if i < 30 and int(der30[i]) in gold: ys["a30"] = gold[int(der30[i])]
    Ry = {key: Ry_of(v) for key, v in ys.items()}
    res = {key: np.zeros(n, dtype=np.float64) for key in ys}
    l2 = np.linalg.norm(reps, axis=1)
    for t in range(n):
        x = torch.from_numpy(reps[t])
        Rx = Rx_of(x)
        for key in ys:
            res[key][t] = float(torch.sum(torch.mul(Rx, Ry[key].t())))
        if t < 2:  # cross-check vs authors' unmodified function
            for key in ("own", "a100"):
                ref = float(mie.estimate_mi_hsic(x, torch.from_numpy(np.asarray(ys[key]))))
                assert abs(ref - res[key][t]) <= 1e-4 * max(1, abs(ref)), (i, t, key, ref, res[key][t])
    np.savez(f, l2=l2, **res)
    print(f"s{i:03d} n={n} {time.time()-t0:.0f}s own[0:3]={res['own'][:3]} a100[0:3]={res['a100'][:3]}", flush=True)
