"""Rescore a finished run with the exact float64 HSIC (hsic_exact.py); same controls and seeds as score.py."""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from hsic_exact import factor, pxy
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=100)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
der = derangement(a.n, 0)
gold = {i: np.load(f"{a.data}/p{i:03d}.npz")["gold"] for i in range(a.n)}
for i in range(a.n):
    f = f"{a.out}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); D = np.load(f"{a.data}/p{i:03d}.npz"); reps = D["reps"]; g = gold[i]; n, d = reps.shape
    gauss = (torch.randn(d, generator=torch.Generator().manual_seed(1000 + i)) * float(g.std()) + float(g.mean())).numpy()
    ys = {"own": g, "b": D["nonsense"], "c": gauss, "a100": gold[int(der[i])]}
    fy = {k: factor(v) for k, v in ys.items()}
    res = {k: np.zeros(n) for k in ys}
    for t in range(n):
        fx = factor(reps[t])
        for k in ys: res[k][t] = pxy(fx, fy[k])
    np.savez(f, l2=np.linalg.norm(reps, axis=1), **res)
    print(f"s{i:03d} {time.time()-t0:.0f}s own0={res['own'][0]:.5f}", flush=True)
