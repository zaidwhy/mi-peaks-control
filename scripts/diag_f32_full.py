"""Authors' unmodified float32 estimate_mi_hsic vs exact float64, own gold, full curves of the first NP problems (argv 4)."""
import importlib.util, sys, os, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from hsic_exact import factor, pxy
from scipy.stats import spearmanr
data, repo_src, out = sys.argv[1], sys.argv[2], sys.argv[3]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
torch.set_num_threads(4)
spec = importlib.util.spec_from_file_location("mie", f"{repo_src}/mi_estimators.py"); mie = importlib.util.module_from_spec(spec); spec.loader.exec_module(mie)
rows = []
for i in range(NP):
    D = np.load(f"{data}/p{i:03d}.npz"); g = D["gold"]; fy = factor(g); t0 = time.time()
    for t in range(len(D["reps"])):
        rows.append((i, t, float(mie.estimate_mi_hsic(torch.from_numpy(D["reps"][t]), torch.from_numpy(g))), pxy(factor(D["reps"][t]), fy)))
    print("problem", i, f"{time.time()-t0:.0f}s", flush=True)
d = np.array(rows); np.save(out, d)
print("max abs diff", np.abs(d[:, 2] - d[:, 3]).max(), "median abs diff", np.median(np.abs(d[:, 2] - d[:, 3])))
for i in range(NP):
    s = d[d[:, 0] == i]; print("problem", i, "spearman f32 vs exact", round(spearmanr(s[:, 2], s[:, 3])[0], 3), "f32 range", s[:, 2].min().round(3), s[:, 2].max().round(3), "exact range", s[:, 3].min().round(3), s[:, 3].max().round(3))
for i in range(NP):
    s = d[d[:, 0] == i]; o32 = set(np.argsort(-s[:, 2])[:20]); oex = set(np.argsort(-s[:, 3])[:20])
    print("problem", i, "top-20 peaks shared, float32 vs exact:", len(o32 & oex), "of 20")
