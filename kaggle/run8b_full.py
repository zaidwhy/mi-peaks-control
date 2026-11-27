# MI-Peaks reference-swap control on DeepSeek-R1-Distill-Llama-8B, layer 31 (the authors' layer for this model).
# Kaggle: Accelerator "GPU T4 x2", Internet on, run as Save Version (commit). Writes /kaggle/working/mi8b.zip.
import os, time, shutil, urllib.request, importlib.util
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL, LAYER, N, MAX_NEW = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 31, 100, 512
REPO = "https://raw.githubusercontent.com/ChnQ/MI-Peaks/bcee82c9fbdaa4183fae8e7c3c54de21870680e3/src/"
W = "/kaggle/working"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True)
for f in ("data/math_train_12k.csv", "mi_estimators.py"):
    p = f"{W}/{os.path.basename(f)}"
    if not os.path.exists(p): urllib.request.urlretrieve(REPO + f, p)
spec = importlib.util.spec_from_file_location("mie", f"{W}/mi_estimators.py"); mie = importlib.util.module_from_spec(spec); spec.loader.exec_module(mie)
df = pd.read_csv(f"{W}/math_train_12k.csv")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
print("layers", len(model.model.layers), flush=True)
grab = []
def hook(module, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    grab.append(h[0, -1].detach().float().cpu())
handle = model.model.layers[LAYER].register_forward_hook(hook)
dev0 = model.get_input_embeddings().weight.device

def last_tok_vec(text):
    grab.clear()
    with torch.no_grad(): model(tok.encode(text, return_tensors="pt").to(dev0))
    v = grab[0].numpy(); grab.clear(); return v

for i in range(N):
    f = f"{OUT}/p{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); ids = tok.encode(df["problem"][i], return_tensors="pt").to(dev0); grab.clear()
    with torch.no_grad():
        seq = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    gen = seq[0, ids.shape[1]:].cpu().numpy(); reps = torch.stack(grab).numpy(); grab.clear()
    assert np.isfinite(reps).all(), f"non-finite hidden state in p{i}"
    np.savez(f, reps=reps.astype(np.float32), gen=gen, gold=last_tok_vec(df["solution"][i]), nonsense=last_tok_vec("purple monkey dishwasher"))
    print(f"gen p{i:03d} n={len(gen)} maxabs={np.abs(reps).max():.0f} {time.time()-t0:.0f}s", flush=True)
handle.remove(); del model; torch.cuda.empty_cache()

# Cell 2: exact float64 scoring (replaces the float32 GPU scoring that disagreed with the authors' code at d=4096).
import os, time, shutil, importlib.util
import numpy as np, torch
from scipy.special import gammaln
W = "/kaggle/working"; OUT = f"{W}/out"; N = 100
assert all(os.path.exists(f"{OUT}/p{i:03d}.npz") for i in range(N)), "generation files missing: rerun cell 1 up to the end of generation"
spec = importlib.util.spec_from_file_location("mie", f"{W}/mi_estimators.py"); mie = importlib.util.module_from_spec(spec); spec.loader.exec_module(mie)

def features(v, sigma=50., kmax=None):
    z = np.asarray(v, dtype=np.float64).ravel() / sigma
    if kmax is None: kmax = int(max(40, 2 * np.abs(z).max() ** 2 + 40))
    k = np.arange(kmax + 1)
    with np.errstate(divide="ignore"):
        logabs = -0.5 * z[:, None] ** 2 + k[None, :] * np.log(np.abs(z))[:, None] - 0.5 * gammaln(k + 1)[None, :]
    sign = np.where((z[:, None] < 0) & (k[None, :] % 2 == 1), -1., 1.)
    phi = sign * np.exp(logabs)
    phi[z == 0, 0] = 1.; phi[z == 0, 1:] = 0.
    return phi

def factor(v, sigma=50., eps=1e-5):
    phi = features(v, sigma); m = phi.shape[0]
    psi = phi - phi.mean(0, keepdims=True)  # H Phi
    A = np.linalg.inv(eps * m * np.eye(phi.shape[1]) + psi.T @ phi)
    return phi, psi, A

def pxy(fx, fy):
    phx, psx, Ax = fx; phy, psy, Ay = fy
    return float(np.trace(Ax @ (psx.T @ phy) @ Ay @ (psy.T @ phx)))

def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
der = derangement(N, 0)
gold = {i: np.load(f"{OUT}/p{i:03d}.npz")["gold"] for i in range(N)}

# 1. float32 diagnostic: the authors' unmodified function vs exact, tokens 0-39 of problems 0-2 (own gold).
diag = []
for i in range(3):
    reps = np.load(f"{OUT}/p{i:03d}.npz")["reps"]; fy = factor(gold[i])
    for t in range(40):
        ref = float(mie.estimate_mi_hsic(torch.from_numpy(reps[t]), torch.from_numpy(gold[i])))
        diag.append((i, t, ref, pxy(factor(reps[t]), fy)))
    print("diag problem", i, "done", flush=True)
np.save(f"{OUT}/diag_f32_vs_exact.npy", np.array(diag))
d = np.array(diag); print("f32 vs exact: max abs diff", np.abs(d[:, 2] - d[:, 3]).max(), "corr", np.corrcoef(d[:, 2], d[:, 3])[0, 1], flush=True)

# 2. exact scoring of all problems, same controls and seeds as the 1.5B run.
for i in range(N):
    f = f"{OUT}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); D_ = np.load(f"{OUT}/p{i:03d}.npz"); reps = D_["reps"]; g = gold[i]; n, d = reps.shape
    gauss = (torch.randn(d, generator=torch.Generator().manual_seed(1000 + i)) * float(g.std()) + float(g.mean())).numpy()
    ys = {"own": g, "b": D_["nonsense"], "c": gauss, "a100": gold[int(der[i])]}
    fy = {k: factor(v) for k, v in ys.items()}
    res = {k: np.zeros(n) for k in ys}
    for t in range(n):
        fx = factor(reps[t])
        for k in ys: res[k][t] = pxy(fx, fy[k])
    np.savez(f, l2=np.linalg.norm(reps, axis=1), **res)
    print(f"score s{i:03d} {time.time()-t0:.0f}s own0={res['own'][0]:.5f}", flush=True)

for i in range(N):  # drop the bulky per-token states before zipping; keep their mean for the cosine check
    p = f"{OUT}/p{i:03d}.npz"; D_ = dict(np.load(p))
    if "reps" in D_: D_["reps_mean"] = D_.pop("reps").mean(0); np.savez(p, **D_)
shutil.make_archive(f"{W}/mi8b", "zip", OUT); print("DONE", os.path.getsize(f"{W}/mi8b.zip") // 2**20, "MB")
