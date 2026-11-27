# MI-Peaks layer sweep on DeepSeek-R1-Distill-Llama-8B: reference-swap control at 8 layers, exact float64 scoring.
# Kaggle: Accelerator "GPU T4 x2", Internet on, run as Save Version (commit). Per-problem results land in
# /kaggle/working/sweep as they finish (a stopped run keeps them); sweep.zip at the end.
import os, time, shutil, urllib.request
import numpy as np, pandas as pd, torch
from scipy.special import gammaln
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL, LAYERS, N, MAX_NEW = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", [4, 8, 12, 16, 20, 23, 27, 31], 100, 512
W = "/kaggle/working"; OUT = f"{W}/sweep"; os.makedirs(OUT, exist_ok=True)
CSV = f"{W}/math_train_12k.csv"
if not os.path.exists(CSV):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/ChnQ/MI-Peaks/bcee82c9fbdaa4183fae8e7c3c54de21870680e3/src/data/math_train_12k.csv", CSV)
df = pd.read_csv(CSV)
def features(v, sigma=50., kmax=None):
    z = np.asarray(v, dtype=np.float64).ravel() / sigma
    if kmax is None: kmax = int(max(40, 2 * np.abs(z).max() ** 2 + 40))
    k = np.arange(kmax + 1)
    with np.errstate(divide="ignore", invalid="ignore"):  # z == 0 rows are set exactly below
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

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
grab = {L: [] for L in LAYERS}
def make_hook(L):
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        grab[L].append(h[0, -1].detach().float().cpu())
    return hook
handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in LAYERS]
dev0 = model.get_input_embeddings().weight.device
def clear():
    for L in LAYERS: grab[L].clear()
def last_tok_vecs(text):
    clear()
    with torch.no_grad(): model(tok.encode(text, return_tensors="pt").to(dev0))
    v = {L: grab[L][0].numpy() for L in LAYERS}; clear(); return v

def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
der = derangement(N, 0)
gold = [last_tok_vecs(df["solution"][i]) for i in range(N)]
non = last_tok_vecs("purple monkey dishwasher")
print("gold vectors done", flush=True)

for i in range(N):
    f = f"{OUT}/p{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); ids = tok.encode(df["problem"][i], return_tensors="pt").to(dev0); clear()
    with torch.no_grad():
        seq = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    gen = seq[0, ids.shape[1]:].cpu().numpy(); t1 = time.time()
    save = {"gen": gen}
    for L in LAYERS:
        reps = torch.stack(grab[L]).numpy()
        assert np.isfinite(reps).all(), f"non-finite state p{i} layer {L}"
        g = gold[i][L]
        gauss = (torch.randn(reps.shape[1], generator=torch.Generator().manual_seed(1000 + i)) * float(g.std()) + float(g.mean())).numpy()
        ys = {"own": g, "b": non[L], "c": gauss, "a100": gold[int(der[i])][L]}
        fy = {k: factor(v) for k, v in ys.items()}
        for k in ys: save[f"L{L}_{k}"] = np.zeros(len(reps))
        for t in range(len(reps)):
            fx = factor(reps[t])
            for k in ys: save[f"L{L}_{k}"][t] = pxy(fx, fy[k])
        save[f"L{L}_l2"] = np.linalg.norm(reps, axis=1)
        save[f"L{L}_cos_gold_a"] = float(g @ ys["a100"] / (np.linalg.norm(g) * np.linalg.norm(ys["a100"])))
    clear(); np.savez(f, **save)
    print(f"p{i:03d} n={len(gen)} gen {t1-t0:.0f}s score {time.time()-t1:.0f}s", flush=True)
shutil.make_archive(f"{W}/sweep", "zip", OUT); print("DONE", os.path.getsize(f"{W}/sweep.zip") // 2**10, "KB")
