# MI-Peaks reference-swap control on DeepSeek-R1-Distill-Llama-8B, layer 31 (the authors' layer for this model).
# Kaggle: Accelerator "GPU T4 x2", Internet on. Writes /kaggle/working/mi8b.zip.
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
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto").eval()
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

# Scoring: GPU port of the authors' hsic_normalized_cca (sigma=50, gaussian, eps=1e-5), float32, TF32 off.
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
G = torch.device("cuda:0")
def R_of(v, sigma=50., eps=1e-5):
    x = torch.as_tensor(v, dtype=torch.float32, device=G).reshape(-1, 1); m = x.shape[0]
    r = (x * x).sum(1, keepdim=True); D = torch.abs(r - 2 * x @ x.T + r.T)
    K = torch.exp(-D / (2. * sigma * sigma)); I = torch.eye(m, device=G)
    Kc = K @ (I - 1. / m); return Kc @ torch.linalg.inv(Kc + eps * m * I)
def derangement(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if not (p == np.arange(n)).any(): return p
der = derangement(N, 0)
gold = {i: np.load(f"{OUT}/p{i:03d}.npz")["gold"] for i in range(N)}
for i in range(N):
    f = f"{OUT}/s{i:03d}.npz"
    if os.path.exists(f): continue
    t0 = time.time(); D_ = np.load(f"{OUT}/p{i:03d}.npz"); reps = D_["reps"]; g = gold[i]; n, d = reps.shape
    gauss = (torch.randn(d, generator=torch.Generator().manual_seed(1000 + i)) * float(g.std()) + float(g.mean())).numpy()
    ys = {"own": g, "b": D_["nonsense"], "c": gauss, "a100": gold[int(der[i])]}
    Ry = {k: R_of(v).T.contiguous() for k, v in ys.items()}
    res = {k: np.zeros(n) for k in ys}
    for t in range(n):
        Rx = R_of(reps[t])
        for k in ys: res[k][t] = float((Rx * Ry[k]).sum())
    for k in ("own", "a100"):  # cross-check token 0 against the authors' unmodified CPU function
        ref = float(mie.estimate_mi_hsic(torch.from_numpy(reps[0]), torch.from_numpy(np.asarray(ys[k]))))
        assert abs(ref - res[k][0]) <= 1e-3 * max(1, abs(ref)), (i, k, ref, res[k][0])
    np.savez(f, l2=np.linalg.norm(reps, axis=1), **res)
    print(f"score s{i:03d} {time.time()-t0:.0f}s own0={res['own'][0]:.4f}", flush=True)

for i in range(N):  # drop the bulky per-token states before zipping; keep their mean for the cosine check
    p = f"{OUT}/p{i:03d}.npz"; D_ = dict(np.load(p))
    if "reps" in D_: D_["reps_mean"] = D_.pop("reps").mean(0); np.savez(p, **D_)
shutil.make_archive(f"{W}/mi8b", "zip", OUT); print("DONE", os.path.getsize(f"{W}/mi8b.zip") // 2**20, "MB")
