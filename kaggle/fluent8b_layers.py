# MI-Peaks fluent-text control at layers 4-27 on DeepSeek-R1-Distill-Llama-8B (layer 31 was scored on the laptop).
# Regenerates the same 100 greedy traces, and scores each layer's states against: the problem's gold solution ("own"),
# its question text alone ("problem"), and five non-math paragraphs ("fluent0".."fluent4"), exact float64 HSIC.
# Kaggle: Accelerator "GPU T4 x2", Internet on, Save Version (commit). Per-problem files land in
# /kaggle/working/fluent as they finish (a stopped run keeps them); fluent.zip at the end.
# Local smoke test: SMOKE=1 OUTDIR=<dir> python kaggle/fluent8b_layers.py
# Layers are scored one after another so each matrix product gets every core: a few large activations in the
# middle layers make some layers far heavier than others, and a per-layer process pool left cores idle (683 s/problem).
import os, time, shutil, urllib.request
import numpy as np, pandas as pd, torch
from scipy.special import gammaln
from transformers import AutoTokenizer, AutoModelForCausalLM

SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" if SMOKE else "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAYERS = [4, 27] if SMOKE else [4, 8, 12, 16, 20, 23, 27]
N, MAX_NEW = (2, 40) if SMOKE else (100, 512)
W = os.environ.get("OUTDIR", "/kaggle/working"); OUT = f"{W}/fluent"; os.makedirs(OUT, exist_ok=True)
CSV = f"{W}/math_train_12k.csv"
if not os.path.exists(CSV):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/ChnQ/MI-Peaks/bcee82c9fbdaa4183fae8e7c3c54de21870680e3/src/data/math_train_12k.csv", CSV)
df = pd.read_csv(CSV)

# Same paragraphs as kaggle/refs8b.py (scored at layer 31 there).
FLUENT = [
    "The river begins as a thin stream high in the hills, fed by melting snow and the rain that gathers in the "
    "mossy hollows above the tree line. As it descends it collects smaller brooks, widening and slowing as the "
    "valley opens out. Farmers along its middle reaches have long relied on it to water their fields, and old "
    "stone mills still stand beside the bends where the current once turned their wheels. Further down, the "
    "river moves lazily through marshland, where herons wade in the shallows and reeds grow taller than a "
    "person. By the time it reaches the coast it is broad and brown, carrying silt that slowly builds new land "
    "at its mouth, and the town that grew up there takes its name from the water that made it.",
    "To make a simple vegetable soup, start by warming some oil in a heavy pot over a gentle heat. Add a chopped "
    "onion and let it soften slowly, stirring now and then so that it turns sweet rather than brown. Next add "
    "carrots, celery and a little garlic, and cook them until they begin to smell fragrant. Pour in enough stock "
    "to cover the vegetables, bring everything to a simmer, and leave it to bubble quietly until the carrots are "
    "tender. Season with salt and pepper, and stir through a handful of fresh herbs just before serving. A "
    "squeeze of lemon brightens the flavour, and a slice of crusty bread on the side turns the bowl into a meal.",
    "She found the letter tucked inside an old coat she had not worn since the winter before. The envelope was "
    "soft at the corners and the handwriting on the front belonged to her grandmother, slanted and careful, the "
    "way it had always looked on birthday cards. For a long moment she simply held it, listening to the rain "
    "against the window and wondering how it had come to be there. When she finally opened it, the page inside "
    "was short. It spoke of the garden, of the apple tree that never seemed to fruit, and of a hope that she "
    "would visit when the weather turned warm. She read it twice, then set it on the table and went to find "
    "her boots.",
    "Before using the machine for the first time, remove all packing material and wipe the inside with a damp "
    "cloth. Place it on a flat, stable surface away from walls and curtains, and make sure the vents at the back "
    "are not blocked. Fill the tank with clean water up to the marked line, then close the lid firmly until you "
    "hear it click. Plug the cable into a grounded socket and press the power button once; the light on the "
    "front will glow while the machine warms up. Do not move or open it while it is running. When you have "
    "finished, switch it off, unplug it, and allow it to cool completely before emptying the tank and cleaning "
    "the filter.",
    "The market opens early, long before most of the town is awake. Traders arrive in the grey light, unloading "
    "crates of fruit, rolls of cloth and baskets of bread still warm from the ovens. By the time the sun clears "
    "the rooftops the square is crowded with people bargaining, greeting friends and sampling cheese from the "
    "stalls near the fountain. Children weave between the tables while dogs wait hopefully beside the butcher. "
    "Around midday the noise softens as shoppers drift away to eat, and by late afternoon the traders are "
    "packing up again, sweeping the cobbles and counting what remains. The square falls quiet, and only the "
    "pigeons stay behind to search for crumbs.",
]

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


def score_layer(job):
    L, reps, refs = job
    fy = {k: factor(v) for k, v in refs.items()}
    res = {f"L{L}_{k}": np.zeros(len(reps)) for k in refs}
    for t in range(len(reps)):
        fx = factor(reps[t])
        for k in refs: res[f"L{L}_{k}"][t] = pxy(fx, fy[k])
    return res

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32 if SMOKE else torch.float16, device_map="auto").eval()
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

    gold = [last_tok_vecs(df["solution"][i]) for i in range(N)]
    prob = [last_tok_vecs(df["problem"][i]) for i in range(N)]
    flu = [last_tok_vecs(t) for t in FLUENT]
    print("reference vectors done", flush=True)
    for i in range(N):
        f = f"{OUT}/p{i:03d}.npz"
        if os.path.exists(f): continue
        t0 = time.time(); ids = tok.encode(df["problem"][i], return_tensors="pt").to(dev0); clear()
        with torch.no_grad():
            seq = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
        gen = seq[0, ids.shape[1]:].cpu().numpy(); t1 = time.time()
        jobs = []
        for L in LAYERS:
            reps = torch.stack(grab[L]).numpy()
            assert np.isfinite(reps).all(), f"non-finite state p{i} layer {L}"
            refs = {"own": gold[i][L], "problem": prob[i][L], **{f"fluent{j}": flu[j][L] for j in range(len(FLUENT))}}
            jobs.append((L, reps, refs))
        clear(); save = {"gen": gen}
        for job in jobs: save.update(score_layer(job))
        np.savez(f, **save)
        print(f"p{i:03d} n={len(gen)} gen {t1-t0:.0f}s score {time.time()-t1:.0f}s", flush=True)
    shutil.make_archive(f"{W}/fluent", "zip", OUT); print("DONE", os.path.getsize(f"{W}/fluent.zip") // 2**10, "KB", flush=True)
