# MI-Peaks fluent-text control, step 1 of 2 (Kaggle): last-token reference vectors from DeepSeek-R1-Distill-Llama-8B.
# Produces /kaggle/working/refs.npz with, for each of 8 layers:
#   gold    (100, d)  each problem's gold solution: rerun check against kaggle/run1 (layer 31)
#   problem (100, d)  each problem's question text alone (no solution)
#   fluent  (5, d)    five original non-math paragraphs
# Step 2 (laptop) scores these against the saved layer-31 states of run1: scripts/score_refs.py.
# Kaggle: Accelerator "GPU T4 x2", Internet on. About 10 minutes, most of it the model download.
# Local 1.5B mode: SMOKE=1 [N=100] OUTDIR=<dir> python kaggle/refs8b.py (layers 4 and 27; default 3 problems).
import os, time, urllib.request
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" if SMOKE else "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAYERS = [4, 27] if SMOKE else [4, 8, 12, 16, 20, 23, 27, 31]
N = int(os.environ.get("N", "3")) if SMOKE else 100
W = os.environ.get("OUTDIR", "/kaggle/working"); os.makedirs(W, exist_ok=True)
CSV = f"{W}/math_train_12k.csv"
if not os.path.exists(CSV):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/ChnQ/MI-Peaks/bcee82c9fbdaa4183fae8e7c3c54de21870680e3/src/data/math_train_12k.csv", CSV)
df = pd.read_csv(CSV)

# Written for this control: fluent English, no numbers or math, lengths near a typical gold solution.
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
def last_tok_vecs(text):
    for L in LAYERS: grab[L].clear()
    with torch.no_grad(): model(tok.encode(text, return_tensors="pt").to(dev0))
    v = {L: grab[L][0].numpy() for L in LAYERS}
    for L in LAYERS: grab[L].clear()
    return v

t0 = time.time()
sets = {"gold": [df["solution"][i] for i in range(N)], "problem": [df["problem"][i] for i in range(N)], "fluent": FLUENT}
save = {"fluent_ntok": np.array([len(tok.encode(t)) for t in FLUENT]),
        "gold_ntok": np.array([len(tok.encode(t)) for t in sets["gold"]])}
for name, texts in sets.items():
    vecs = [last_tok_vecs(t) for t in texts]
    for L in LAYERS:
        arr = np.stack([v[L] for v in vecs]); assert np.isfinite(arr).all(), (name, L)
        save[f"L{L}_{name}"] = arr
    print(name, len(texts), f"{time.time()-t0:.0f}s", flush=True)
np.savez(f"{W}/refs.npz", **save)
print("DONE refs.npz", os.path.getsize(f"{W}/refs.npz") // 2**10, "KB; fluent tokens", save["fluent_ntok"].tolist(),
      "gold tokens median", int(np.median(save["gold_ntok"])), flush=True)
