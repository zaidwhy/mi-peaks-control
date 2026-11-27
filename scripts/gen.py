"""Generation + activation extraction, following repo src/generate_activation.py and
src/generate_gt_activation.py (same hook, same raw-problem prompt, greedy decoding).
Per problem saves: reps [n,d] (layer output at position -1 of every forward call during generate),
generated token ids, the gold-solution vector (last token of the full solution text, as the authors do),
and the nonsense-string vector (same code path as the gold vector)."""
import argparse, os, shutil, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
ap.add_argument("--layer", type=int, default=27)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--max_new", type=int, default=512)
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--nonsense", default="purple monkey dishwasher")
ap.add_argument("--device", default="cpu")
ap.add_argument("--dtype", default="float32")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(os.cpu_count() // 2 or 1)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
print("n layers", len(model.model.layers), "device", a.device, a.dtype, flush=True)

class Hook:  # identical to the authors' Hook
    def __init__(s, token_position=-1): s.token_position = token_position; s.tokens_embeddings = []
    def __call__(s, module, module_inputs, module_outputs):
        h = module_outputs[0] if isinstance(module_outputs, tuple) else module_outputs
        s.tokens_embeddings.append(h[0, s.token_position].detach().cpu())

hook = Hook(-1)
handle = model.model.layers[a.layer].register_forward_hook(hook)

def last_tok_vec(text):  # authors' gt path: model(input_ids), hook at position -1
    ids = tok.encode(text, return_tensors="pt").to(a.device)
    hook.tokens_embeddings = []
    with torch.no_grad(): model(ids)
    v = hook.tokens_embeddings[0].float().numpy(); hook.tokens_embeddings = []
    return v, int(ids.shape[1])

df = pd.read_csv(a.csv)
for i in range(a.n):
    f = os.path.join(a.out, f"p{i:03d}.npz")
    if os.path.exists(f): continue
    for _w in range(60):  # pause (other sessions use the disk), stop after 30 min under 8 GB
        free = shutil.disk_usage("C:/").free / 2**30
        if free >= 8: break
        print(f"paused: only {free:.1f} GB free on C:", flush=True); time.sleep(30)
    else: sys.exit(f"STOP: only {free:.1f} GB free on C:")
    t0 = time.time()
    q = df["problem"][i]
    ids = tok.encode(q, return_tensors="pt").to(a.device)
    hook.tokens_embeddings = []
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, return_dict_in_generate=True)
    gen = out.sequences[0, ids.shape[1]:].cpu().numpy()
    reps = torch.stack(hook.tokens_embeddings).float().numpy(); hook.tokens_embeddings = []
    gold, gl = last_tok_vec(df["solution"][i])
    non, nl = last_tok_vec(a.nonsense)
    np.savez(f, reps=reps, gen=gen, gold=gold, nonsense=non, prompt_len=ids.shape[1], gold_len=gl, nonsense_len=nl)
    print(f"p{i:03d} reps {reps.shape} gen {len(gen)} finite {np.isfinite(reps).all()} maxabs {np.abs(reps).max():.1f} {time.time()-t0:.0f}s", flush=True)
handle.remove()
