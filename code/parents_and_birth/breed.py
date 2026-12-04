"""
breed.py - breed children from Parent EN (English Wikipedia) and Parent TA (Tamil scripture)

Child layer k = (1 - w_k) * EN_k + w_k * TA_k, with w_k = Tamil share of layer k, from {0, .25, .5, .75, 1}.
Frame (embeddings/head, final norm) is identical in both parents and untouched.

Intent alpha = 0.5 (both languages equally). Fitness on the SEARCH sets (lower is better, 1.0 = as good as
each specialist parent in its own language):
    F = alpha * ppl_TA(child)/ppl_TA(parent TA) + (1 - alpha) * ppl_EN(child)/ppl_EN(parent EN)
Noise band (the yardstick): perplexity increase each parent suffers in its own language under the reference
noise at the upper edge (sigma 0.008, unfiltered, as Exp 0), combined with the same alpha.

Children:
  avg     - every layer 50/50 (standard merge, no search)
  guided  - band-gated walk: layer 1 searched; each next layer first tries the carried combo; carried if F stays
            within one band of the last searched point, otherwise the layer is searched again
  greedy  - every layer searched (reference: the most a one-pass search can do; costs the most)
  random  - best of N random recipes, N = the guided walk's evaluation count (H2 control, equal budget)
Final scores use held-out TEST sets that no search ever saw.
"""
import argparse, json, os, time
import numpy as np, torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--sigma_band", type=float, default=0.008)
p.add_argument("--seed", type=int, default=7)
args = p.parse_args()
DEV = "cuda"; GRID = [0.0, 0.25, 0.5, 0.75, 1.0]; A = args.alpha
rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
D = torch.load(f"{args.models}/eval_data.pt", weights_only=False)
tok = AutoTokenizer.from_pretrained(f"{args.models}/parent_en")


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()


@torch.no_grad()
def ppl(model, X, bs=8):
    nll, n = 0.0, 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=xb).logits.float()
        l = Fn.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
        nll += l.item(); n += xb[:, 1:].numel()
    return float(np.exp(nll / n))


# ---------------- noise band on each parent (reference noise, unfiltered, every layer)
def add_noise_hooks(model, sigma, seed):
    g = torch.Generator(device=DEV).manual_seed(seed); hs = []
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        rms = h.float().pow(2).mean(-1, keepdim=True).sqrt()
        n = torch.randn(h.shape, generator=g, device=DEV, dtype=torch.float32) * sigma * rms
        h2 = (h.float() + n).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    for layer in model.model.layers:
        hs.append(layer.register_forward_hook(hook))
    return hs


P_en, P_ta = load(f"{args.models}/parent_en"), load(f"{args.models}/parent_ta")
ref = dict(en=ppl(P_en, D["en_search"]), ta=ppl(P_ta, D["ta_search"]))
band_parts = {}
for name, m, X in (("en", P_en, D["en_search"]), ("ta", P_ta, D["ta_search"])):
    incs = {}
    for s in (0.002, args.sigma_band):
        v = []
        for seed in range(3):
            hs = add_noise_hooks(m, s, 100 + seed); v.append(ppl(m, X) / ref[name] - 1); [h.remove() for h in hs]
        incs[s] = float(np.mean(v))
    band_parts[name] = incs
BAND = A * band_parts["ta"][args.sigma_band] + (1 - A) * band_parts["en"][args.sigma_band]
print("reference perplexity (search sets):", ref, "band parts:", band_parts, "BAND:", round(BAND, 4))

# ---------------- child machinery
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone() for q in l.parameters()] for l in P_ta.model.layers]
del P_ta; torch.cuda.empty_cache()
child = P_en  # same frame as both parents; its layers get overwritten
L = len(child.model.layers); cur = [None] * L


def set_recipe(W):
    with torch.no_grad():
        for k, w in enumerate(W):
            if cur[k] == w: continue
            for q, e, t in zip(child.model.layers[k].parameters(), EN[k], TA[k]):
                q.copy_(e + w * (t - e))
            cur[k] = w


EVALS = {"n": 0}; CACHE = {}


def fitness(W, count=True):
    key = tuple(W)
    if key in CACHE: return CACHE[key]
    set_recipe(W)
    f = A * ppl(child, D["ta_search"]) / ref["ta"] + (1 - A) * ppl(child, D["en_search"]) / ref["en"]
    if count: EVALS["n"] += 1
    CACHE[key] = f
    return f


def search_layer(W, k):
    best = None
    for v in GRID:
        W2 = list(W); W2[k] = v; f = fitness(W2)
        if best is None or f < best[0]: best = (f, v)
    return best


def guided_walk():
    W = [0.5] * L; log = []; c = None; f_anchor = None
    for k in range(L):
        if c is not None:
            W2 = list(W); W2[k] = c; f = fitness(W2)
            if f <= f_anchor + BAND:
                W = W2; log.append(dict(layer=k + 1, action="carry", w=c, F=f)); continue
        f, v = search_layer(W, k); W[k] = v; c = v; f_anchor = f
        log.append(dict(layer=k + 1, action="search", w=v, F=f))
    return W, log


def greedy_all():
    W = [0.5] * L
    for k in range(L):
        f, v = search_layer(W, k); W[k] = v
    return W


t0 = time.time()
f_avg = fitness([0.5] * L)
EVALS["n"] = 0; W_guided, walk_log = guided_walk(); n_guided = EVALS["n"]
EVALS["n"] = 0; W_greedy = greedy_all(); n_greedy = EVALS["n"]
rand_F = []; best_r = None
for _ in range(n_guided):
    W = [float(rng.choice(GRID)) for _ in range(L)]; f = fitness(W, count=False); rand_F.append(f)
    if best_r is None or f < best_r[0]: best_r = (f, W)
W_random = best_r[1]
print(f"search done in {time.time() - t0:.0f}s; evals guided {n_guided}, greedy {n_greedy}, random {n_guided}")
recipes = dict(avg=[0.5] * L, guided=W_guided, greedy=W_greedy, random=W_random)
search_F = {k: fitness(v, count=False) for k, v in recipes.items()}
guided_pct = float(np.mean(np.array(rand_F) <= search_F["guided"]))


# ---------------- capability tests on held-out data
@torch.no_grad()
def cond_nll(model, prefix, target):
    a = tok(prefix, add_special_tokens=False).input_ids; b = tok(target, add_special_tokens=False).input_ids
    x = torch.tensor([a + b], device=DEV)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(input_ids=x).logits.float()[0, len(a) - 1:-1]
    return float(Fn.cross_entropy(lg, torch.tensor(b, device=DEV)).item())


def kural_tests(model):
    comp, mean = [], []
    for t in D["kural_test"]:
        parts = t.split("\n", 1)
        couplet = parts[0].strip(); meaning = parts[1].strip() if len(parts) > 1 else ""
        w = couplet.split()
        if len(w) >= 4:
            h = len(w) // 2; comp.append(cond_nll(model, " ".join(w[:h]), " " + " ".join(w[h:])))
        if meaning:
            mean.append(cond_nll(model, couplet + "\n", meaning))
    return float(np.exp(np.mean(comp))), float(np.exp(np.mean(mean)))


# ---------------- bridge test data: unseen kurals paired with their English meanings
import re as _re
from datasets import load_dataset
_norm = lambda t: _re.sub(r"[^\u0B80-\u0BFF]", "", t)
_k_train = load_dataset("kodebot/Thirukural_tamil_with_meaning", split="train")
_seen = {_norm(_re.sub(r"\[/INST\].*", "", r["text"].replace("<s>[INST]", ""), flags=_re.S)) for r in _k_train}
_en = load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
BRIDGE = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in _en
          if r["Kural"] and r["EnglishMeaning"] and _norm(r["Kural"]) not in _seen]
BRIDGE = [BRIDGE[i] for i in np.random.default_rng(11).permutation(len(BRIDGE))[:100]]
print(f"bridge pairs (kurals never seen by the Tamil parent): {len(BRIDGE)}")
FRAME_DIMS = [62, 490]


@torch.no_grad()
def pooled(model, text, layers=(12, 18, 24)):
    x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
    with torch.autocast("cuda", dtype=torch.float16):
        hs = model(input_ids=x, output_hidden_states=True).hidden_states
    out = {}
    for l in layers:
        h = hs[l][0, 1:].float().clone()          # drop the first token (frame position)
        h[:, FRAME_DIMS] = 0                      # drop the frame dimensions
        out[l] = h.mean(0)
    return out


def bridge_tests(model):
    """(a) representation: is a Tamil kural closest to its own English meaning (top-1 among N)?
       (b) generation: does the model prefer the right English meaning over 4 wrong ones?"""
    N = len(BRIDGE); res = {}
    if N < 10: return dict(n=N)
    T = [pooled(model, k) for k, _ in BRIDGE]; E = [pooled(model, e) for _, e in BRIDGE]
    for l in (12, 18, 24):
        A = torch.stack([t[l] for t in T]); B = torch.stack([e[l] for e in E])
        A = Fn.normalize(A - A.mean(0), dim=-1); B = Fn.normalize(B - B.mean(0), dim=-1)  # remove language offset
        sim = A @ B.T
        res[f"rep_top1_L{l}"] = float((sim.argmax(1) == torch.arange(N, device=sim.device)).float().mean())
    r2 = np.random.default_rng(5); hit = 0
    for i, (k, e) in enumerate(BRIDGE):
        cands = [i] + list(r2.choice([j for j in range(N) if j != i], 4, replace=False))
        scores = [cond_nll(model, k + "\nIn English: ", " " + BRIDGE[j][1]) for j in cands]
        hit += int(np.argmin(scores) == 0)
    res["gen_match_acc"] = hit / N; res["n"] = N
    return res


TA_RANGE = (0x0B80, 0x0BFF); TA_SIGNS = set(range(0x0BBE, 0x0BCE)) | {0x0BD7}; TA_CONS = set(range(0x0B95, 0x0BBA))


def script_stats(text):
    letters = [c for c in text if c.isalpha()]
    ta = [c for c in letters if TA_RANGE[0] <= ord(c) <= TA_RANGE[1]]
    broken = sum(1 for i, c in enumerate(text) if ord(c) in TA_SIGNS and (i == 0 or ord(text[i - 1]) not in TA_CONS))
    signs = sum(1 for c in text if ord(c) in TA_SIGNS)
    return dict(tamil_share=len(ta) / max(1, len(letters)), broken_signs=broken, signs=signs,
                replacement_chars=text.count("\ufffd"))


PROMPTS = [
    ("EN wiki", "The Chola dynasty was"),
    ("EN general", "To make a cup of tea, you"),
    ("TA kural, unseen", None),  # filled with the first half of a held-out couplet
    ("TA devotional", "சிவனே"),
    ("Cross: EN about Tamil", "Thiruvalluvar taught that"),
    ("Cross: TA about science", "சூரியன் ஒரு"),
]
w0 = D["kural_test"][0].split("\n", 1)[0].split()
PROMPTS[2] = ("TA kural, unseen", " ".join(w0[: len(w0) // 2]))


KURAL_PROMPTS = []
for t in D["kural_test"][1:11]:
    w = t.split("\n", 1)[0].split()
    if len(w) >= 4: KURAL_PROMPTS.append(" ".join(w[: len(w) // 2]))


@torch.no_grad()
def generate(model, prompt):
    x = tok(prompt, return_tensors="pt").to(DEV)
    out = model.generate(**x, max_new_tokens=60, do_sample=False, repetition_penalty=1.3,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip().replace("\n", " / ")


def evaluate(model):
    kc, km = kural_tests(model)
    samples = {name: generate(model, pr) for name, pr in PROMPTS}
    kgen = [generate(model, pr) for pr in KURAL_PROMPTS]
    sc = {name: script_stats(t) for name, t in samples.items()}
    kst = [script_stats(t) for t in kgen]
    script = dict(per_prompt=sc,
                  kural_continuations=dict(tamil_share=float(np.mean([k["tamil_share"] for k in kst])),
                                           broken_signs=int(sum(k["broken_signs"] for k in kst)),
                                           signs=int(sum(k["signs"] for k in kst)),
                                           replacement_chars=int(sum(k["replacement_chars"] for k in kst))))
    return dict(ppl_en=ppl(model, D["en_test"]), ppl_ta=ppl(model, D["ta_test"]), ppl_gen=ppl(model, D["gen_test"]),
                kural_completion_ppl=kc, kural_meaning_ppl=km, bridge=bridge_tests(model),
                samples=samples, kural_samples=kgen, script=script)


results = {}
for name, W in recipes.items():
    set_recipe(W); results[f"child_{name}"] = evaluate(child)
    if name in ("avg", "guided", "random"):
        d = f"{args.models}/child_{name}"; child.save_pretrained(d, safe_serialization=True); tok.save_pretrained(d)
set_recipe([0.0] * L); results["parent_en"] = evaluate(child)
set_recipe([1.0] * L); results["parent_ta"] = evaluate(child)
del child; torch.cuda.empty_cache()
base = load(args.base); results["base"] = evaluate(base); del base

R_en, R_ta = results["parent_en"]["ppl_en"], results["parent_ta"]["ppl_ta"]
for k, v in results.items():
    v["F_test"] = A * v["ppl_ta"] / R_ta + (1 - A) * v["ppl_en"] / R_en

out = dict(alpha=A, band=BAND, band_parts=band_parts, ref_search=ref, recipes=recipes, search_F=search_F,
           evals=dict(guided=n_guided, greedy=n_greedy, random=n_guided), walk=walk_log,
           random_search_F=rand_F, guided_beats_random_share=1 - guided_pct, results=results)
json.dump(out, open("breed_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v["bridge"] for k, v in results.items()}, indent=1))
print(json.dumps({k: {m: round(v[m], 3) for m in ("ppl_en", "ppl_ta", "ppl_gen", "kural_completion_ppl",
                                                  "kural_meaning_ppl", "F_test")} for k, v in results.items()}, indent=1))
print("Saved breed_results.json")
