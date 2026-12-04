"""
random_birth.py - random birth, then selection (24 Nov 2026)

Binding principle: parents do not decide what the child becomes. Each child's recipe is random (Mendel):
for every layer, the Tamil share is drawn from {0, 1/4, 1/2, 3/4, 1}. Nothing steers it.
Selection happens after birth, by behaviour only:
  1. Envelope (decided 20 Nov): core sensitivity S(k) inside the parents' range, +/- TOL, at every layer,
     and the output frame (S at layer 24) inside the parents' range +/- TOL.
  2. Happy state: every layer shrinks a disturbance passing through it. Layers where BOTH parents let a
     disturbance grow are species traits (measured here, not assumed) and are not held against the child.
     A ratio counts as growth only if it is above 1 by more than 2 standard deviations of the measurement
     (two independent noise-code sets A and B).
Both parents are measured in the same run, twice (code sets A and B), which also checks the Tamil parent's
weak layer 17 from 22 Nov.
Capability (English, Tamil scripture, general English on held-out text) is measured for every child but is
NOT used for selection; it shows what the survivors can do.
"""
import argparse, json, time, gc
import numpy as np, torch
import torch.nn.functional as Fn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--n_children", type=int, default=30)
p.add_argument("--seed", type=int, default=2024)
p.add_argument("--sigma", type=float, default=0.001)
p.add_argument("--tol", type=float, default=0.05)
p.add_argument("--n_seq", type=int, default=8)
p.add_argument("--seq_len", type=int, default=128)
args = p.parse_args()
DEV = "cuda"; L = 24; GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
tok = AutoTokenizer.from_pretrained(f"{args.models}/parent_en")
D = torch.load(f"{args.models}/eval_data.pt", weights_only=False)

# probe text: WikiText-103 validation (same source as the earlier probes), fixed for every model
val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
ids = tok("\n".join(t for t in val["text"] if t.strip()), return_tensors="pt", add_special_tokens=False).input_ids[0]
X = ids[: args.n_seq * args.seq_len].view(args.n_seq, args.seq_len).to(DEV)


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()


P_en = load(f"{args.models}/parent_en")
P_ta_cpu = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone().to(DEV) for q in l.parameters()] for l in P_ta_cpu.model.layers]  # same device as EN
del P_ta_cpu; gc.collect()
child = P_en  # shared frame; layers are overwritten per recipe


def set_recipe(W):
    with torch.no_grad():
        for k, w in enumerate(W):
            for q, e, t in zip(child.model.layers[k].parameters(), EN[k], TA[k]):
                q.copy_(e + w * (t - e))


@torch.no_grad()
def hidden(model):
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=X, output_hidden_states=True)
    return [h.float() for h in out.hidden_states], out.logits.float()


@torch.no_grad()
def frame_dims(model):
    hs, _ = hidden(model); dims = set()
    for l in range(3, 22):
        a = hs[l].abs(); med = a.median()
        m = (a > 100) & (a > 1000 * med)
        dims |= set(torch.nonzero(m.any(0).any(0)).flatten().tolist())
    return sorted(dims)


FRAME = sorted(set(frame_dims(child)))  # child == parent EN at this point
set_recipe([1.0] * L); FRAME = sorted(set(FRAME) | set(frame_dims(child)))
print("frame dimensions (union of both parents):", FRAME)
core = torch.ones(X.shape[1], device=DEV); core[0] = 0                      # drop the first token
dmask = torch.ones(child.config.hidden_size, device=DEV); dmask[FRAME] = 0  # drop the frame dimensions


def codes(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randint(0, 2, (L,) + tuple(X.shape) + (child.config.hidden_size,), generator=g, device=DEV) * 2 - 1).half()


CODES = {"A": codes(1906), "B": codes(2718)}


@torch.no_grad()
def probe(code):
    """drift[k, l]: angular change at layer l (core tokens, frame dims masked) after a +/- PN probe at layer k.
       S[k]: output KL on core tokens. Antithetic pair averaged."""
    hs0, lg0 = hidden(child)
    lp0 = Fn.log_softmax(lg0[:, :-1], -1)
    drift = np.zeros((L, L)); S = np.zeros(L)
    for k in range(L):
        h = hs0[k + 1]
        scale = (h * core[None, :, None]).std(dim=(0, 1)) * dmask
        acc_d, acc_s = np.zeros(L), 0.0
        for sign in (1, -1):
            delta = (sign * args.sigma * scale * code[k].float() * core[None, :, None]).half()
            def hook(mod, inp, out, delta=delta):
                o = out[0] if isinstance(out, tuple) else out
                o2 = o + delta.to(o.dtype)
                return (o2,) + tuple(out[1:]) if isinstance(out, tuple) else o2
            hd = child.model.layers[k].register_forward_hook(hook)
            hs1, lg1 = hidden(child); hd.remove()
            for l in range(k, L):
                a = (hs0[l + 1] * dmask)[:, 1:]; b = (hs1[l + 1] * dmask)[:, 1:]
                cos = Fn.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
                acc_d[l] += torch.arccos(cos).mean().item() / 2
            lp1 = Fn.log_softmax(lg1[:, :-1], -1)
            acc_s += (lp0.exp() * (lp0 - lp1)).sum(-1)[:, 1:].mean().item() / 2
        drift[k] = acc_d; S[k] = acc_s
    return drift, S


def happy_ratios(drift):
    r = np.full(L, np.nan)  # r[l] = share of a disturbance passed from layer l-1 into layer l (1-based l = index+1)
    for l in range(2, L):
        v = [drift[k, l] / drift[k, l - 1] for k in range(l - 1) if drift[k, l - 1] > 0]
        r[l] = np.mean(v)
    return r


@torch.no_grad()
def ppl(Xe, bs=8):
    nll, n = 0.0, 0
    for i in range(0, len(Xe), bs):
        xb = Xe[i:i + bs].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = child(input_ids=xb).logits.float()
        nll += Fn.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum").item()
        n += xb[:, 1:].numel()
    return float(np.exp(nll / n))


def measure(W):
    set_recipe(W); out = {}
    for name, c in CODES.items():
        d, S = probe(c); out[name] = dict(drift=d, S=S, ratio=happy_ratios(d))
    S = (out["A"]["S"] + out["B"]["S"]) / 2; ratio = (out["A"]["ratio"] + out["B"]["ratio"]) / 2
    noise = np.abs(out["A"]["ratio"] - out["B"]["ratio"]) / np.sqrt(2)
    cap = dict(ppl_en=ppl(D["en_test"]), ppl_ta=ppl(D["ta_test"]), ppl_gen=ppl(D["gen_test"]))
    return dict(S=S, ratio=ratio, ratio_A=out["A"]["ratio"], ratio_B=out["B"]["ratio"], noise=noise, **cap)


t0 = time.time()
R = {"parent_en": measure([0.0] * L), "parent_ta": measure([1.0] * L), "child_avg_ref": measure([0.5] * L)}
print(f"parents measured ({time.time() - t0:.0f}s)")
noise_sd = float(np.nanmedian(np.concatenate([R[m]["noise"][2:] for m in ("parent_en", "parent_ta")])))
grow = lambda r: r > 1 + 2 * noise_sd
species = [l + 1 for l in range(2, L) if grow(R["parent_en"]["ratio"][l]) and grow(R["parent_ta"]["ratio"][l])]
print("measurement noise sd of ratios:", round(noise_sd, 4), "| species growth layers (both parents):", species)
lo = np.minimum(R["parent_en"]["S"], R["parent_ta"]["S"]) * (1 - args.tol)
hi = np.maximum(R["parent_en"]["S"], R["parent_ta"]["S"]) * (1 + args.tol)

rng = np.random.default_rng(args.seed)
children = []
for i in range(args.n_children):
    W = [float(rng.choice(GRID)) for _ in range(L)]
    m = measure(W)
    out_env = [k + 1 for k in range(L) if not (lo[k] <= m["S"][k] <= hi[k])]
    unhappy = [l + 1 for l in range(2, L) if grow(m["ratio"][l]) and (l + 1) not in species]
    alive = not out_env and not unhappy
    children.append(dict(id=i + 1, recipe=W, alive=alive, outside_envelope=out_env, unhappy_layers=unhappy,
                         **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m.items()}))
    print(f"child {i + 1:>2}: {'ALIVE' if alive else 'not viable'}  outside envelope {out_env or '-'}  "
          f"growing layers {unhappy or '-'}  EN {m['ppl_en']:.2f} TA {m['ppl_ta']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(args=vars(args), frame=FRAME, noise_sd=noise_sd, species=species,
                   refs={k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in R.items()},
                   envelope=dict(lo=lo.tolist(), hi=hi.tolist()), children=children),
              open("random_birth_results.json", "w"), indent=1)
print("Saved random_birth_results.json")

# ---------------- GOAL CHECK (24 Nov): understand both inherited languages, and interpret the unknown
# Unknown 1: bridge - unseen kurals (in neither parent's training) matched to their English meaning (chance 20%).
# Unknown 2: modern Tamil (Tamil Wikipedia) - a kind of Tamil neither parent was trained on.
import re
norm = lambda t: re.sub(r"[^\u0B80-\u0BFF]", "", t)
def couplet(t): return norm(re.sub(r"\[/INST\].*", "", t.replace("<s>[INST]", ""), flags=re.S))
kb = load_dataset("kodebot/Thirukural_tamil_with_meaning")
seen = {couplet(r["text"]) for r in kb["train"]}; unseen = {couplet(r["text"]) for r in kb["test"]}
pairs = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
         if r["Kural"] and r["EnglishMeaning"] and norm(r["Kural"]) in unseen]
if len(pairs) < 60:
    pairs = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
             if r["Kural"] and r["EnglishMeaning"] and norm(r["Kural"]) not in seen]
pairs = [pairs[i] for i in np.random.default_rng(11).permutation(len(pairs))[:120]]
try:
    wt = load_dataset("wikimedia/wikipedia", "20231101.ta", split="train", streaming=True)
    txt = "\n".join(r["text"] for _, r in zip(range(300), wt))
    tw = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    TAWIKI = tw[: (len(tw) // 256) * 256].view(-1, 256)[:40]
except Exception as e:
    print("Tamil Wikipedia not available:", e); TAWIKI = None


@torch.no_grad()
def cond_nll(prefix, target):
    a = tok(prefix, add_special_tokens=False).input_ids; b = tok(target, add_special_tokens=False).input_ids
    x = torch.tensor([a + b], device=DEV)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = child(input_ids=x).logits.float()[0, len(a) - 1:-1]
    return float(Fn.cross_entropy(lg, torch.tensor(b, device=DEV)).item())


def bridge():
    r2 = np.random.default_rng(5); N = len(pairs); hit = 0
    for i, (k, e) in enumerate(pairs):
        cands = [i] + list(r2.choice([j for j in range(N) if j != i], 4, replace=False))
        sc = [cond_nll(k + "\nIn English:", " " + pairs[j][1]) for j in cands]
        hit += int(np.argmin(sc) == 0)
    return hit / N


def goal(W):
    set_recipe(W)
    return dict(bridge=bridge(), ppl_ta_wiki=ppl(TAWIKI) if TAWIKI is not None else None)


print(f"goal check: {len(pairs)} unseen kural-meaning pairs; Tamil Wikipedia chunks: {0 if TAWIKI is None else len(TAWIKI)}")
G = {"parent_en": goal([0.0] * L), "parent_ta": goal([1.0] * L), "child_avg_ref": goal([0.5] * L)}
surv = [c for c in children if c["alive"]][:10]
for c in surv:
    key = "child_%d" % c["id"]; G[key] = goal(c["recipe"]); print("  goal check", key, G[key], flush=True)
res = json.load(open("random_birth_results.json")); res["goal"] = dict(n_pairs=len(pairs), results=G)
json.dump(res, open("random_birth_results.json", "w"), indent=1)
print("Goal check saved")

