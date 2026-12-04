"""
upbringing.py - "the mother points at the elephant": band-gated gentle correction after birth (22 Nov 2026)

Every model gets the SAME upbringing: pairs of a kural (Tamil) and its English meaning, the "pointing".
The Tamil parent already knows these kurals in Tamil; the English meaning is the new word for a known thing.
Correction is gentle (small learning rate, loss only on the English meaning) and band-gated: every check,
if inherited skill (English Wikipedia or Tamil scripture perplexity) rises more than BAND (2%) above the model's
own value at birth, the upbringing stops and the last within-band state is kept.

Models brought up: base, parent EN, parent TA, child avg (50/50), child walk (recipe from the 22 Nov run),
and a control: child avg brought up with SHUFFLED pairs (each kural with a wrong meaning), so any gain
from mere format is separated from gain from real pointing.

Bridge test on kurals that are in neither the Tamil parent's training nor the upbringing.
"""
import argparse, json, re, time, copy, gc
import numpy as np, torch
import torch.nn.functional as Fn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--steps", type=int, default=150)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--micro", type=int, default=4)   # the batch is split into micro-batches to keep GPU memory low
p.add_argument("--check_every", type=int, default=25)
p.add_argument("--band", type=float, default=0.02)
p.add_argument("--halvings", type=int, default=4)  # on leaving the band: go back to the last good state, halve the step size
p.add_argument("--seed", type=int, default=21)
p.add_argument("--run_name", default="upbringing")
p.add_argument("--models_list", default="base,parent_en,parent_ta,child_avg,child_walk,child_avg_shuffled")
args = p.parse_args()
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(f"{args.models}/parent_en")
if tok.pad_token is None: tok.pad_token = tok.eos_token
D = torch.load(f"{args.models}/eval_data.pt", weights_only=False)
WALK = [0.75, 0.75, 0.75, 0.75, 0.0, 0.0, 0.0, 0.0, 0.75, 0.75, 0.75, 0.0, 0.0, 0.0, 0.0,
        0.75, 0.75, 0.75, 0.75, 0.75, 0.0, 0.5, 0.5, 0.5]

# ---------------- pointing data
norm = lambda t: re.sub(r"[^஀-௿]", "", t)
def couplet(t): return norm(re.sub(r"\[/INST\].*", "", t.replace("<s>[INST]", ""), flags=re.S))
kb = load_dataset("kodebot/Thirukural_tamil_with_meaning")
seen_ta = {couplet(r["text"]) for r in kb["train"]}; unseen_ta = {couplet(r["text"]) for r in kb["test"]}
en = [(r["Kural"].strip(), r["EnglishMeaning"].strip()) for r in load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
      if r["Kural"] and r["EnglishMeaning"]]
test_pairs = [x for x in en if norm(x[0]) in unseen_ta]
if len(test_pairs) < 60:  # spelling differences between datasets: fall back to kurals not in the Tamil training set
    test_pairs = [x for x in en if norm(x[0]) not in seen_ta]
rng = np.random.default_rng(11)
test_pairs = [test_pairs[i] for i in rng.permutation(len(test_pairs))[:120]]
test_set = {norm(k) for k, _ in test_pairs}
pool = [x for x in en if norm(x[0]) not in test_set]
shuffled = list(zip([k for k, _ in pool], [pool[i][1] for i in np.random.default_rng(3).permutation(len(pool))]))
print(f"pointing pairs for upbringing: {len(pool)}; held-out bridge pairs: {len(test_pairs)}")
PROMPT = "{}\nIn English:"


@torch.no_grad()
def ppl(model, X, bs=8):
    nll, n = 0.0, 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=xb).logits.float()
        nll += Fn.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum").item()
        n += xb[:, 1:].numel()
    return float(np.exp(nll / n))


@torch.no_grad()
def cond_nll(model, prefix, target):
    a = tok(prefix, add_special_tokens=False).input_ids; b = tok(target, add_special_tokens=False).input_ids
    x = torch.tensor([a + b], device=DEV)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(input_ids=x).logits.float()[0, len(a) - 1:-1]
    return float(Fn.cross_entropy(lg, torch.tensor(b, device=DEV)).item())


def bridge_gen(model, pairs):
    r = np.random.default_rng(5); N = len(pairs); hit = 0
    for i, (k, e) in enumerate(pairs):
        cands = [i] + list(r.choice([j for j in range(N) if j != i], 4, replace=False))
        s = [cond_nll(model, PROMPT.format(k), " " + pairs[j][1]) for j in cands]
        hit += int(np.argmin(s) == 0)
    return hit / N


@torch.no_grad()
def bridge_rep(model, pairs, layer=18):
    def pooled(text):
        x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            h = model(input_ids=x, output_hidden_states=True).hidden_states[layer][0, 1:].float().clone()
        h[:, [62, 490]] = 0
        return h.mean(0)
    A = torch.stack([pooled(k) for k, _ in pairs]); B = torch.stack([pooled(e) for _, e in pairs])
    A = Fn.normalize(A - A.mean(0), dim=-1); B = Fn.normalize(B - B.mean(0), dim=-1)
    return float(((A @ B.T).argmax(1) == torch.arange(len(pairs), device=DEV)).float().mean())


@torch.no_grad()
def explain(model, k):
    x = tok(PROMPT.format(k), return_tensors="pt").to(DEV)
    out = model.generate(**x, max_new_tokens=40, do_sample=False, repetition_penalty=1.3, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


def batch_of(pairs, idx):
    seqs, labs = [], []
    for i in idx:
        k, e = pairs[i]
        a = tok(PROMPT.format(k), add_special_tokens=False).input_ids
        b = tok(" " + e, add_special_tokens=False).input_ids + [tok.eos_token_id]
        seqs.append(a + b); labs.append([-100] * len(a) + b)
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id); lab = torch.full((len(seqs), L), -100); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, (s, l) in enumerate(zip(seqs, labs)):
        ids[j, :len(s)] = torch.tensor(s); lab[j, :len(l)] = torch.tensor(l); att[j, :len(s)] = 1
    return ids.to(DEV), lab.to(DEV), att.to(DEV)


SMALL = test_pairs[:60]


def snapshot(model):
    return dict(en=ppl(model, D["en_search"]), ta=ppl(model, D["ta_search"]), bridge=bridge_gen(model, SMALL))


def bring_up(model, pairs, name):
    torch.manual_seed(args.seed)
    for n_, q in model.named_parameters():
        q.requires_grad = ".layers." in n_
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    try:
        scaler = torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler()
    birth = snapshot(model); hist = [dict(step=0, **birth)]
    good = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".layers." in k}
    order = np.random.default_rng(args.seed).permutation(len(pairs)); pos = 0; stopped = None; t0 = time.time()
    halvings = 0; kept_step = 0
    for s in range(1, args.steps + 1):
        model.train()
        if pos + args.batch > len(order): order = np.random.default_rng(args.seed + s).permutation(len(pairs)); pos = 0
        idx = order[pos:pos + args.batch]; pos += args.batch; tot = 0.0
        for j in range(0, len(idx), args.micro):
            ids, lab, att = batch_of(pairs, idx[j:j + args.micro])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss * len(ids) / len(idx)
            scaler.scale(loss).backward(); tot += loss.item()
            del ids, lab, att
        loss = torch.tensor(tot)
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if s % args.check_every == 0 or s == args.steps:
            model.eval(); snap = snapshot(model); hist.append(dict(step=s, loss=float(loss.item()), **snap))
            rise = max(snap["en"] / birth["en"] - 1, snap["ta"] / birth["ta"] - 1)
            hist[-1]["lr"] = opt.param_groups[0]["lr"]; hist[-1]["rise"] = rise
            print(f"  {name} step {s}: EN {snap['en']:.2f} TA {snap['ta']:.3f} bridge {snap['bridge']:.0%} "
                  f"(inherited skill rise {rise:+.2%}, lr {opt.param_groups[0]['lr']:.1e}) {time.time() - t0:.0f}s", flush=True)
            if rise > args.band:
                model.load_state_dict(good, strict=False); hist[-1]["reverted"] = True
                if halvings >= args.halvings:
                    stopped = kept_step; print(f"  {name}: still leaves the band at the smallest step; keeping step {kept_step}"); break
                halvings += 1
                for gp in opt.param_groups: gp["lr"] /= 2
                opt.state.clear()
                print(f"  {name}: left the band; back to step {kept_step}, gentler (lr {opt.param_groups[0]['lr']:.1e})")
                continue
            good = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".layers." in k}
            kept_step = s
    for q in model.parameters(): q.requires_grad = False
    model.eval(); del opt, scaler, good; gc.collect(); torch.cuda.empty_cache()
    return hist, dict(stopped_at=stopped, kept_step=kept_step, halvings=halvings)


def final_eval(model):
    return dict(ppl_en=ppl(model, D["en_test"]), ppl_ta=ppl(model, D["ta_test"]), ppl_gen=ppl(model, D["gen_test"]),
                bridge_gen=bridge_gen(model, test_pairs), bridge_rep_L18=bridge_rep(model, test_pairs),
                explain=[(k, e, explain(model, k)) for k, e in test_pairs[:4]])


P_en = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_en", torch_dtype=torch.float32)
P_ta = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone() for q in l.parameters()] for l in P_ta.model.layers]
del P_ta


def make(kind):
    if kind == "base": return AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV).eval()
    m = copy.deepcopy(P_en).to(DEV).eval()
    W = {"parent_en": [0.0] * 24, "parent_ta": [1.0] * 24, "child_avg": [0.5] * 24, "child_avg_shuffled": [0.5] * 24,
         "child_walk": WALK}[kind]
    with torch.no_grad():
        for k, w in enumerate(W):
            for q, e, t in zip(m.model.layers[k].parameters(), EN[k], TA[k]):
                q.copy_((e + w * (t - e)).to(DEV))
    return m


R = {}
try:
    _prev = json.load(open("upbringing_results.json", encoding="utf-8"))
    if _prev.get("args", {}).get("run_name") == args.run_name: R = _prev["results"]; print("resuming; already done:", list(R))
except Exception:
    pass
for kind in [x.strip() for x in args.models_list.split(",") if x.strip()]:
    if kind in R: continue
    print(f"\n=== {kind}")
    m = make(kind); before = final_eval(m)
    hist, info = bring_up(m, shuffled if kind == "child_avg_shuffled" else pool, kind)
    after = final_eval(m)
    R[kind] = dict(before=before, after=after, history=hist, stopped_at=info["stopped_at"], kept_step=info["kept_step"],
                   halvings=info["halvings"])
    print(f"  bridge (held-out, choose the right English meaning of 5): {before['bridge_gen']:.0%} -> {after['bridge_gen']:.0%}")
    del m; gc.collect(); torch.cuda.empty_cache()
    json.dump(dict(args=vars(args), n_pool=len(pool), n_test=len(test_pairs), results=R),
              open("upbringing_results.json", "w"), ensure_ascii=False, indent=1)  # saved after every model
    print(f"  GPU memory in use after {kind}: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
json.dump(dict(args=vars(args), n_pool=len(pool), n_test=len(test_pairs), results=R),
          open("upbringing_results.json", "w"), ensure_ascii=False, indent=1)
print("Saved upbringing_results.json")
