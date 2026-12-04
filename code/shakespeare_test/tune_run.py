"""
tune_run.py - one run requested from the Tuning Explorer UI. Same as shakespeare_child.py plus two settings: --merge_w, --learn_layers.

shakespeare_child.py - the Shakespeare test (29 Nov 2026). Identical to upbringing_rep.py (same base, same 50/50 merge,
same band gate, fresh noise, same upbringing on kural -> English meaning pairs) with three changes only:
  --en_name / --ta_name pick which parent layer files to merge (parent_<name>_layers.safetensors), so the English
  parent can be the Shakespeare parent and a second family (seed 4321) can be used;
  --en_eval swaps the English skill the gate protects from Wikipedia to held-out Shakespeare;
  every evaluation writes the English meaning of all 120 held-out kurals (explain_all), so the voice can be scored.
Also a reference pass (no training): base and both parents, perplexity only, for the inheritance check.

(upbringing_rep.py text:)
upbringing_v3_any.py (runs on GPU or CPU) - wider bands and fresh noise during learning (27 Nov 2026)

v3 changes, asked for on 27 Nov: (1) the band is a setting to test, not a fixed 2%: each model is brought up at
several bands (default 2%, 5%, 10%); (2) learning happens in noise: during every training step, fresh Gaussian
noise (sigma x each token's RMS, frame dimensions 62 and 490 masked) is added to every decoder layer's output.
Each run draws its own random seed, recorded in the results, so no two runs see the same noise.
Also scored: modern Tamil (Tamil Wikipedia) and open prompts. Everything else as v2.

(v1 text:) "the mother points at the elephant": band-gated gentle correction after birth (22 Nov 2026)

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
p.add_argument("--lr", type=float, default=5e-6)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--micro", type=int, default=0)  # 0 = automatic: 4 on GPU, 2 on CPU (same batch, less memory)   # the batch is split into micro-batches to keep GPU memory low
p.add_argument("--check_every", type=int, default=10)
p.add_argument("--bands", default="0.02,0.05,0.10")
p.add_argument("--noise_sigma", type=float, default=0.005)  # middle of the base noise band (0.002-0.008)
p.add_argument("--copy_to", default="")
p.add_argument("--layers_dir", default="")  # folder with parent_*_layers.safetensors + eval_data.pt: build parents from the base directly (saves ~4 GB of disk)
p.add_argument("--repeats", type=int, default=2)  # fresh-noise repeats of every model x band
p.add_argument("--optim", default="auto")  # auto: AdamW on GPU, Adafactor on CPU (about 3 GB less memory)
p.add_argument("--snapshot_bridge", type=int, default=1)  # 0 = skip the bridge in the every-10-step checks (faster on CPU; the gate never uses it)
p.add_argument("--halvings", type=int, default=4)  # on leaving the band: go back to the last good state, halve the step size
p.add_argument("--seed", type=int, default=21)
p.add_argument("--run_name", default="upbringing_rep")
p.add_argument("--models_list", default="child_avg")
p.add_argument("--en_name", default="en")
p.add_argument("--ta_name", default="ta")
p.add_argument("--merge_w", type=float, default=0.5)  # share of the Tamil parent in every layer (0.5 = the 50/50 child)
p.add_argument("--learn_layers", default="all")  # "all", or "top:N" = only the last N of the 24 decoder layers learn
p.add_argument("--en_eval", default="")  # e.g. from_drive/shk_eval.pt: the English skill the gate protects becomes held-out Shakespeare
args = p.parse_args()
RES_FILE = f"{args.run_name}_results.json"; REP_FILE = f"{args.run_name}_report.txt"
import os, shutil
DEV = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
HW = {"cuda": lambda: torch.cuda.get_device_name(0), "xpu": lambda: "Intel GPU " + torch.xpu.get_device_name(0),
      "cpu": lambda: f"CPU ({os.cpu_count()} threads)"}[DEV]()
if DEV == "cpu": torch.set_num_threads(os.cpu_count())
if args.optim == "auto": args.optim = "adamw" if DEV != "cpu" else "adafactor"
if not args.micro: args.micro = 4 if DEV == "cuda" else 2  # Intel graphics shares system memory: keep it small
import contextlib
AC = (lambda: torch.autocast(DEV, dtype=torch.float16)) if DEV in ("cuda", "xpu") else contextlib.nullcontext
class _NoScaler:  # CPU runs in full precision: no loss scaling needed
    def scale(self, x): return x
    def unscale_(self, opt): pass
    def step(self, opt): opt.step()
    def update(self): pass
print("Device:", HW, flush=True)
def out(f):
    if args.copy_to and os.path.isdir(args.copy_to) and os.path.exists(f): shutil.copy(f, args.copy_to)
tok = AutoTokenizer.from_pretrained(args.base if args.layers_dir else f"{args.models}/parent_en")
if tok.pad_token is None: tok.pad_token = tok.eos_token
D = torch.load(f"{args.layers_dir or args.models}/eval_data.pt", weights_only=True)  # safe loading: tensors and text only, no code
if args.en_eval:
    _E = torch.load(args.en_eval, weights_only=True); D["en_search"], D["en_test"] = _E["en_search"], _E["en_test"]
    print(f"English skill = held-out Shakespeare ({len(D['en_search'])} gate chunks, {len(D['en_test'])} test chunks)")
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
def ppl(model, X, bs=None):
    bs = bs or (8 if DEV == "cuda" else 1)  # Intel graphics shares system memory: one at a time as on CPU  # on CPU, one sequence at a time: the logits of 8 x 256 tokens alone need 1.2 GB
    nll, n = 0.0, 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV)
        with AC():
            lg = model(input_ids=xb).logits.float()
        nll += Fn.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum").item()
        n += xb[:, 1:].numel()
    return float(np.exp(nll / n))


@torch.no_grad()
def cond_nll(model, prefix, target):
    a = tok(prefix, add_special_tokens=False).input_ids; b = tok(target, add_special_tokens=False).input_ids
    x = torch.tensor([a + b], device=DEV)
    with AC():
        lg = model(input_ids=x).logits.float()[0, len(a) - 1:-1]
    return float(Fn.cross_entropy(lg, torch.tensor(b, device=DEV)).item())


LAST_HITS = []
def bridge_gen(model, pairs):
    r = np.random.default_rng(5); N = len(pairs); hits = []
    for i, (k, e) in enumerate(pairs):
        cands = [i] + list(r.choice([j for j in range(N) if j != i], 4, replace=False))
        s = [cond_nll(model, PROMPT.format(k), " " + pairs[j][1]) for j in cands]
        hits.append(int(np.argmin(s) == 0))
    LAST_HITS[:] = hits  # per-item answers, kept for the paired test
    return sum(hits) / N


@torch.no_grad()
def bridge_rep(model, pairs, layer=18):
    def pooled(text):
        x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
        with AC():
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
    return dict(en=ppl(model, D["en_search"]), ta=ppl(model, D["ta_search"]), bridge=bridge_gen(model, SMALL) if args.snapshot_bridge else float("nan"))


# ---------------- fresh noise during learning
NOISE = dict(on=False, gen=None)
def add_noise(module, inp, output):
    if not (NOISE["on"] and module.training): return output
    h = output[0] if isinstance(output, tuple) else output
    rms = h.detach().float().pow(2).mean(-1, keepdim=True).sqrt()
    n = torch.randn(h.shape, generator=NOISE["gen"], device=h.device, dtype=torch.float32) * args.noise_sigma * rms
    n[..., [62, 490]] = 0
    h = h + n.to(h.dtype)
    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

def bring_up(model, pairs, name):
    torch.manual_seed(RUN_SEED)
    hooks = [l.register_forward_hook(add_noise) for l in model.model.layers]
    NOISE["on"] = True
    for n_, q in model.named_parameters():
        q.requires_grad = ".layers." in n_ and (args.learn_layers == "all" or int(n_.split(".layers.")[1].split(".")[0]) >= 24 - int(args.learn_layers.split(":")[1]))
    params = [q for q in model.parameters() if q.requires_grad]
    if args.optim == "adafactor":  # factored second moment, no first moment: optimizer memory near zero
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(DEV) if DEV in ("cuda", "xpu") else _NoScaler()
    birth = snapshot(model); hist = [dict(step=0, **birth)]
    good = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".layers." in k}
    order = np.random.default_rng(RUN_SEED).permutation(len(pairs)); pos = 0; stopped = None; t0 = time.time()
    halvings = 0; kept_step = 0
    for s in range(1, args.steps + 1):
        model.train()
        if pos + args.batch > len(order): order = np.random.default_rng(RUN_SEED + s).permutation(len(pairs)); pos = 0
        idx = order[pos:pos + args.batch]; pos += args.batch; tot = 0.0
        for j in range(0, len(idx), args.micro):
            ids, lab, att = batch_of(pairs, idx[j:j + args.micro])
            with AC():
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
            if rise > BAND:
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
    NOISE["on"] = False
    for hk in hooks: hk.remove()
    for q in model.parameters(): q.requires_grad = False
    model.eval(); del opt, scaler, good; gc.collect(); torch.cuda.empty_cache()
    return hist, dict(stopped_at=stopped, kept_step=kept_step, halvings=halvings)


wt = load_dataset("wikimedia/wikipedia", "20231101.ta", split="train", streaming=True)
_tw = tok("\n".join(r["text"] for _, r in zip(range(300), wt)), return_tensors="pt", add_special_tokens=False).input_ids[0]
TAWIKI = _tw[: (len(_tw) // 256) * 256].view(-1, 256)[:40]
PROMPTS = ["மழை", "பயணம்", "அம்மா", "கடல்", "Who has seen the wind?", "The rain began to fall"]
K_ALL = [(i + 1, k) for i, (k, _) in enumerate(en)]
def grams(t, n=4):
    t = norm(t); return {t[i:i + n] for i in range(len(t) - n + 1)}
KG = [(num, k, grams(k)) for num, k in K_ALL]
def kural_match(t):
    g = grams(t)
    if len(g) < 3: return None
    b = max(((len(kg & g) / max(1, len(kg)), num) for num, k, kg in KG if kg), default=None)
    return dict(kural_row=b[1], overlap=round(b[0], 2)) if b and b[0] >= 0.5 else None

@torch.no_grad()
def open_prompts(model):
    res = {}
    for pr in PROMPTS:
        outs = []
        for j in range(2):
            torch.manual_seed(100 + j)
            x = tok(pr, return_tensors="pt", add_special_tokens=False).to(DEV)
            o = model.generate(**x, max_new_tokens=60, do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                               pad_token_id=tok.eos_token_id)
            t = tok.decode(o[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip()
            outs.append(dict(text=t, kural=kural_match(t)))
        res[pr] = outs
    return res

def final_eval(model):
    return dict(ppl_en=ppl(model, D["en_test"]), ppl_ta=ppl(model, D["ta_test"]), ppl_gen=ppl(model, D["gen_test"]),
                ppl_ta_wiki=ppl(model, TAWIKI), open_prompts=open_prompts(model),
                bridge_gen=bridge_gen(model, test_pairs), bridge_items=list(LAST_HITS), bridge_rep_L18=bridge_rep(model, test_pairs),
                explain_all=[explain(model, k) for k, _ in test_pairs])


if args.layers_dir:
    # low-memory path: the parents' layers are read straight from the files on disk when a model is made (memory-mapped),
    # so no full parent models are held in memory
    from safetensors import safe_open
    LF = {nm: safe_open(f"{args.layers_dir}/parent_{fn}_layers.safetensors", framework="pt") for nm, fn in (("en", args.en_name), ("ta", args.ta_name))}
    EN = TA = None
else:
    P_en = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_en", torch_dtype=torch.float32)
    P_ta = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
    EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
    TA = [[q.detach().clone() for q in l.parameters()] for l in P_ta.model.layers]
    del P_ta, P_en; gc.collect()  # keep only the layer weights in memory


def layer_pair(m, k):
    if EN is not None: return list(zip(m.model.layers[k].parameters(), EN[k], TA[k]))
    out = []
    for n_, q in m.model.layers[k].named_parameters():
        key = f"model.layers.{k}.{n_}"
        out.append((q, LF["en"].get_tensor(key), LF["ta"].get_tensor(key)))
    return out


def make(kind):
    if kind == "base": return AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV).eval()
    m = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV).eval()  # every layer is overwritten below
    W = {"parent_en": [0.0] * 24, "parent_ta": [1.0] * 24, "child_avg": [args.merge_w] * 24, "child_avg_shuffled": [0.5] * 24,
         "child_walk": WALK}[kind]
    with torch.no_grad():
        for k, w in enumerate(W):
            for q, e, t in layer_pair(m, k):
                q.copy_((e + w * (t - e)).to(DEV))
    return m


R = {}
REF = {}
try:
    REF = json.load(open(RES_FILE, encoding="utf-8")).get("reference", {})
except Exception:
    pass
for kind in ("base", "parent_en", "parent_ta"):
    if kind in REF: continue
    m = make(kind); t0 = time.time()
    REF[kind] = dict(ppl_en=ppl(m, D["en_test"]), ppl_ta=ppl(m, D["ta_test"]))
    print(f"reference {kind}: English skill {REF[kind]['ppl_en']:.2f}, Tamil scripture {REF[kind]['ppl_ta']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    del m; gc.collect()
try:
    _prev = json.load(open(RES_FILE, encoding="utf-8"))
    if _prev.get("args", {}).get("run_name") == args.run_name: R = _prev["results"]; print("resuming; already done:", list(R))
except Exception:
    pass
BEFORE = {}
for kind in [x.strip() for x in args.models_list.split(",") if x.strip()]:
  for band, rpt in [(float(b), i) for b in args.bands.split(",") for i in range(1, args.repeats + 1)]:
    run = f"{kind}@{band:.0%}#r{rpt}"
    if run in R: continue
    print(f"\n=== {run}"); t_run = time.time()
    BAND = band
    RUN_SEED = args.seed + 1000 * (rpt - 1)  # repeat 1 = the original data order; later repeats shuffle the lessons differently too
    seed = int.from_bytes(os.urandom(4), "little")  # fresh noise for every run, recorded
    NOISE["gen"] = torch.Generator(device=DEV).manual_seed(seed)
    m = make(kind)
    if kind not in BEFORE: BEFORE[kind] = final_eval(m)
    before = BEFORE[kind]
    hist, info = bring_up(m, shuffled if kind == "child_avg_shuffled" else pool, run)
    after = final_eval(m)
    R[run] = dict(model=kind, band=band, repeat=rpt, data_seed=RUN_SEED, noise_seed=seed, noise_sigma=args.noise_sigma, hardware=HW,
                  seconds=round(time.time() - t_run, 1), before=before, after=after, history=hist,
                  stopped_at=info["stopped_at"], kept_step=info["kept_step"], halvings=info["halvings"])
    print(f"  {run}: kept step {info['kept_step']}, modern Tamil {before['ppl_ta_wiki']:.2f} -> {after['ppl_ta_wiki']:.2f}, "
          f"{R[run]['seconds']:.0f} s on {HW}", flush=True)
    print(f"  bridge (held-out, choose the right English meaning of 5): {before['bridge_gen']:.0%} -> {after['bridge_gen']:.0%}")
    del m; gc.collect(); torch.cuda.empty_cache()
    json.dump(dict(args=vars(args), n_pool=len(pool), n_test=len(test_pairs), test_pairs=test_pairs, pool_meanings=[e for _, e in pool], reference=REF, results=R),
              open(RES_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)  # saved after every model
    out(RES_FILE)
    if DEV == "cuda": print(f"  GPU memory in use after {run}: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
json.dump(dict(args=vars(args), n_pool=len(pool), n_test=len(test_pairs), test_pairs=test_pairs, pool_meanings=[e for _, e in pool], reference=REF, results=R),
          open(RES_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Saved upbringing_results.json")

# ---------------- report
ln = ["=" * 92, "SHAKESPEARE TEST - one family, upbringing as before (29 Nov 2026); full verdict: shakespeare_report.py", "=" * 92,
      f"hardware: {HW}; noise sigma {args.noise_sigma} x token RMS on every layer during training; lr {args.lr}, up to {args.steps} steps", "",
      f"   {'run':<16}{'kept step':>10}{'EN':>14}{'TA scr.':>15}{'gen. EN':>15}{'modern TA':>15}{'bridge':>13}{'time s':>8}"]
for run, r in R.items():
    b, a = r["before"], r["after"]
    f = lambda k, d=2: f"{b[k]:.{d}f}->{a[k]:.{d}f}"
    ln.append(f"   {run:<16}{r['kept_step']:>10}{f('ppl_en'):>14}{f('ppl_ta', 3):>15}{f('ppl_gen'):>15}{f('ppl_ta_wiki'):>15}"
              f"{b['bridge_gen']:>6.0%}->{a['bridge_gen']:<5.0%}{r['seconds']:>8.0f}")
ln += ["", "Noise seeds (fresh per run): " + ", ".join(f"{k} {v['noise_seed']}" for k, v in R.items()), "",
       "Open prompts after upbringing (2 samples each; kural match flagged):"]
for run, r in R.items():
    ln.append(f"-- {run}")
    for pr, outs in r["after"]["open_prompts"].items():
        for o in outs:
            ln.append(f"   [{pr}] {o['text'][:160].replace(chr(10), ' / ')}" + (f"  <- KURAL row {o['kural']['kural_row']}" if o["kural"] else ""))
from math import comb
def sign_test(gain, loss):  # exact two-sided test: are new right answers more than new wrong ones?
    n = gain + loss
    if n == 0: return 1.0
    k = min(gain, loss)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
ln += ["", "PAIRED TEST on the 120 held-out kurals (same items before and after; gained = wrong before, right after):",
       f"   {'model @ band':<16}{'repeats':>8}{'bridge after (mean)':>21}{'gained':>8}{'lost':>6}{'p (sign test)':>15}"]
groups = {}
for run, r in R.items():
    if "bridge_items" not in r["before"]: continue
    groups.setdefault((r["model"], r["band"]), []).append(r)
for (kind, band), rs in groups.items():
    g = sum(sum(1 for x, y in zip(r["before"]["bridge_items"], r["after"]["bridge_items"]) if x == 0 and y == 1) for r in rs)
    l = sum(sum(1 for x, y in zip(r["before"]["bridge_items"], r["after"]["bridge_items"]) if x == 1 and y == 0) for r in rs)
    mean_after = np.mean([r["after"]["bridge_gen"] for r in rs])
    ln.append(f"   {kind + ' @ ' + format(band, '.0%'):<16}{len(rs):>8}{mean_after:>21.1%}{g:>8}{l:>6}{sign_test(g, l):>15.3f}")
ln += ["   (gained/lost are summed over repeats; p < 0.05 means the rise is unlikely to be chance)"]
txt = "\n".join(ln); print(txt); open(REP_FILE, "w", encoding="utf-8").write(txt); out(REP_FILE)
