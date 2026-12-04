"""
build_parent_any.py - build one parent the same way the first two were built (build_parents.py, 22 Nov 2026),
on GPU or CPU, and store only its decoder layers (the rest equals the base), like persist_parents.py.

  --kind shk : Qwen2.5-0.5B fine-tuned on Shakespeare (tiny Shakespeare, Karpathy; train split only)
  --kind ta  : Qwen2.5-0.5B fine-tuned on Tamil scripture (Thiruvasagam + Thirukkural, same data and split as before)

Same recipe as build_parents.py: 256-token chunks, 8 chunks per step (micro x accum), lr 5e-5 with 20-step warm-up
and linear decay, AdamW, gradient clip 1.0, decoder layers only (embeddings, head, final norm frozen), and the same
number of steps (from the Tamil token count: 393). The English parent sees the same token budget as before
(804,864 tokens); Shakespeare is smaller, so it is read about 2.8 times over.
Only the seed changes between families. On CPU it runs in full precision (no fp16), with smaller micro-batches
and more accumulation (same 8 chunks per step).

Writes <out>/parent_<name>_layers.safetensors (+ <out>/shk_eval.pt for --kind shk: held-out Shakespeare for the gate
(validation split) and the tests (test split), never trained on).
"""
import argparse, json, math, os, random, re, time
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--kind", required=True, choices=["shk", "ta"])
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--name", default="")  # file name; default shk / ta, plus _s<seed> when the seed is not 1234
p.add_argument("--out", default="from_drive")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--seq_len", type=int, default=256)
p.add_argument("--chunks_per_step", type=int, default=8)  # micro 4 x accum 2 in the original
p.add_argument("--micro", type=int, default=0)  # 0 = automatic: 4 on GPU, 2 on CPU
p.add_argument("--max_steps", type=int, default=400)
p.add_argument("--epochs_ta", type=float, default=2.0)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--optim", default="adamw")  # adamw as the original; adafactor only if the laptop runs out of memory
p.add_argument("--save_dir", default="")  # where save points go (default: --out); needs about 4.3 GB free
p.add_argument("--save_every", type=int, default=50)  # save point every N steps, so an interruption costs at most N steps
args = p.parse_args()
name = args.name or (args.kind + ("" if args.seed == 1234 else f"_s{args.seed}"))
OUT_FILE = f"{args.out}/parent_{name}_layers.safetensors"
if os.path.exists(OUT_FILE):
    print("already built:", OUT_FILE); raise SystemExit(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu": torch.set_num_threads(os.cpu_count())
micro = args.micro or (4 if DEV == "cuda" else 2)
accum = args.chunks_per_step // micro
print(f"Building parent_{name} on {DEV} ({os.cpu_count()} threads), seed {args.seed}, micro {micro} x accum {accum}", flush=True)
torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.base)


def clean_kural(t):
    t = t.replace("<s>", "").replace("</s>", "")
    t = re.sub(r"\[INST\]\s*", "", t); t = re.sub(r"\s*\[/INST\]\s*", "\n", t)
    return t.strip()


def ids_of(text):
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def chunks(ids, n=None):
    L = args.seq_len; m = len(ids) // L
    if n: m = min(m, n)
    return ids[: m * L].view(m, L)


# Tamil data: always loaded, because the number of steps comes from it (as in build_parents.py)
tv = [r["text"].strip() for r in load_dataset("arunx/ProjectMadurai", split="train") if r["text"].strip()]
cut = int(len(tv) * 0.9)
kural = load_dataset("kodebot/Thirukural_tamil_with_meaning")
ta_train_text = "\n".join(tv[:cut]) + "\n\n" + "\n\n".join(clean_kural(r["text"]) for r in kural["train"])
ta_tr = ids_of(ta_train_text)
tok_per_step = args.chunks_per_step * args.seq_len
steps = int(min(args.max_steps, math.ceil(len(ta_tr) * args.epochs_ta / tok_per_step)))
print(f"Tamil train tokens {len(ta_tr)} -> {steps} steps (the first parents used 393)", flush=True)

if args.kind == "ta":
    train_ids = ta_tr
else:
    try:
        ds = load_dataset("karpathy/tiny_shakespeare")
        tr, va, te = (ds[s_][0]["text"] for s_ in ("train", "validation", "test"))
    except Exception as e:  # fall back to the original file, split 90 / 5 / 5 as the dataset does
        print("dataset load failed, using the original file:", e)
        import urllib.request
        txt = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode("utf-8")
        n = len(txt); tr, va, te = txt[: int(n * .9)], txt[int(n * .9): int(n * .95)], txt[int(n * .95):]
    sh_tr = ids_of(tr)
    budget = max(len(ta_tr), steps * tok_per_step)  # 804,864 tokens, as the English parent before
    train_ids = sh_tr
    torch.save(dict(en_search=chunks(ids_of(va), 16), en_test=chunks(ids_of(te), 48),
                    note="held-out Shakespeare: validation split -> gate, test split -> tests"), f"{args.out}/shk_eval.pt")
    print(f"Shakespeare train tokens {len(sh_tr)}; budget {budget} tokens = {budget / len(sh_tr):.1f} passes", flush=True)

model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV)
for n_, prm in model.named_parameters():
    prm.requires_grad = ".layers." in n_
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads(); model.config.use_cache = False
params = [q for q in model.parameters() if q.requires_grad]
if args.optim == "adafactor":
    from transformers.optimization import Adafactor
    opt = Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.0)
else:
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / steps))
X = chunks(train_ids); g = torch.Generator().manual_seed(args.seed)
order = torch.randperm(len(X), generator=g); pos = 0
model.train(); log = []; t0 = time.time(); start = 0
os.makedirs(args.save_dir or args.out, exist_ok=True)
CKPT = f"{args.save_dir or args.out}/parent_{name}_savepoint.pt"
if os.path.exists(CKPT):  # resume exactly where the last save point left off (weights, optimiser, schedule, lesson order)
    ck = torch.load(CKPT, weights_only=True)
    if ck["optim"] == args.optim and ck["seed"] == args.seed and ck["steps"] == steps:
        model.load_state_dict(ck["layers"], strict=False); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        g.set_state(ck["gen"]); order, pos, log, start = ck["order"], ck["pos"], list(ck["log"]), ck["step"]
        print(f"RESUMED from save point at step {start}/{steps}", flush=True)
    del ck
for s in range(start, steps):
    tot = 0.0
    for _ in range(accum):
        if pos + micro > len(order):
            order = torch.randperm(len(X), generator=g); pos = 0
        xb = X[order[pos:pos + micro]].to(DEV); pos += micro
        if DEV == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=xb, labels=xb).loss / accum
        else:
            loss = model(input_ids=xb, labels=xb).loss / accum
        loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True); sched.step()
    log.append(tot)
    if s % 10 == 0 or s == steps - 1:
        el = time.time() - t0
        print(f"  parent_{name} step {s + 1}/{steps} loss {tot:.3f} ({el:.0f}s, about {el / (s + 1 - start) * (steps - s - 1) / 3600:.1f} h left)", flush=True)
    if args.save_every and (s + 1) % args.save_every == 0 and s + 1 < steps:
        try:  # a failed save (e.g. disk full) must never stop the build: drop the save point and carry on
            torch.save(dict(layers={k: v.detach().cpu() for k, v in model.state_dict().items() if ".layers." in k}, opt=opt.state_dict(),
                            sched=sched.state_dict(), gen=g.get_state(), order=order, pos=pos, log=log, step=s + 1,
                            optim=args.optim, seed=args.seed, steps=steps), CKPT + ".tmp")
            os.replace(CKPT + ".tmp", CKPT); print(f"  save point written at step {s + 1} ({CKPT})", flush=True)
        except Exception as e:
            for f_ in (CKPT + ".tmp",):
                try: os.remove(f_)
                except OSError: pass
            print(f"  SAVE POINT FAILED at step {s + 1} ({e.__class__.__name__}); carrying on without save points", flush=True)
            args.save_every = 0
sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if ".layers." in k}
save_file(sd, OUT_FILE + ".tmp"); os.replace(OUT_FILE + ".tmp", OUT_FILE)
if os.path.exists(CKPT): os.remove(CKPT)  # parent finished: the save point is no longer needed (frees about 4 GB)
json.dump(dict(name=name, kind=args.kind, seed=args.seed, steps=steps, device=DEV, optim=args.optim, micro=micro, accum=accum,
               final_train_loss=float(np.mean(log[-20:])), seconds=round(time.time() - t0), loss=log),
          open(f"{args.out}/parent_{name}_build.json", "w"), indent=1)
print(f"Saved {OUT_FILE} ({len(sd)} tensors) in {time.time() - t0:.0f}s; final loss {np.mean(log[-20:]):.3f}", flush=True)
