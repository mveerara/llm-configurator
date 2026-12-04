"""
build_parents.py - two parents from one base, built the same way (LLM Configurator, 22 Nov 2026)

Parent EN: Qwen2.5-0.5B fine-tuned on English Wikipedia (WikiText-2 train).
Parent TA: Qwen2.5-0.5B fine-tuned on Tamil scripture: Thiruvasagam (Project Madurai, arunx/ProjectMadurai,
           CC-BY-3.0) + Thirukkural couplets with Tamil commentary (kodebot/Thirukural_tamil_with_meaning, Apache-2.0).

Same recipe for both: same steps, batch, learning rate, seed. Embeddings (tied with the output head) and the
final norm are frozen, so the frame is shared and untouched (check 5); only decoder layers 1-24 change.
Held-out text is split off before training and never seen by either parent.
"""
import argparse, json, math, os, random, re, time
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--out", default="/content/models")
p.add_argument("--seq_len", type=int, default=256)
p.add_argument("--micro", type=int, default=4)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--max_steps", type=int, default=400)
p.add_argument("--epochs_ta", type=float, default=2.0)  # steps = Tamil tokens x epochs / tokens per step (capped)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--seed", type=int, default=1234)
args = p.parse_args()
DEV = "cuda"
torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.base)

# ---------------- data
def clean_kural(t):
    t = t.replace("<s>", "").replace("</s>", "")
    t = re.sub(r"\[INST\]\s*", "", t); t = re.sub(r"\s*\[/INST\]\s*", "\n", t)
    return t.strip()

tv = [r["text"].strip() for r in load_dataset("arunx/ProjectMadurai", split="train") if r["text"].strip()]
cut = int(len(tv) * 0.9)
kural = load_dataset("kodebot/Thirukural_tamil_with_meaning")
k_train = [clean_kural(r["text"]) for r in kural["train"]]
k_test = [clean_kural(r["text"]) for r in kural["test"]]
ta_train_text = "\n".join(tv[:cut]) + "\n\n" + "\n\n".join(k_train)
ta_test_text = "\n".join(tv[cut:]) + "\n\n" + "\n\n".join(k_test)

w2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
en_train_text = "\n".join(t for t in w2["train"]["text"] if t.strip())
en_test_text = "\n".join(t for t in w2["test"]["text"] if t.strip())
gsm = load_dataset("openai/gsm8k", "main", split="test")
gen_test_text = "\n\n".join(r["question"] for r in gsm)  # English, not Wikipedia: general ability check


def ids_of(text):
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def chunks(ids, n=None):
    L = args.seq_len; m = len(ids) // L
    if n: m = min(m, n)
    return ids[: m * L].view(m, L)


ta_tr, ta_te = ids_of(ta_train_text), ids_of(ta_test_text)
en_tr_full, en_te, gen_te = ids_of(en_train_text), ids_of(en_test_text), ids_of(gen_test_text)
tok_per_step = args.micro * args.accum * args.seq_len
steps = int(min(args.max_steps, math.ceil(len(ta_tr) * args.epochs_ta / tok_per_step)))
en_tr = en_tr_full[: max(len(ta_tr), steps * tok_per_step)]  # same amount of English as Tamil is seen

# search sets (used by the breeding search) and test sets (final report only), disjoint
ta_test_c, en_test_c, gen_c = chunks(ta_te), chunks(en_te), chunks(gen_te, 32)
n_search_ta = max(4, len(ta_test_c) // 3)
data = dict(
    ta_search=ta_test_c[:n_search_ta], ta_test=ta_test_c[n_search_ta:],
    en_search=en_test_c[:16], en_test=en_test_c[16:16 + 48], gen_test=gen_c,
    kural_test=k_test,
)
torch.save(data, f"{args.out}/eval_data.pt")
stats = dict(
    tamil_train_tokens=len(ta_tr), tamil_heldout_tokens=len(ta_te), thiruvasagam_lines=len(tv),
    kural_train=len(k_train), kural_test=len(k_test), english_train_tokens_used=len(en_tr),
    tamil_chars_per_token=round(len(ta_train_text) / len(ta_tr), 2),
    english_chars_per_token=round(len(en_train_text) / len(en_tr_full), 2),
    steps=steps, tokens_per_step=tok_per_step, lr=args.lr, seed=args.seed,
    search_chunks=dict(ta=n_search_ta, en=16), test_chunks=dict(ta=len(data["ta_test"]), en=len(data["en_test"]), gen=len(gen_c)),
)
print(json.dumps(stats, indent=1))


# ---------------- fine-tune
def train(name, ids):
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(DEV)
    for n_, prm in model.named_parameters():
        prm.requires_grad = ".layers." in n_          # decoder layers only; embeddings, head, final norm frozen
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / steps))
    try:
        scaler = torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler()
    X = chunks(ids); g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(X), generator=g); pos = 0
    model.train(); log = []; t0 = time.time()
    for s in range(steps):
        tot = 0.0
        for _ in range(args.accum):
            if pos + args.micro > len(order):
                order = torch.randperm(len(X), generator=g); pos = 0
            xb = X[order[pos:pos + args.micro]].to(DEV); pos += args.micro
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=xb, labels=xb).loss / args.accum
            scaler.scale(loss).backward(); tot += loss.item()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        log.append(tot)
        if s % 25 == 0 or s == steps - 1:
            print(f"  {name} step {s + 1}/{steps} loss {tot:.3f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval(); model.config.use_cache = True
    d = f"{args.out}/parent_{name}"
    model.save_pretrained(d, safe_serialization=True); tok.save_pretrained(d)
    del model, opt; torch.cuda.empty_cache()
    return log


logs = {}
for name, ids in (("en", en_tr), ("ta", ta_tr)):
    print(f"Training parent {name}: {steps} steps")
    logs[name] = train(name, ids)
stats["final_train_loss"] = {k: float(np.mean(v[-20:])) for k, v in logs.items()}
json.dump(dict(stats=stats, loss=logs), open(f"{args.out}/parents_build.json", "w"))
json.dump(stats, open("parents_build_stats.json", "w"), indent=1)
print("Parents saved:", os.listdir(args.out))
