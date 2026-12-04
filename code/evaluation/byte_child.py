"""
byte_child.py - byte-level child (TC-4.11 / H12), open prompts (blind), and the inside-the-child lens (26 Nov 2026)

1. BYTE-LEVEL READING. Both languages are fed as raw UTF-8 bytes, one byte per position, using the 256
   single-byte entries already in Qwen's vocabulary (no new tokenizer). English: 1 byte per letter; Tamil:
   3 bytes per letter. The model is "brought up" on bytes with the parents' recipe (decoder layers only,
   embeddings/head/final norm frozen, same lr and seed), half English and half Tamil scripture.
   Three models get the same byte upbringing:
     child_avg  (50/50 child)            - the test
     parent_ta  (Tamil parent)           - control planned in TC-4.11
     base       (untouched Qwen)         - control: does inheritance matter at all?
   Score: bits per byte (bpb) on held-out English, held-out Tamil scripture and modern Tamil (Tamil
   Wikipedia, unseen by everyone). Bits per byte is comparable between byte models and token models.
2. OPEN PROMPTS (no translation asked). Tamil and English prompts; 3 sampled continuations per model.
   Written blind (labels shuffled) for human marking; kural matching is automatic.
3. INSIDE LENS. For 120 unseen kurals and their English meanings: at each layer, does the model place a
   kural nearest to its own meaning (retrieval among 120; chance 0.8%)?
Every stage is timed; hardware is recorded.
"""
import argparse, json, math, os, random, re, time, gc, shutil
import numpy as np, torch
import torch.nn.functional as Fn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

p = argparse.ArgumentParser()
p.add_argument("--models", default="/content/models")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--steps", type=int, default=393)
p.add_argument("--seq_len", type=int, default=512)      # bytes per sequence
p.add_argument("--micro", type=int, default=4)
p.add_argument("--accum", type=int, default=2)          # one English and one Tamil micro-batch per step
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--eval_bytes", type=int, default=24000)  # bytes of each held-out text
p.add_argument("--copy_to", default="")
p.add_argument("--byte_models", default="child_avg,parent_ta,base")
args = p.parse_args()
DEV = "cuda"
assert torch.cuda.is_available(), "This run needs a GPU (training)."
HW = torch.cuda.get_device_name(0)
T0 = time.time(); TIMES = {}
def tick(name, t): TIMES[name] = round(time.time() - t, 1); print(f"[time] {name}: {TIMES[name]} s on {HW}", flush=True)
def out(name):
    if args.copy_to and os.path.isdir(args.copy_to) and os.path.exists(name): shutil.copy(name, args.copy_to)

tok = AutoTokenizer.from_pretrained(args.base)
L = 24

# ---------------- byte vocabulary: Qwen's byte-level BPE keeps all 256 single bytes as tokens
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = bytes_to_unicode()
BYTE_ID = [tok.convert_tokens_to_ids(B2U[b]) for b in range(256)]
assert all(isinstance(i, int) and i >= 0 and i != tok.unk_token_id for i in BYTE_ID), "byte tokens missing"
assert len(set(BYTE_ID)) == 256
ID2BYTE = {i: b for b, i in enumerate(BYTE_ID)}
BYTE_T = torch.tensor(BYTE_ID)
def benc(text): return BYTE_T[torch.from_numpy(np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64))]
def bdec(ids): return bytes(ID2BYTE[i] for i in ids if i in ID2BYTE).decode("utf-8", errors="ignore")
print("byte vocabulary OK (256 single-byte tokens)", flush=True)

# ---------------- data (same sources and split as build_parents.py)
t = time.time()
def clean_kural(s):
    s = s.replace("<s>", "").replace("</s>", "")
    s = re.sub(r"\[INST\]\s*", "", s); s = re.sub(r"\s*\[/INST\]\s*", "\n", s)
    return s.strip()
tv = [r["text"].strip() for r in load_dataset("arunx/ProjectMadurai", split="train") if r["text"].strip()]
cut = int(len(tv) * 0.9)
kural = load_dataset("kodebot/Thirukural_tamil_with_meaning")
k_train = [clean_kural(r["text"]) for r in kural["train"]]; k_test = [clean_kural(r["text"]) for r in kural["test"]]
ta_train_text = "\n".join(tv[:cut]) + "\n\n" + "\n\n".join(k_train)
ta_test_text = "\n".join(tv[cut:]) + "\n\n" + "\n\n".join(k_test)
w2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
en_train_text = "\n".join(x for x in w2["train"]["text"] if x.strip())
en_test_text = "\n".join(x for x in w2["test"]["text"] if x.strip())
wt = load_dataset("wikimedia/wikipedia", "20231101.ta", split="train", streaming=True)
tawiki_text = "\n".join(r["text"] for _, r in zip(range(300), wt))

def first_bytes(text, n):  # cut at a character boundary
    out_, k = [], 0
    for ch in text:
        b = len(ch.encode("utf-8"))
        if k + b > n: break
        out_.append(ch); k += b
    return "".join(out_)
EVAL = {"english": first_bytes(en_test_text, args.eval_bytes),
        "tamil_scripture": first_bytes(ta_test_text, args.eval_bytes),
        "modern_tamil": first_bytes(tawiki_text, args.eval_bytes)}
EN_B, TA_B = benc(en_train_text), benc(ta_train_text)
S = args.seq_len
EN_X = EN_B[: len(EN_B) // S * S].view(-1, S); TA_X = TA_B[: len(TA_B) // S * S].view(-1, S)
print("byte sequences: English", len(EN_X), "Tamil", len(TA_X), "| Tamil bytes per letter ~",
      round(len(ta_train_text.encode()) / max(1, len(ta_train_text)), 2), flush=True)

# unseen kurals with English meanings (inside lens) and all kurals (for matching)
norm = lambda s: re.sub(r"[^஀-௿]", "", s)
def couplet(s): return norm(re.sub(r"\[/INST\].*", "", s.replace("<s>[INST]", ""), flags=re.S))
seen = {couplet(r["text"]) for r in kural["train"]}; unseen = {couplet(r["text"]) for r in kural["test"]}
KE = load_dataset("udit-k/Thirukural-EnglishMeaning", split="train")
print("kural dataset columns:", KE.column_names, flush=True)
numcol = next((c for c in KE.column_names if c.lower() in ("number", "kural_no", "kuralno", "no", "id", "kural_number", "s.no")), None)
ALL_K = []
for i, r in enumerate(KE):
    if r["Kural"]:
        try: num = int(r[numcol]) if numcol else i + 1
        except Exception: num = i + 1
        ALL_K.append((num, r["Kural"].strip(), (r["EnglishMeaning"] or "").strip()))
pairs = [(k, e) for _, k, e in ALL_K if e and norm(k) in unseen]
if len(pairs) < 60: pairs = [(k, e) for _, k, e in ALL_K if e and norm(k) not in seen]
pairs = [pairs[i] for i in np.random.default_rng(11).permutation(len(pairs))[:120]]
tick("data", t)

# ---------------- models
P_en = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_en", torch_dtype=torch.float32)
P_ta = AutoModelForCausalLM.from_pretrained(f"{args.models}/parent_ta", torch_dtype=torch.float32)
EN = [[q.detach().clone() for q in l.parameters()] for l in P_en.model.layers]
TA = [[q.detach().clone() for q in l.parameters()] for l in P_ta.model.layers]
del P_en, P_ta; gc.collect()

def make(kind):
    m = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    if kind != "base":
        w = {"parent_en": 0.0, "parent_ta": 1.0, "child_avg": 0.5}[kind]
        with torch.no_grad():
            for k in range(L):
                for q, e, t_ in zip(m.model.layers[k].parameters(), EN[k], TA[k]): q.copy_(e + w * (t_ - e))
    return m.to(DEV).eval()

# ---------------- measurements
@torch.no_grad()
def bpb(model, text, byte_mode, win):
    ids = benc(text) if byte_mode else tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    nll = 0.0
    for i in range(0, len(ids) - 1, win):
        x = ids[i:i + win].unsqueeze(0).to(DEV)
        if x.shape[1] < 2: continue
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=x).logits.float()[0, :-1]
        nll += Fn.cross_entropy(lg, x[0, 1:], reduction="sum").item()
    return nll / math.log(2) / len(text.encode("utf-8"))

def all_bpb(model, byte_mode):
    return {k: round(bpb(model, v, byte_mode, 512 if byte_mode else 256), 4) for k, v in EVAL.items()}

class OnlyBytes(LogitsProcessor):
    def __init__(self):
        self.mask = None
    def __call__(self, input_ids, scores):
        if self.mask is None or self.mask.shape[-1] != scores.shape[-1]:
            self.mask = torch.full((scores.shape[-1],), float("-inf"), device=scores.device); self.mask[BYTE_T.to(scores.device)] = 0
        return scores + self.mask

TA_PROMPTS = ["மழை", "பயணம்", "அம்மா", "கடல்", "ஒரு நாள் காலையில்", "என் ஊரில்"]
EN_PROMPTS = ["Who has seen the wind?", "Except for the Marabar Caves", "The rain began to fall", "My mother always said", "The journey"]
N_SAMPLES = 3

@torch.no_grad()
def generate(model, prompt, byte_mode, seed):
    torch.manual_seed(seed)
    if byte_mode:
        x = benc(prompt).unsqueeze(0).to(DEV)
        o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=240, do_sample=True,
                           temperature=0.8, top_p=0.9, repetition_penalty=1.1, logits_processor=LogitsProcessorList([OnlyBytes()]),
                           pad_token_id=tok.eos_token_id)
        return bdec(o[0, x.shape[1]:].tolist()).strip()
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEV)
    o = model.generate(**x, max_new_tokens=70, do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1,
                       pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip()

def samples(model, byte_mode):
    return {pr: [generate(model, pr, byte_mode, 100 + j) for j in range(N_SAMPLES)] for pr in TA_PROMPTS + EN_PROMPTS}

def grams(s, n=4):
    s = norm(s); return {s[i:i + n] for i in range(len(s) - n + 1)}
K_GRAMS = [(num, k, grams(k)) for num, k, _ in ALL_K]
def kural_match(textout):
    g = grams(textout)
    if len(g) < 3: return None
    best = max(((len(kg & g) / max(1, len(kg)), num, k) for num, k, kg in K_GRAMS if kg), default=None)
    if best and best[0] >= 0.5:
        return dict(kural_no=best[1], overlap=round(best[0], 2), kural=best[2], rain_chapter=11 <= best[1] <= 20)
    return None

@torch.no_grad()
def inside(model, byte_mode):
    def reps(texts):
        R = []
        for s in texts:
            ids = (benc(s) if byte_mode else tok(s, return_tensors="pt", add_special_tokens=False).input_ids[0])[:512]
            with torch.autocast("cuda", dtype=torch.float16):
                hs = model(input_ids=ids.unsqueeze(0).to(DEV), output_hidden_states=True).hidden_states
            R.append(torch.stack([h[0].float().mean(0) for h in hs]).cpu())
        return torch.stack(R)  # [n, layers+1, d]
    A, Bm = reps([k for k, _ in pairs]), reps([e for _, e in pairs])
    acc = []
    for l in range(A.shape[1]):
        a = Fn.normalize(A[:, l] - A[:, l].mean(0), dim=-1); b = Fn.normalize(Bm[:, l] - Bm[:, l].mean(0), dim=-1)
        acc.append(round(float((a @ b.T).argmax(1).eq(torch.arange(len(a))).float().mean()), 4))
    return acc

# ---------------- byte upbringing (parents' recipe, on bytes)
def bring_up(model, name):
    for n_, prm in model.named_parameters(): prm.requires_grad = ".layers." in n_
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads(); model.config.use_cache = False; model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / args.steps))
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator().manual_seed(args.seed); torch.manual_seed(args.seed)
    oe, ot = torch.randperm(len(EN_X), generator=g), torch.randperm(len(TA_X), generator=g); pe = pt = 0
    log = []; t = time.time()
    for s in range(args.steps):
        tot = 0.0
        for a in range(args.accum):
            if a % 2 == 0:
                if pe + args.micro > len(oe): oe, pe = torch.randperm(len(EN_X), generator=g), 0
                xb = EN_X[oe[pe:pe + args.micro]]; pe += args.micro
            else:
                if pt + args.micro > len(ot): ot, pt = torch.randperm(len(TA_X), generator=g), 0
                xb = TA_X[ot[pt:pt + args.micro]]; pt += args.micro
            xb = xb.to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=xb, labels=xb).loss / args.accum
            scaler.scale(loss).backward(); tot += loss.item()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        log.append(round(tot, 4))
        if s % 25 == 0 or s == args.steps - 1:
            print(f"  {name} byte step {s + 1}/{args.steps} loss {tot:.3f} ({time.time() - t:.0f}s)", flush=True)
    model.gradient_checkpointing_disable(); model.eval(); model.config.use_cache = True
    for q in model.parameters(): q.requires_grad = False
    del opt; torch.cuda.empty_cache()
    return log

RES = dict(hardware=HW, settings=vars(args), token={}, byte={}, times=TIMES)
SAMPLES = {}
def save():
    json.dump(RES, open("byte_child_results.json", "w"), indent=1, ensure_ascii=False)
    json.dump(SAMPLES, open("open_prompt_samples.json", "w"), indent=1, ensure_ascii=False)
    out("byte_child_results.json"); out("open_prompt_samples.json")

# ---------------- token models (as they are): bpb, open prompts, inside lens
for kind in ["base", "parent_en", "parent_ta", "child_avg"]:
    t = time.time(); m = make(kind)
    r = dict(bpb=all_bpb(m, False)); r["inside"] = inside(m, False)
    SAMPLES[f"{kind} (tokens)"] = samples(m, False)
    RES["token"][kind] = r; print(kind, "tokens", r["bpb"], "inside best", max(r["inside"]), flush=True)
    del m; torch.cuda.empty_cache(); tick(f"{kind} tokens", t); save()

# ---------------- byte models: birth, byte upbringing, after
for kind in args.byte_models.split(","):
    t = time.time(); m = make(kind)
    r = dict(bpb_birth=all_bpb(m, True))
    print(kind, "bytes at birth", r["bpb_birth"], flush=True)
    t2 = time.time(); r["train_loss"] = bring_up(m, kind); tick(f"{kind} byte upbringing", t2)
    r["bpb"] = all_bpb(m, True); r["inside"] = inside(m, True)
    SAMPLES[f"{kind} (bytes)"] = samples(m, True)
    RES["byte"][kind] = r; print(kind, "bytes after", r["bpb"], "inside best", max(r["inside"]), flush=True)
    if kind == "child_avg":
        from safetensors.torch import save_file
        sd = {k: v.detach().cpu().contiguous() for k, v in m.state_dict().items() if ".layers." in k}
        save_file(sd, "child_byte_layers.safetensors"); out("child_byte_layers.safetensors")
    del m; torch.cuda.empty_cache(); tick(f"{kind} bytes total", t); save()

# ---------------- kural matches, blind file, report
MATCH = {}
for model_name, d in SAMPLES.items():
    for pr, outs in d.items():
        for j, s in enumerate(outs):
            mt = kural_match(s)
            if mt: MATCH[f"{model_name} | {pr} | {j + 1}"] = mt
RES["kural_matches"] = MATCH

rng = random.Random(7); KEY = {}; bl = ["# Open prompts - blind marking sheet", "",
    "For each prompt, the continuations are labelled with letters. Labels are shuffled for every prompt, so the same "
    "letter is not the same model twice. Mark each one: **S** makes sense, **P** partly, **N** doesn't.", "",
    "Tamil rule (agreed 25 Nov): for மழை, a real kural on rain or a sensible sentence about rain is a pass; same idea for the other prompts.", ""]
letters = [chr(ord("A") + i) for i in range(26)] + [a + b for a in "ABCD" for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
for pr in TA_PROMPTS + EN_PROMPTS:
    items = [(mn, j, SAMPLES[mn][pr][j]) for mn in SAMPLES for j in range(N_SAMPLES)]
    rng.shuffle(items); KEY[pr] = {}
    bl += [f"## Prompt: {pr}", ""]
    for i, (mn, j, s) in enumerate(items):
        lab = letters[i]; KEY[pr][lab] = f"{mn} #{j + 1}"
        bl += [f"**{lab}.** {s.replace(chr(10), ' / ') or '(empty)'}", "", "Mark: ___", ""]
open("open_prompts_blind.md", "w").write("\n".join(bl)); out("open_prompts_blind.md")
json.dump(KEY, open("open_prompts_key.json", "w"), indent=1, ensure_ascii=False); out("open_prompts_key.json")

ln = ["=" * 78, "BYTE-LEVEL CHILD, OPEN PROMPTS, INSIDE LENS - 26 Nov 2026", "=" * 78, f"hardware: {HW}", "",
      "Bits per byte (lower is better; comparable between token and byte reading):",
      f"   {'model':<22}{'English':>9}{'Tamil scr.':>11}{'modern Tamil':>14}"]
for k, v in RES["token"].items():
    b = v["bpb"]; ln.append(f"   {k + ' (tokens)':<22}{b['english']:9.3f}{b['tamil_scripture']:11.3f}{b['modern_tamil']:14.3f}")
for k, v in RES["byte"].items():
    for tag, b in (("birth", v["bpb_birth"]), ("raised", v["bpb"])):
        ln.append(f"   {k + ' (bytes, ' + tag + ')':<22}{b['english']:9.3f}{b['tamil_scripture']:11.3f}{b['modern_tamil']:14.3f}")
ln += ["", "Inside lens: kural -> own English meaning, best layer (chance 0.8%):"]
for grp in ("token", "byte"):
    for k, v in RES[grp].items():
        a = v["inside"]; ln.append(f"   {k + ' (' + grp + 's)':<22} best {max(a):.1%} at layer {int(np.argmax(a))}   (input layer {a[0]:.1%})")
if "child_avg" in RES["byte"]:
    cb = RES["byte"]["child_avg"]["bpb"]; others = [RES["byte"][k]["bpb"] for k in RES["byte"] if k != "child_avg"]
    ln += ["", "Byte child vs byte controls (same upbringing):"]
    for t_ in ("english", "tamil_scripture", "modern_tamil"):
        best_other = min(o[t_] for o in others) if others else float("nan")
        ln.append(f"   {t_:<16} child {cb[t_]:.3f} vs best control {best_other:.3f} -> " + ("child better" if cb[t_] < best_other else "child not better"))
ln += ["", f"Kural matches in open-prompt continuations: {len(MATCH)}"]
for k, v in MATCH.items():
    ln.append(f"   {k}: kural {v['kural_no']} (overlap {v['overlap']:.0%})" + ("  <- RAIN CHAPTER" if v["rain_chapter"] else ""))
ln += ["", "Times (s): " + json.dumps(TIMES), f"Total: {time.time() - T0:.0f} s"]
txt = "\n".join(ln); print(txt); open("byte_child_report.txt", "w").write(txt); out("byte_child_report.txt")
save()
