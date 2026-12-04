"""
shakespeare_report.py - verdict for the Shakespeare test (rules fixed on 29 Nov 2026, before any run).

Reads the results of shakespeare_child.py for: family A (Shakespeare parent seed 1234 + Tamil parent seed 1234),
family B (both parents seed 4321) and the control (the Wikipedia child, the 22 Nov family).
Writes shakespeare_report.txt, shakespeare_blind_sheet.md (for Mukund, no labels) and shakespeare_blind_key.json.

PASS RULES (fixed before the runs)
 P1 Inheritance: at birth the child is better than the base on held-out Shakespeare AND on held-out Tamil scripture
    (lower perplexity on both), i.e. it carries something from each parent.
 P2 Voice: after upbringing, of the 120 held-out kurals, more of the Shakespeare child's English meanings carry a
    Shakespearean word (list below) than the Wikipedia child's, paired sign test p < 0.05 (repeat 1 vs control).
 P3 Meaning: the Shakespeare child's bridge (pick the right English meaning of 5) rises with upbringing, paired
    sign test p < 0.05 over both repeats, and after upbringing is no more than 5 points below the Wikipedia child's.
 Verdict: "shown" for a family when P1, P2 and P3 all pass; "replicated" when both families pass.
 P4 (Mukund, blind): in the sheet, picks the Shakespearean one of each pair, and marks whether it keeps the meaning.
 Reported, not a rule: content-word overlap with the true meaning, and the Shakespearean-word rate in the
 upbringing meanings themselves (the lessons may already contain some old English).
"""
import json, re, random, sys, os
from math import comb

FILES = dict(A="shk_A_results.json", B="shk_B_results.json", W="shk_W_results.json")
MARK = set("""thee thou thy thine thyself ye hath doth dost hast hadst shalt shouldst wilt wouldst canst couldst mayst
mightst art'st 'tis 'twas 'twere ere nay aye wherefore whence hither thither whither oft alas prithee forsooth methinks
anon verily o'er e'er ne'er betwixt mayhap perchance hence""".split())
STOP = set("""the a an of to and in is be it that for on as with by his he him her she they them their this which who
whom one ones not no or but are was were has have had will shall do does so if from at all any his its than then
there these those what when where how may can must would should could such also only into out up""".split())


def words(t): return re.findall(r"[a-z']+", t.lower())


def marked(t):
    w = words(t)
    return any(x in MARK for x in w) or any(len(x) > 4 and x.endswith("eth") and not x.endswith(("eeth", "ieth")) for x in w)


def overlap(gen, ref):
    g = {x for x in words(gen) if x not in STOP and len(x) > 2}; r = {x for x in words(ref) if x not in STOP and len(x) > 2}
    if not g or not r: return 0.0
    i = len(g & r); return 0.0 if i == 0 else 2 * i / (len(g) + len(r))


def sign_test(a, b):
    n = a + b
    if n == 0: return 1.0
    k = min(a, b); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


L = {}
for fam, f in FILES.items():
    if os.path.exists(f): L[fam] = json.load(open(f, encoding="utf-8"))
if "W" not in L or not any(k in L for k in "AB"):
    sys.exit("need shk_W_results.json and at least one of shk_A / shk_B")
pairs = L["W"]["test_pairs"]; N = len(pairs)


def runs(fam): return [r for r in L[fam]["results"].values()] if fam in L else []


def r1(fam): return next((r for r in runs(fam) if r["repeat"] == 1), None)


ln = ["=" * 96, "SHAKESPEARE TEST - Shakespeare parent + Thirukkural parent -> child reads out kural meanings (29 Nov 2026)", "=" * 96,
      "Setup unchanged: Qwen2.5-0.5B, parents built by the same recipe, 50/50 merge, upbringing on kural->English pairs,",
      "10% band gate on both inherited skills, fresh noise in every run. Family A: seed 1234; family B: seed 4321.",
      "Control W: the Wikipedia child (22 Nov family) with the same upbringing.", ""]
lesson_rate = sum(marked(e) for e in L["W"]["pool_meanings"]) / len(L["W"]["pool_meanings"])
truth_rate = sum(marked(e) for _, e in pairs) / N
ln += [f"Shakespearean words in the upbringing meanings themselves: {lesson_rate:.0%} of lessons; in the 120 true meanings: {truth_rate:.0%}", ""]

w = r1("W")
verdict = {}
for fam in ("A", "B"):
    if fam not in L: continue
    ref = L[fam]["reference"]; rs = runs(fam); c = r1(fam)
    b = c["before"]
    p1 = b["ppl_en"] < ref["base"]["ppl_en"] and b["ppl_ta"] < ref["base"]["ppl_ta"]
    ln += [f"--- FAMILY {fam} ({L[fam]['args']['en_name']} + {L[fam]['args']['ta_name']})",
           f"P1 inheritance at birth (perplexity, lower = better):",
           f"     held-out Shakespeare : base {ref['base']['ppl_en']:.2f} | Shakespeare parent {ref['parent_en']['ppl_en']:.2f} | Tamil parent {ref['parent_ta']['ppl_en']:.2f} | child {b['ppl_en']:.2f}",
           f"     held-out Tamil script: base {ref['base']['ppl_ta']:.3f} | Shakespeare parent {ref['parent_en']['ppl_ta']:.3f} | Tamil parent {ref['parent_ta']['ppl_ta']:.3f} | child {b['ppl_ta']:.3f}",
           f"     -> {'PASS' if p1 else 'FAIL'}"]
    sm = [marked(t) for t in c["after"]["explain_all"]]; wm = [marked(t) for t in w["after"]["explain_all"]]
    g = sum(1 for x, y in zip(sm, wm) if x and not y); l_ = sum(1 for x, y in zip(sm, wm) if y and not x)
    p2 = sum(sm) > sum(wm) and sign_test(g, l_) < 0.05
    sb = sum(marked(t) for t in b["explain_all"])
    ln += [f"P2 voice: meanings with a Shakespearean word - child at birth {sb}/{N}, after upbringing {sum(sm)}/{N}; "
           f"Wikipedia child after {sum(wm)}/{N}",
           f"     paired: only Shakespeare child {g}, only Wikipedia child {l_}, p = {sign_test(g, l_):.4f} -> {'PASS' if p2 else 'FAIL'}"]
    gg = sum(sum(1 for x, y in zip(r["before"]["bridge_items"], r["after"]["bridge_items"]) if x == 0 and y == 1) for r in rs)
    ll = sum(sum(1 for x, y in zip(r["before"]["bridge_items"], r["after"]["bridge_items"]) if x == 1 and y == 0) for r in rs)
    mean_after = sum(r["after"]["bridge_gen"] for r in rs) / len(rs)
    p3 = sign_test(gg, ll) < 0.05 and gg > ll and mean_after >= w["after"]["bridge_gen"] - 0.05
    br = ", ".join("{:.1%}->{:.1%}".format(r["before"]["bridge_gen"], r["after"]["bridge_gen"]) for r in rs)
    ln += [f"P3 meaning: bridge {br} "
           f"({len(rs)} repeat(s)); gained {gg}, lost {ll}, p = {sign_test(gg, ll):.4f}; Wikipedia child after {w['after']['bridge_gen']:.1%} -> {'PASS' if p3 else 'FAIL'}"]
    ov_s = sum(overlap(t, e) for t, (_, e) in zip(c["after"]["explain_all"], pairs)) / N
    ov_w = sum(overlap(t, e) for t, (_, e) in zip(w["after"]["explain_all"], pairs)) / N
    ln += [f"     (reported) content-word overlap with the true meaning: Shakespeare child {ov_s:.3f}, Wikipedia child {ov_w:.3f}",
           f"     kept step {', '.join(str(r['kept_step']) for r in rs)}; noise seeds {', '.join(str(r['noise_seed']) for r in rs)}"]
    verdict[fam] = p1 and p2 and p3
    ln += [f"FAMILY {fam}: {'SHOWN' if verdict[fam] else 'NOT SHOWN'} (P1 {'pass' if p1 else 'fail'}, P2 {'pass' if p2 else 'fail'}, P3 {'pass' if p3 else 'fail'})", ""]

ln += ["OVERALL: " + ("REPLICATED in both families" if len(verdict) == 2 and all(verdict.values())
                       else "shown in " + ", ".join(k for k, v in verdict.items() if v) if any(verdict.values()) else "NOT SHOWN"), ""]
fam0 = "A" if "A" in L else "B"; c = r1(fam0)
ln += [f"First 12 held-out kurals - true meaning / Shakespeare child ({fam0}) / Wikipedia child, after upbringing:"]
for i in range(12):
    k, e = pairs[i]
    ln += [f" [{i + 1}] {k.replace(chr(10), ' / ')}", f"     true : {e}", f"     shk  : {c['after']['explain_all'][i]}",
           f"     wiki : {w['after']['explain_all'][i]}"]
txt = "\n".join(ln); print(txt); open("shakespeare_report.txt", "w", encoding="utf-8").write(txt)

# blind sheet: 20 kurals, two readings each in random order, no labels
rnd = random.Random(2911); key = []; md = ["# Blind sheet - which reading sounds like Shakespeare, and does it keep the kural's meaning?", "",
                                          "For each kural: mark the Shakespearean one (A or B), and for each reading: meaning kept? (yes / partly / no).", ""]
for i in range(20, 40):
    k, e = pairs[i]; opts = [("shakespeare_child", c["after"]["explain_all"][i]), ("wikipedia_child", w["after"]["explain_all"][i])]
    rnd.shuffle(opts); key.append(dict(item=i + 1, A=opts[0][0], B=opts[1][0]))
    md += [f"## {i - 19}. {k}", "", f"True meaning: {e}", "", f"**A:** {opts[0][1]}", "", f"**B:** {opts[1][1]}", "",
           "Shakespearean: A / B    Meaning kept - A: yes/partly/no   B: yes/partly/no", ""]
open("shakespeare_blind_sheet.md", "w", encoding="utf-8").write("\n".join(md))
json.dump(key, open("shakespeare_blind_key.json", "w"), indent=1)
print("\nWrote shakespeare_report.txt, shakespeare_blind_sheet.md, shakespeare_blind_key.json")
