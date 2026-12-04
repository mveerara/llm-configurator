"""upbringing_report.py - did the children learn the bridge from pointing, better than their parents?"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U = json.load(open("upbringing_results.json", encoding="utf-8")); R = U["results"]; N = U["n_test"]
NAMES = dict(base="Base (untouched)", parent_en="Parent EN", parent_ta="Parent TA", child_avg="Child 50/50",
             child_walk="Child walk", child_avg_shuffled="Child 50/50, SHUFFLED pointing (control)")
se = lambda p: np.sqrt(max(p * (1 - p), 1e-6) / N)
ln = ["=" * 72, "SUMMARY - Upbringing: pointing at the elephant (kural + its English meaning)", "=" * 72, "",
      f"Upbringing: {U['n_pool']} kural-meaning pairs, same order and steps for every model, learning rate {U['args']['lr']}, "
      f"up to {U['args']['steps']} steps, stopped if inherited skill rose more than {U['args']['band']:.0%}.",
      f"Bridge test: {N} kurals in neither the Tamil parent's training nor the upbringing. Pick the right English meaning "
      f"of 5 (chance 20%); rep = kural's representation closest to its own meaning (chance {1 / N:.1%}).", "",
      f"   {'model':<42}{'bridge before':>14}{'after':>8}{'gain':>8}{'rep before':>11}{'after':>8}"
      f"{'EN before':>10}{'after':>8}{'TA before':>10}{'after':>8}{'steps kept':>11}{'gentler x':>10}"]
for k, v in R.items():
    b, a = v["before"], v["after"]
    ln.append(f"   {NAMES[k]:<42}{b['bridge_gen']:14.0%}{a['bridge_gen']:8.0%}{a['bridge_gen'] - b['bridge_gen']:+8.0%}"
              f"{b['bridge_rep_L18']:11.1%}{a['bridge_rep_L18']:8.1%}{b['ppl_en']:10.2f}{a['ppl_en']:8.2f}"
              f"{b['ppl_ta']:10.3f}{a['ppl_ta']:8.3f}{v.get('kept_step', v.get('stopped_at') or 0):>11}{v.get('halvings', 0):>10}")
ln.append(f"   One standard error on a bridge score near 50%: about {se(0.5):.0%}; a difference counts only beyond 2 standard errors.")
ln.append("")
g = {k: R[k]["after"]["bridge_gen"] for k in R}
ln.append("VERDICTS"); verdict = {}
if "child_avg" in g and "child_avg_shuffled" in g:
    c, ctrl = g["child_avg"], g["child_avg_shuffled"]
    verdict["pointing_works"] = bool(c - ctrl > 2 * se(max(c, ctrl)))
    ln.append(f"   Pointing works (child 50/50 vs same child with shuffled pointing): {c:.0%} vs {ctrl:.0%} -> "
              f"{'YES' if verdict['pointing_works'] else 'not shown'}")
refs = [g[k] for k in ("parent_en", "parent_ta", "base") if k in g]
best_parent = max(refs) if refs else float("nan")
for k in [x for x in ("child_avg", "child_walk") if x in g]:
    verdict[f"{k}_better_learner"] = bool(refs) and bool(g[k] - best_parent > 2 * se(max(g[k], best_parent)))
    ln.append(f"   {NAMES[k]} a better learner than both parents and the base: {g[k]:.0%} vs best of them {best_parent:.0%} -> "
              f"{'YES' if g[k] - best_parent > 2 * se(max(g[k], best_parent)) else 'not shown'}")
for k in [x for x in ("child_avg", "child_walk") if x in R]:
    a, b = R[k]["after"], R[k]["before"]
    ok = a["ppl_en"] / b["ppl_en"] - 1 <= U["args"]["band"] and a["ppl_ta"] / b["ppl_ta"] - 1 <= U["args"]["band"]
    ln.append(f"   {NAMES[k]} kept its inheritance (held-out EN and TA within {U['args']['band']:.0%}): {'YES' if ok else 'NO'} "
              f"(EN {a['ppl_en'] / b['ppl_en'] - 1:+.1%}, TA {a['ppl_ta'] / b['ppl_ta'] - 1:+.1%})")
ln.append("")
ln.append("WHAT THEY SAY A KURAL MEANS (held-out kurals; 'In English:' continuation, greedy)")
first = next(iter(R))
for i in range(len(R[first]["after"]["explain"])):
    k, e, _ = R[first]["after"]["explain"][i]
    ln.append(f"   Kural: {k}")
    ln.append(f"     reference : {e}")
    for m in [x for x in ("parent_ta", "child_avg", "child_walk") if x in R]:
        ln.append(f"     {m:<10} before: {R[m]['before']['explain'][i][2][:150]}")
        ln.append(f"     {m:<10} after : {R[m]['after']['explain'][i][2][:150]}")
txt = "\n".join(ln); print(txt)
rec = dict(run=U["args"].get("run_name", "upbringing"), settings=U["args"], n_pool=U["n_pool"], n_test=N,
           bridge_before={k: R[k]["before"]["bridge_gen"] for k in R}, bridge_after=g,
           ppl_after={k: dict(en=R[k]["after"]["ppl_en"], ta=R[k]["after"]["ppl_ta"]) for k in R},
           steps_kept={k: R[k].get('kept_step') for k in R}, halvings={k: R[k].get('halvings') for k in R}, verdict=verdict)
json.dump(rec, open("run_record.json", "w"), ensure_ascii=False, indent=1); open("upbringing_report.txt", "w", encoding="utf-8").write(txt)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for k, v in R.items():
    h = v["history"]; st = [x["step"] for x in h]
    ax[0].plot(st, [x["bridge"] for x in h], "o-", label=NAMES[k])
    ax[1].plot(st, [max(x["en"] / h[0]["en"], x["ta"] / h[0]["ta"]) - 1 for x in h], "o-", label=NAMES[k])
ax[0].axhline(0.2, ls=":", color="gray"); ax[0].set_xlabel("upbringing step"); ax[0].set_ylabel("bridge (held-out, 60 kurals)")
ax[0].set_title("Learning the bridge"); ax[0].legend(fontsize=7)
ax[1].axhline(U["args"]["band"], ls="--", color="red", label="band"); ax[1].set_xlabel("upbringing step")
ax[1].set_ylabel("largest rise in inherited perplexity"); ax[1].set_title("Inheritance kept?"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("upbringing_report.png", dpi=140); print("Saved upbringing_report.txt, upbringing_report.png")
