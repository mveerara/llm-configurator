"""
report.py - what the child can do, and is it alive? (English Wikipedia parent x Tamil scripture parent)

Reads breed_results.json and the Exp 1c-method probes of parents and children
(<tag>_sensitivity.csv, <tag>_anatomy.json for tags parent_en, parent_ta, child_avg, child_guided, child_random).
Viability (decided 20 Nov): child inside the parents' envelope, layer by layer, widened by the measured
run-to-run spread (5%), plus the output frame and frame dimensions.
"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TOL = 0.05; L = 24
B = json.load(open("breed_results.json", encoding="utf-8"))
R = B["results"]
S = {t: pd.read_csv(f"{t}_sensitivity.csv").S_core.values for t in
     ("parent_en", "parent_ta", "child_avg", "child_guided", "child_random")}
AN = {t: json.load(open(f"{t}_anatomy.json")) for t in S}
lo = np.minimum(S["parent_en"], S["parent_ta"]) * (1 - TOL)
hi = np.maximum(S["parent_en"], S["parent_ta"]) * (1 + TOL)
ofr = {t: S[t][-1] / S[t][: L - 1].mean() for t in S}
of_lo, of_hi = min(ofr["parent_en"], ofr["parent_ta"]) * (1 - TOL), max(ofr["parent_en"], ofr["parent_ta"]) * (1 + TOL)
pframe = sorted(set(AN["parent_en"]["frame_dims"]) | set(AN["parent_ta"]["frame_dims"]))

NAMES = dict(base="Base (Qwen2.5-0.5B, untouched)", parent_en="Parent EN (English Wikipedia)",
             parent_ta="Parent TA (Tamil scripture)", child_avg="Child: plain 50/50 average",
             child_guided="Child: band-gated walk", child_greedy="Child: every layer searched",
             child_random="Child: best random recipe")
ln = ["=" * 72, "SUMMARY - Parent EN (English Wikipedia) x Parent TA (Tamil scripture)", "=" * 72, ""]
ln.append(f"Intent alpha {B['alpha']} (both languages equal). Noise band in fitness units: {B['band']:.4f} "
          f"(perplexity rise at sigma 0.008: EN parent {list(B['band_parts']['en'].values())[-1]:.2%}, "
          f"TA parent {list(B['band_parts']['ta'].values())[-1]:.2%})")
ln.append("")
ln.append("1. CAPABILITY on held-out text never seen in training or search (perplexity: lower is better)")
ln.append(f"   {'model':<34}{'EN wiki':>9}{'TA scripture':>13}{'EN general':>11}{'kural 2nd half':>15}{'kural meaning':>14}{'F_test':>8}")
order = ["base", "parent_en", "parent_ta", "child_avg", "child_guided", "child_greedy", "child_random"]
for k in order:
    v = R[k]
    ln.append(f"   {NAMES[k]:<34}{v['ppl_en']:9.2f}{v['ppl_ta']:13.2f}{v['ppl_gen']:11.2f}"
              f"{v['kural_completion_ppl']:15.2f}{v['kural_meaning_ppl']:14.2f}{v['F_test']:8.3f}")
ln.append("   F_test = 0.5 x TA perplexity relative to parent TA + 0.5 x EN perplexity relative to parent EN; "
          "1.0 would match both specialists at once.")
ln.append("")
ln.append("2. VIABILITY (envelope of the two parents, +/-5% for run-to-run spread; output frame; frame dims)")
viable = {}
for t in ("child_avg", "child_guided", "child_random"):
    out = [k + 1 for k in range(L - 1) if not (lo[k] <= S[t][k] <= hi[k])]
    of_ok = of_lo <= ofr[t] <= of_hi
    fr_ok = sorted(AN[t]["frame_dims"]) == pframe
    viable[t] = not out and of_ok and fr_ok
    ln.append(f"   {NAMES[t]}: layers outside envelope {out if out else 'none'}; output frame {ofr[t]:.1f} "
              f"(parents {ofr['parent_en']:.1f}, {ofr['parent_ta']:.1f}); frame {AN[t]['frame_dims']}; "
              f"{'VIABLE' if viable[t] else 'STILLBORN'}")
ln.append("")
ln.append("3. METHOD CHECKS")
E = B["evals"]; SF = B["search_F"]
ln.append(f"   Search fitness: avg {SF['avg']:.3f}, guided {SF['guided']:.3f} ({E['guided']} evaluations), "
          f"greedy {SF['greedy']:.3f} ({E['greedy']}), best random {SF['random']:.3f} ({E['random']})")
ln.append(f"   H2, guided vs random at equal budget: guided better than {B['guided_beats_random_share']:.0%} of random "
          f"recipes on the search set; on held-out test F {R['child_guided']['F_test']:.3f} vs {R['child_random']['F_test']:.3f}")
ln.append(f"   Gate efficiency: guided reached {SF['guided']:.3f} with {E['guided']} evaluations; searching every layer "
          f"reached {SF['greedy']:.3f} with {E['greedy']}")
best_child = min(("child_avg", "child_guided", "child_greedy", "child_random"), key=lambda k: R[k]["F_test"])
c = R[best_child]
beats = [m for m, lab in (("ppl_en", "English Wikipedia"), ("ppl_ta", "Tamil scripture"), ("ppl_gen", "general English"),
                          ("kural_completion_ppl", "kural completion"), ("kural_meaning_ppl", "kural meaning"))
         if c[m] < min(R["parent_en"][m], R["parent_ta"][m])]
beats = [lab for m, lab in (("ppl_en", "English Wikipedia"), ("ppl_ta", "Tamil scripture"), ("ppl_gen", "general English"),
                            ("kural_completion_ppl", "kural completion"), ("kural_meaning_ppl", "kural meaning")) if m in beats]
ln.append(f"   H1 (child beats both parents somewhere): best child {NAMES[best_child]} beats both parents on: "
          f"{beats if beats else 'nothing'}")
ln.append(f"   Recipe (Tamil share per layer 1-24), guided: {B['recipes']['guided']}")
ln.append(f"   Walk: " + "; ".join(f"L{w['layer']} {w['action']} {w['w']}" for w in B["walk"]))
ln.append("")
ln.append("4. A NEW PATTERN? English-Tamil bridge on kurals the Tamil parent never saw")
bm = ["rep_top1_L12", "rep_top1_L18", "rep_top1_L24", "gen_match_acc"]
nb = R["base"]["bridge"].get("n", 0)
ln.append(f"   {nb} unseen kurals, each paired with its English meaning. rep = kural's internal representation closest to "
          f"its own meaning among {nb} (chance {1 / max(nb, 1):.0%}); gen = right meaning preferred over 4 wrong ones (chance 20%).")
ln.append(f"   {'model':<34}" + "".join(f"{m:>15}" for m in bm))
for k in order:
    b = R[k]["bridge"]
    ln.append(f"   {NAMES[k]:<34}" + "".join(f"{b.get(m, float('nan')):15.0%}" for m in bm))
new_pattern = {}
for t in ("child_avg", "child_guided", "child_greedy", "child_random"):
    found = []
    for m in bm:
        others = [R[q]["bridge"].get(m, 0) for q in ("base", "parent_en", "parent_ta")]
        best = max(others); se = np.sqrt(max(best * (1 - best), 1e-6) / max(nb, 1))
        if R[t]["bridge"].get(m, 0) > best + 2 * se: found.append(m)
    new_pattern[t] = found
    ln.append(f"   {NAMES[t]}: above both parents and the base by more than 2 standard errors on: {found if found else 'nothing'}")
ln.append("   A bridge counts as new only if the child shows it, neither parent nor the base does, and the random child does not match it.")
ln.append("")
ln.append("5. SCRIPT CHECK (share of Tamil letters in each output; broken = Tamil vowel signs with no consonant before them)")
pnames = list(R["base"]["samples"].keys())
ln.append(f"   {'model':<14}" + "".join(f"{p[:16]:>18}" for p in pnames) + f"{'10 kurals: Tamil':>18}{'broken signs':>14}")
for k in order:
    sc = R[k]["script"]; kc = sc["kural_continuations"]
    ln.append(f"   {k:<14}" + "".join(f"{sc['per_prompt'][p]['tamil_share']:18.0%}" for p in pnames)
              + f"{kc['tamil_share']:18.0%}{kc['broken_signs']:>7}/{kc['signs']:<6}")
ln.append("")
ln.append("6. WHAT EACH MODEL WRITES (greedy decoding, 60 tokens; ' / ' marks a line break)")
for name in R["base"]["samples"]:
    ln.append(f"   [{name}]")
    for k in ("base", "parent_en", "parent_ta", "child_avg", "child_guided"):
        ln.append(f"     {k:<13}: {R[k]['samples'][name][:300]}")
ln.append("")
ln.append("   Unseen-kural continuations (first 3 of 10):")
for k in ("parent_ta", "child_avg", "child_guided"):
    for i, t in enumerate(R[k]["kural_samples"][:3]):
        ln.append(f"     {k:<13} #{i + 1}: {t[:200]}")
ln.append("")
ln.append("Safety: both parents come from the base model, which has no safety tuning; these children are lab-only.")
txt = "\n".join(ln); print(txt)
open("child_report.txt", "w", encoding="utf-8").write(txt)

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.4, 1.6, 1.2]})
labels = ["EN wiki", "TA scripture", "EN general", "kural 2nd half", "kural meaning"]
keys = ["ppl_en", "ppl_ta", "ppl_gen", "kural_completion_ppl", "kural_meaning_ppl"]
show = ["base", "parent_en", "parent_ta", "child_avg", "child_guided", "child_random"]
cols = ["#999999", "#2a6fdb", "#d9822b", "#7d5ba6", "#2e9e5b", "#c0392b"]
x = np.arange(len(keys)); wdt = 0.13
for i, (k, cl) in enumerate(zip(show, cols)):
    rel = [R[k][m] / min(R[q][m] for q in show) for m in keys]
    ax[0].bar(x + (i - 2.5) * wdt, rel, wdt, color=cl, label=NAMES[k])
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8); ax[0].set_yscale("log")
ax[0].set_ylabel("perplexity / best model (1 = best)"); ax[0].set_title("Capability on held-out text"); ax[0].legend(fontsize=6)
xl = np.arange(1, L)
ax[1].fill_between(xl, lo[: L - 1] * 1e6, hi[: L - 1] * 1e6, color="gray", alpha=.2, label="parents' envelope +/-5%")
for t, cl in (("parent_en", "#2a6fdb"), ("parent_ta", "#d9822b"), ("child_avg", "#7d5ba6"),
              ("child_guided", "#2e9e5b"), ("child_random", "#c0392b")):
    ax[1].plot(xl, S[t][: L - 1] * 1e6, "o-" if t.startswith("parent") else "s--", ms=3, color=cl, label=NAMES[t])
ax[1].set_xlabel("layer"); ax[1].set_ylabel("core sensitivity S(k), x1e-6"); ax[1].set_title("Is the child inside the envelope?")
ax[1].legend(fontsize=6)
for k, cl in (("guided", "#2e9e5b"), ("greedy", "#555555"), ("random", "#c0392b")):
    ax[2].step(range(1, L + 1), B["recipes"][k], where="mid", color=cl, label=k)
ax[2].set_xlabel("layer"); ax[2].set_ylabel("Tamil share w"); ax[2].set_title("Recipes"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("child_report.png", dpi=140)
print("Saved child_report.txt, child_report.png")
