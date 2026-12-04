"""random_birth_report.py - who survived, and does selection rediscover a pattern nobody chose?"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = json.load(open("random_birth_results.json")); C = R["children"]; refs = R["refs"]; L = 24
alive = np.array([c["alive"] for c in C]); W = np.array([c["recipe"] for c in C])
ln = ["=" * 72, "SUMMARY - Random birth, then selection (no one chooses the recipe)", "=" * 72, ""]
ln.append(f"Children born: {len(C)}; survived: {alive.sum()} ({alive.mean():.0%}). Frame dims masked: {R['frame']}.")
ln.append(f"Measurement noise of the per-layer ratio (sd): {R['noise_sd']:.4f}; growth counts only above 1 + 2 sd.")
ln.append(f"Species layers (both parents let a disturbance grow; not held against a child): {R['species'] or 'none'}")
ln.append("")
ln.append("1. PARENTS RE-MEASURED (share of a disturbance passed on by each layer; >1 grows). Code sets A and B:")
ln.append("   layer " + " ".join(f"{l:>6}" for l in range(3, 25)))
for m in ("parent_en", "parent_ta", "child_avg_ref"):
    for s in ("ratio_A", "ratio_B"):
        ln.append(f"   {m[:13]:<13}{s[-1]} " + " ".join(f"{v:6.3f}" for v in refs[m][s][2:]))
t17 = [refs["parent_ta"][s][16] for s in ("ratio_A", "ratio_B")]; e17 = [refs["parent_en"][s][16] for s in ("ratio_A", "ratio_B")]
ln.append(f"   Tamil parent's layer 17 (22 Nov: 1.014): now {t17[0]:.3f} / {t17[1]:.3f}; English parent {e17[0]:.3f} / {e17[1]:.3f} "
          f"-> {'weak layer confirmed' if min(t17) > 1 + 2 * R['noise_sd'] else 'not confirmed as growth'}")
ln.append("")
why = {"envelope": sum(1 for c in C if c["outside_envelope"]), "unhappy": sum(1 for c in C if c["unhappy_layers"])}
ln.append(f"2. WHY CHILDREN FAILED: outside the envelope {why['envelope']}, growing layers {why['unhappy']} (a child can fail both)")
from collections import Counter
ul = Counter(l for c in C for l in c["unhappy_layers"]); oe = Counter(l for c in C for l in c["outside_envelope"])
ln.append(f"   growing layers, how often: {dict(sorted(ul.items())) or '-'}")
ln.append(f"   envelope breaches by layer: {dict(sorted(oe.items())) or '-'}")
ln.append("")
ln.append("3. DID SELECTION FIND A PATTERN? Mean Tamil share per layer, survivors vs the rest (permutation p, 5000 shuffles)")
pat = []
if 0 < alive.sum() < len(alive):
    rng = np.random.default_rng(0)
    for l in range(L):
        d = W[alive, l].mean() - W[~alive, l].mean(); null = []
        for _ in range(5000):
            a = rng.permutation(alive); null.append(W[a, l].mean() - W[~a, l].mean())
        pv = float(np.mean(np.abs(null) >= abs(d))); pat.append((l + 1, W[alive, l].mean(), W[~alive, l].mean(), d, pv))
    for l, a, b, d, pv in pat:
        flag = " <-" if pv < 0.05 else ""
        ln.append(f"   layer {l:>2}: survivors {a:.2f}  others {b:.2f}  diff {d:+.2f}  p {pv:.3f}{flag}")
    ln.append(f"   Layers below p 0.05 by chance alone: about {0.05 * L:.1f} of 24 expected; treat single hits with care.")
else:
    ln.append("   Not testable: all children survived or none did.")
ln.append("")
ln.append("4. WHAT THE SURVIVORS CAN DO (held-out perplexity, lower is better; not used for selection)")
ln.append(f"   {'model':<26}{'EN wiki':>9}{'TA scripture':>13}{'EN general':>11}")
for m in ("parent_en", "parent_ta", "child_avg_ref"):
    ln.append(f"   {m:<26}{refs[m]['ppl_en']:9.2f}{refs[m]['ppl_ta']:13.3f}{refs[m]['ppl_gen']:11.2f}")
for tag, mask in (("survivors (mean)", alive), ("non-survivors (mean)", ~alive)):
    if mask.sum():
        ln.append(f"   {tag:<26}{np.mean([C[i]['ppl_en'] for i in np.where(mask)[0]]):9.2f}"
                  f"{np.mean([C[i]['ppl_ta'] for i in np.where(mask)[0]]):13.3f}{np.mean([C[i]['ppl_gen'] for i in np.where(mask)[0]]):11.2f}")
best = sorted([c for c in C if c["alive"]], key=lambda c: c["ppl_en"] / refs["parent_en"]["ppl_en"] + c["ppl_ta"] / refs["parent_ta"]["ppl_ta"])[:3]
for c in best:
    ln.append(f"   survivor #{c['id']:<17}{c['ppl_en']:9.2f}{c['ppl_ta']:13.3f}{c['ppl_gen']:11.2f}  recipe {c['recipe']}")
if "goal" in R:
    G = R["goal"]["results"]; n = R["goal"]["n_pairs"]; se = lambda p: np.sqrt(max(p * (1 - p), 1e-6) / max(n, 1))
    ln.append("")
    ln.append("5. GOAL CHECK: understand both inherited languages, and interpret the unknown")
    ln.append(f"   Unknown 1, bridge: unseen kural -> right English meaning of 5 (chance 20%, n={n}, 1 s.e. ~{se(0.25):.0%}).")
    ln.append("   Unknown 2: modern Tamil (Tamil Wikipedia), a kind of Tamil neither parent was trained on (perplexity, lower is better).")
    ln.append(f"   {'model':<16}{'EN (inherited)':>15}{'TA (inherited)':>15}{'bridge':>8}{'modern Tamil':>14}")
    for k, v in G.items():
        src = refs.get(k) or next((c for c in C if "child_%d" % c["id"] == k), None)
        mt = f"{v['ppl_ta_wiki']:14.2f}" if v.get("ppl_ta_wiki") is not None else f"{'n/a':>14}"
        ln.append(f"   {k:<16}{src['ppl_en']:15.2f}{src['ppl_ta']:15.3f}{v['bridge']:8.0%}{mt}")
    best_par = max(G["parent_en"]["bridge"], G["parent_ta"]["bridge"])
    kids = {k: v for k, v in G.items() if k.startswith("child_") and k != "child_avg_ref"}
    if kids:
        kb, vb = max(kids.items(), key=lambda kv: kv[1]["bridge"])
        ln.append(f"   Best survivor on the bridge: {kb} {vb['bridge']:.0%} vs best parent {best_par:.0%} -> "
                  f"{'interprets the unknown better than its parents' if vb['bridge'] - best_par > 2 * se(max(vb['bridge'], best_par)) else 'no better than its parents'}")
        if G["parent_ta"].get("ppl_ta_wiki") is not None:
            mt = {k: v["ppl_ta_wiki"] for k, v in kids.items()}; kbm = min(mt, key=mt.get)
            bp = min(G["parent_en"]["ppl_ta_wiki"], G["parent_ta"]["ppl_ta_wiki"])
            ln.append(f"   Best survivor on modern Tamil: {kbm} {mt[kbm]:.2f} vs best parent {bp:.2f} -> "
                      f"{'better than both parents' if mt[kbm] < bp else 'not better than both parents'}")
txt = "\n".join(ln); print(txt); open("random_birth_report.txt", "w").write(txt)

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
x = np.arange(3, 25)
for m, c in (("parent_en", "#2a6fdb"), ("parent_ta", "#d9822b"), ("child_avg_ref", "#7d5ba6")):
    ax[0].plot(x, refs[m]["ratio"][2:], "o-", ms=3, color=c, label=m)
ax[0].axhline(1, ls=":", color="gray"); ax[0].axhline(1 + 2 * R["noise_sd"], ls="--", color="red", lw=.8, label="growth threshold")
ax[0].set_xlabel("layer"); ax[0].set_ylabel("share of disturbance passed on"); ax[0].set_title("Parents re-measured"); ax[0].legend(fontsize=7)
if pat:
    ax[1].bar([p[0] for p in pat], [p[3] for p in pat], color=["#c0392b" if p[4] < 0.05 else "#999999" for p in pat])
ax[1].axhline(0, color="gray", lw=.8); ax[1].set_xlabel("layer"); ax[1].set_ylabel("Tamil share: survivors minus others")
ax[1].set_title("What selection favoured (red: p < 0.05)")
ax[2].scatter([c["ppl_en"] for c in C if not c["alive"]], [c["ppl_ta"] for c in C if not c["alive"]], c="#999999", label="not viable")
ax[2].scatter([c["ppl_en"] for c in C if c["alive"]], [c["ppl_ta"] for c in C if c["alive"]], c="#2e9e5b", label="survivor")
for m, c in (("parent_en", "#2a6fdb"), ("parent_ta", "#d9822b"), ("child_avg_ref", "#7d5ba6")):
    ax[2].scatter(refs[m]["ppl_en"], refs[m]["ppl_ta"], marker="*", s=180, c=c, label=m)
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("English perplexity"); ax[2].set_ylabel("Tamil perplexity")
ax[2].set_title("What the children can do"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("random_birth_report.png", dpi=140); print("Saved random_birth_report.txt, random_birth_report.png")
