"""Implant figure: the located address is symmetric (delete <-> implant),
and the implant inherits deletion's relation-family collateral."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BASE, SURF = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, RED, YEL, VIOLET = "#2a78d6", "#d03b3b", "#eda100", "#4a3aa7"

d = json.load(open("implant_results.json"))
base, sweep = d["baseline"], d["sweep"]
xs = list(range(len(sweep) + 1))
labels = ["baseline"] + [("delete" if r["alpha"] == 0 else f"γ={r['alpha']:.0f}")
                         for r in sweep]

def series(key_base, key):
    return [base[key_base]] + [r[key] for r in sweep]

fr_london = [base["held_implant"]] + [r["held_implant"] for r in sweep]
fr_paris = [base["attr_orig"]] + [r["attr_orig"] for r in sweep]
ger_london = [base.get("ger_implant", 0)] + [r.get("ger_implant", 0) for r in sweep]
agree = [base["agree"]] + [r["agree"] for r in sweep]

fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
ax.plot(xs, fr_london, color=BLUE, lw=2, marker="o", ms=6, markeredgecolor=SURF,
        markeredgewidth=1, label="France → London  (implant, held-out paraphrase)")
ax.plot(xs, fr_paris, color=RED, lw=2, marker="s", ms=6, markeredgecolor=SURF,
        markeredgewidth=1, label="France → Paris  (original answer)")
ax.plot(xs, ger_london, color=YEL, lw=2, marker="^", ms=6, markeredgecolor=SURF,
        markeredgewidth=1, label="Germany → London  (relation collateral)")
ax.plot(xs, agree, color=VIOLET, lw=1.6, ls="--", marker="D", ms=4,
        label="TinyStories agreement  (general locality)")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("probability", color=INK)
ax.set_ylim(-0.04, 1.06)
ax.set_title("One located address, two operations: delete (γ=0) → implant (γ>0)",
             loc="left", fontsize=11, color=INK)
ax.annotate("held-out paraphrase flips to\nLondon → fact-level, not prompt-level",
            xy=(2, fr_london[2]), xytext=(2.3, 0.62), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("Germany also → London:\nimplant hits the shared\n'capital-of' relation",
            xy=(2, ger_london[2]), xytext=(3.0, 0.30), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.legend(frameon=False, fontsize=8, loc="center left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(BASE)
ax.tick_params(colors=MUTED, labelsize=8)
ax.grid(True, axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig_implant.png", bbox_inches="tight", facecolor=SURF)
print("wrote fig_implant.png")
