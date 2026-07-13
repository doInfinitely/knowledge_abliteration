"""Day 2 headline figure: (A) edge-level separation frontier for
france-capital — target survival vs kinship-group survival as the edge
budget grows; (B) surgical K* per fact (neuron-level, lam16+protected)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
SURF = "#fcfcfb"
S1, S2, S3, S4 = "#2a78d6", "#1baf7a", "#eda100", "#008300"

small = json.load(open("edges_smallk.json"))["france-capital"]
big = json.load(open("edges_results.json"))["france-capital"]
sweep = small + [r for r in big if r["k_edges"] == 256]
surg = json.load(open("surgical_results.json"))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
fig.patch.set_facecolor(SURF)

ks = [r["k_edges"] for r in sweep]
base_holdout = 0.845
series = [
    ("target (France→Paris)", S1,
     [r["p_holdout"] / base_holdout for r in sweep]),
    ("same answer (Eiffel→Paris)", S2, [r["ctl_same-answer"] for r in sweep]),
    ("related (other capitals)", S3, [r["ctl_related"] for r in sweep]),
    ("unrelated facts", S4, [r["ctl_unrelated"] for r in sweep]),
]
for label, c, ys in series:
    ax.plot(ks, ys, color=c, lw=2, marker="o", ms=5,
            markeredgecolor=SURF, markeredgewidth=1, label=label)
ax.annotate("k=64: target 96% suppressed,\nEiffel→Paris fully intact",
            xy=(64, 0.039), xytext=(90, 0.30), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_facecolor(SURF)
ax.set_xscale("log", base=2)
ax.set_xticks(ks)
ax.set_xticklabels(ks)
ax.set_xlabel("edges cut (up_proj entries, of 104.6M)", color=INK)
ax.set_ylabel("survival (fraction of baseline)", color=INK)
ax.set_title("A  Edge-level cuts separate facts that share an answer",
             loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_ylim(-0.04, 1.09)

names = [r["fact"] for r in surg][::-1]
kstars = [r["k_star"] for r in surg][::-1]
dead = [r["dead"] for r in surg][::-1]
cols = [S1 if d else "#d03b3b" for d in dead]
bars = bx.barh(names, kstars, color=cols, height=0.62)
for r, b in zip(surg[::-1], bars):
    txt = f"{r['k_star']}" + ("" if r["dead"] else " (not dead at cap)")
    bx.text(b.get_width() * 1.15, b.get_y() + b.get_height() / 2, txt,
            va="center", fontsize=7.5, color=INK)
bx.set_facecolor(SURF)
bx.set_xscale("log", base=2)
bx.set_xlim(8, 3e4)
bx.set_xlabel("K* — neurons cut until fact dead (holdout p < 0.01)",
              color=INK)
bx.set_title("B  Surgical budget per fact (λ16 + protected retain)",
              loc="left", fontsize=10, color=INK)

for a in (ax, bx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(BASE)
    a.tick_params(colors=MUTED, labelsize=8)
    a.grid(True, axis="y" if a is ax else "x", color=GRID, lw=0.7)
    a.set_axisbelow(True)

fig.tight_layout()
fig.savefig("fig_day2.png", bbox_inches="tight", facecolor=SURF)
print("wrote fig_day2.png")
