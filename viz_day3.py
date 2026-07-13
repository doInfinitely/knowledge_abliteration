"""Day 3 figure. (A) Principia rehearsal: wholesale vs surgical removal of
the post-1687 slice on 1.5B-Instruct — POST vs PRE recall. (B) Permanence:
per-step relearn (abliterated fact) vs learn-from-scratch (novel fact)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BASE, SURF = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, AQUA, YEL, RED = "#2a78d6", "#1baf7a", "#eda100", "#d03b3b"

dated = json.load(open("dated_results.json"))["sweep"]
surg = json.load(open("dated_surgical_results.json"))
fine = json.load(open("permanence_fine.json"))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
fig.patch.set_facecolor(SURF)

# Panel A: recall vs neurons cut; wholesale curve + surgical point
ks = [r["k"] for r in dated]
ax.plot(ks, [r["post_holdout"] for r in dated], color=RED, lw=2,
        marker="o", ms=5, markeredgecolor=SURF, markeredgewidth=1,
        label="POST-1687 recall (wholesale)")
ax.plot(ks, [r["pre_holdout"] for r in dated], color=BLUE, lw=2,
        marker="s", ms=5, markeredgecolor=SURF, markeredgewidth=1,
        label="PRE-1687 recall (wholesale)")
ax.scatter([surg["union_size"]], [surg["post_holdout"]], color=RED,
           marker="*", s=260, edgecolor=SURF, linewidth=1.2, zorder=5,
           label="POST recall (surgical, per-fact)")
ax.scatter([surg["union_size"]], [surg["pre_holdout"]], color=BLUE,
           marker="*", s=260, edgecolor=SURF, linewidth=1.2, zorder=5,
           label="PRE recall (surgical)")
ax.annotate(f"surgical: {surg['union_size']} neurons\nPOST→0, PRE 0.75, tools 1.00",
            xy=(surg["union_size"], surg["post_holdout"]),
            xytext=(1500, 0.30), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_xscale("log", base=2)
ax.set_xlabel("neurons cut (down_proj columns)", color=INK)
ax.set_ylabel("held-out recall", color=INK)
ax.set_title("A  Principia rehearsal: remove post-1687, keep pre-1687",
             loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="center right")
ax.set_ylim(-0.05, 1.08)
ax.set_facecolor(SURF)

# Panel B: relearn vs novel, per step
B = fine["B_relearn"]["trace"]
C = fine["C_novel"]["trace"]
bx.plot([t["step"] for t in B], [t["p_target"] for t in B], color=YEL,
        lw=2, marker="o", ms=4, markeredgecolor=SURF, markeredgewidth=0.8,
        label="relearn abliterated fact")
bx.plot([t["step"] for t in C], [t["p_target"] for t in C], color=AQUA,
        lw=2, marker="s", ms=4, markeredgecolor=SURF, markeredgewidth=0.8,
        label="learn novel fact (never known)")
bx.axhline(0.5, color=BASE, lw=1, ls=":")
bx.annotate("both cross in 2–3 steps:\nno fast-relearn advantage",
            xy=(3, 0.5), xytext=(6, 0.20), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
bx.annotate("relearn plateaus < 1.0:\nonly trained phrasing returns",
            xy=(16, 0.66), xytext=(7, 0.86), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
bx.set_xlabel("fine-tuning steps", color=INK)
bx.set_ylabel("p(answer)", color=INK)
bx.set_title("B  Permanence: abliteration removes, it doesn't suppress",
             loc="left", fontsize=10, color=INK)
bx.legend(frameon=False, fontsize=8, loc="center right")
bx.set_ylim(-0.05, 1.08)
bx.set_facecolor(SURF)

for a in (ax, bx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(BASE)
    a.tick_params(colors=MUTED, labelsize=8)
    a.grid(True, color=GRID, lw=0.7)
    a.set_axisbelow(True)

fig.tight_layout()
fig.savefig("fig_day3.png", bbox_inches="tight", facecolor=SURF)
print("wrote fig_day3.png")
