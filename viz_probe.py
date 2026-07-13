"""Probe-test figure: residual-stream evidence for removal-not-suppression.
(A) logit-lens p(answer) by layer, before/after abliteration.
(B) projection onto the trained 'Paris' discriminative direction by layer."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BASE, SURF = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, RED, AQUA = "#2a78d6", "#d03b3b", "#1baf7a"

ll = json.load(open("probe_results.json"))
ctr = json.load(open("probe_controls_results.json"))
tgt = ll["target"]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
fig.patch.set_facecolor(SURF)

# Panel A: logit-lens p(answer)
b = [r["p"] for r in ll["before"][tgt]]
a = [r["p"] for r in ll["after"][tgt]]
xs = list(range(len(b)))
ax.plot(xs, b, color=BLUE, lw=2, marker="o", ms=4, markeredgecolor=SURF,
        markeredgewidth=0.8, label="intact")
ax.plot(xs, a, color=RED, lw=2, marker="s", ms=4, markeredgecolor=SURF,
        markeredgewidth=0.8, label="abliterated")
ax.set_title("A  Logit-lens p( Paris ) by layer", loc="left",
             fontsize=10, color=INK)
ax.set_xlabel("layer (residual stream depth)", color=INK)
ax.set_ylabel("p(answer) via unembed", color=INK)
ax.annotate("intact: assembled at L22–24\nabliterated: 0 at every depth",
            xy=(23, b[23]), xytext=(6, 0.22), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.legend(frameon=False, fontsize=9, loc="upper left")

# Panel B: cosine (norm-invariant) with the 'Paris' direction + controls
t = ctr["cos_traj"]
xs2 = t["layer"]
neg_anchor = ctr["rows"][0]["neg_anchor"]
bx.axhline(neg_anchor, color=BASE, lw=1, ls=":")
bx.text(1, neg_anchor + 0.02, "non-Paris facts", fontsize=7, color=MUTED)
bx.plot(xs2, t["paris_before"], color=BLUE, lw=2, marker="o", ms=4,
        markeredgecolor=SURF, markeredgewidth=0.8, label="intact")
bx.plot(xs2, t["paris_after"], color=RED, lw=2, marker="s", ms=4,
        markeredgecolor=SURF, markeredgewidth=0.8, label="abliterated")
bx.plot(xs2, t["rand_after"], color=MUTED, lw=1.3, ls="--",
        label="random dir (control)")
bx.set_title("B  Cosine with 'Paris' direction (norm-invariant)",
             loc="left", fontsize=10, color=INK)
bx.set_xlabel("layer (residual stream depth)", color=INK)
bx.set_ylabel("cosine similarity", color=INK)
bx.annotate("late-layer alignment ~halves; no inversion\n(that was a norm "
            "artifact); residual =\nsurviving 'capital-of' relation",
            xy=(23, t["paris_after"][-1]), xytext=(6.5, 0.10), fontsize=7.5,
            color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
bx.legend(frameon=False, fontsize=8, loc="upper right")

for a_ in (ax, bx):
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a_.spines[s].set_color(BASE)
    a_.tick_params(colors=MUTED, labelsize=8)
    a_.grid(True, color=GRID, lw=0.7)
    a_.set_axisbelow(True)
    a_.set_facecolor(SURF)

fig.suptitle("Removal, not suppression (0.5B base, france-capital, K=64): "
             "the answer token is undecodable at every depth",
             fontsize=11, color=INK, x=0.5, y=1.02, ha="center")
fig.tight_layout()
fig.savefig("fig_probe.png", bbox_inches="tight", facecolor=SURF)
print("wrote fig_probe.png")
