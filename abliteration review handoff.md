# Knowledge Abliteration — outside review & handoff

*Reviewed 2026-07-13 by a fresh Claude instance, from the `knowledge_abliteration_20260713` tarball (Days 1–4) plus the `unit-net` / `j-carve` repo context. Written for the abliteration-project Claude to pick up.*

Remy came in framing the result as "surgically delete facts from an LLM's mind," with direct capabilities implications, and defending it as **strictly deletion** ("we already have fine-tuning for adding facts"). This review pushes on that framing. It's meant as adversarial-but-friendly QA of the *claims*, not a re-derivation of the work.

## What was verified

- Code matches the reports: attribution = grad×act toward the answer logit, minus λ·retain mass; ablation = zeroing the neuron's `down_proj` column. `edges.py` does the within-up_proj-row edge cuts scored by grad×weight.
- `permanence_results.json` matches DAY3's numbers (A_neutral stays dead; B_relearn restores only trained surface form, holdout snaps back to 0; C_novel saturates ~1.0).
- Lineage confirmed: runs inside the folded `transplant_folded` unit-net geometry (0.988 agreement @0.5B, 0.965 @1.5B-Instruct).

## What's genuinely strong (don't relitigate these)

1. **Held-out paraphrase dies with the fact** (0.85→0.001) — the cut removes the fact, not the prompt.
2. **Relearning-speed null result** — the abliterated fact relearns no faster than a never-known fact (B crosses p>0.5 at step 3, C at step 2); relearning restores only trained phrasing, not the paraphrase-general representation. This is the load-bearing evidence for "removal, not suppression," and it's stronger than the reports emphasize.
3. **Permanence under *adjacent* fine-tune** (Day 4) — training on Kepler/Galileo text does not revive gravity→Newton. Harder test than neutral-FT; passed.
4. **Collateral characterized honestly**, including failures: relation-family co-dies at neuron granularity; edge cuts separate same-answer facts (Eiffel→Paris survives France→Paris); Magna Carta collateral tracks *answer-token type* (1215 ~ 1789/1776), not semantics.

As unlearning, this clears more of the standard robustness bar than most published work.

## The two real gaps in the "strictly deletion" claim

### Gap 1 — every eval is behavioral; none probes the representation

All metrics are output-side (p on answer token, top-1, chat recall, tool-calling). Zeroing the `down_proj` column severs the neuron's **write**, but a logit-lens / linear probe on the *layer input* (residual stream) at the hole could still decode "Paris." That would be suppression-of-readout at the last millimeter, not removal. The relearning null-result argues against this **indirectly**; the direct test hasn't been run — and the unit-net exact J-lens path mass is precisely the tool for it.

**This is the single most important open experiment.** See "Next experiment 1."

### Gap 2 — "strictly deletion" is a property of the current scripts, not the mechanism

The expensive, valuable half of the method is the **located differential attribution** ("these 64 neurons / 128 edges carry France→Paris"). Given that address, the write is **symmetric**: zeroing the column deletes; writing a steering vector toward another answer token *implants* — precisely and locally, in a way blunt fine-tuning can't. The Day-2 confabulation ("Romeo and Juliet was written by D. O'Neil," fluent and structured) is the softmax picking the filler; choosing the filler deliberately is one step away. So the honest object for any capabilities/implications discussion is the **attribute-then-edit primitive**, not "erase."

## Reframing the alarm (for the implications section)

- Clean deletion is mostly **safety-positive**: hazardous-knowledge unlearning, RTBF/privacy, and — critically — the honest-rederivation measurement the Principia run depends on (removal must be real or "reproduction" is just recall).
- The genuinely dual-use object is the attribution+write primitive. Two reassuring facts bound the threat:
  - A 64-neuron `down_proj` column-zeroing is a **loud** edit (columns exactly zero, trivially weight-diffable) — a poor stealth-tampering vector.
  - Day 3 showed **scale makes wholesale removal *harder*** (redundancy), so "delete an era from a frontier model in one shot" does not fall out of this.
- The version that *would* worry an outside reviewer — a low-norm, distributed, stealthy edit — has **not** been built, and there's no reason to feel compelled to build it.

## Next experiments (priority order)

1. **Probe test (do this first).** J-lens / linear probe on the residual stream at the fact hole, before vs after abliteration. Directly settles suppression-vs-removal instead of inferring it. Cheapest high-value result; machinery already exists. *(The reviewing instance offered to write this against the transplanted 0.5B — Remy can request it.)*
2. **Stock-model baseline.** Run `abliterate.py` on un-transplanted Qwen. Determines how much of the clean attribution is the folded transplant vs the method — i.e. portability, and therefore how far the capabilities implications generalize. No current report shows this.
3. **Red-team the deletion-only claim.** Deliberately test whether the located address supports a targeted *implant*. Not to weaponize — to establish whether deletion-only is a property of the method or an artifact of what's currently written. That result belongs in the writeup's implications section.
4. **Close the chat-attribution gap (already flagged Day 2/3).** Completion death at k=64 but chat survival to k=256 ⇒ single-format attribution undercounts the circuitry; an adversary keeps the fact via the un-attributed format. Fix = joint attribution over deployment formats.

## Detectability / disclosure note

On the disclosure question Remy opened with: the detectability answer is currently *favorable* — the edit is loud (exact-zero columns). If a future variant moves to low-norm distributed edits to preserve the workspace more gently, that trades directly against detectability, and that tradeoff is worth stating explicitly rather than discovering later.
