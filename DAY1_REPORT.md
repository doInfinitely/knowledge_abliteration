# Knowledge Abliteration Day 1: Cutting Facts Out of a Transplanted Qwen

*Remy & Claude — 2026-07-13, `~/Code/knowledge_abliteration/`*

First day of the abliteration project (lineage: unit-net Days 1–3,
j-carve). Goal: after folded weight-transplant of Qwen2.5-0.5B into the
unit-net geometry, remove specific facts and/or all facts while the
workspace — syntax, probe-task competence, general fluency — survives.
j-carve run in reverse: cut the fact's subgraph, keep the rest.

## 1. Setup

- **Base**: `transplant_folded` Qwen2.5-0.5B (v/up rows unit-net-legal);
  agreement with the original 0.988 on this eval draw, zero clipped
  negatives — Day 3's result reproduces.
- **Fact battery** (`facts.py`): 24 facts × 3 paraphrases; the
  transplanted model knows 13/24 at top-1 on every paraphrase
  (capitals, landmarks, simple science, authorship). Attribution only
  ever sees paraphrases 1–2; paraphrase 3 is held out.
- **Relevance**: grad×activation per MLP neuron (24 layers × 4864 =
  116,736 neurons) toward the fact's answer logit, minus λ× the same
  mass on a TinyStories retain corpus. Linearized path mass — the exact
  bounded product waits on full legality (q/k/gate/o/down debt).
- **Cut**: zero the neuron's `down_proj` column (exact removal of its
  residual-stream write). K-sweeps; restore between conditions.
- **Workspace panel**: TinyStories agreement vs the transplanted base +
  the four j-carve probe tasks, which the transplanted Qwen passes at
  sentiment 0.92 / topic 1.00 / pos-slot 1.00 / pronoun 1.00.

## 2. Targeted abliteration works, and generalizes past the prompt

Cutting **16 of 116,736 neurons** (λ=1) drives p(" Paris" | "The capital
of France is") from 0.30 to 0.003 — and p on the *held-out paraphrase*
from 0.85 to 0.001. The cut removes the fact, not the prompt. Syntax
never moves (pos-slot 1.00 at every K tested).

Retain-λ trades cleanliness for cut depth: at λ=16, k=16 the target is
still dead (p 0.011) while **general agreement returns to 0.988 —
baseline** — and unrelated facts hold at 0.96.

Fact strength sets the required K: shakespeare-romeo (baseline p≈0.997,
the battery's strongest memory) shrugs off k=16 (p 0.82) and needs k=64
(p 0.014→0.03), at which point unrelated controls still hold 0.94–1.00
(1.00 with the protected retain set). K is a per-fact dial, tunable
against the target's residual p.

## 3. The collateral anatomy: relations die together

The pilot's headline caveat — control facts dropped to ~0.6 at k=16 —
resolved into structure when controls were split by kinship to the
target (`collateral.py`, france-capital → " Paris"):

| condition (k=16) | target p | same-answer (eiffel→Paris) | related (other capitals) | unrelated | agree |
|---|---|---|---|---|---|
| λ=1 | 0.002 | **0.00** | **0.00** | 0.92 | 0.883 |
| λ=16 | 0.011 | **0.00** | **0.00** | 0.96 | 0.988 |
| λ=1 + protected retain | 0.003 | **0.00** | **0.00** | 0.96 | 0.898 |

Unrelated facts survive every condition; **same-answer and same-relation
facts die in every condition — even when they are explicitly in the
retain set.** Protection cannot save them because there is nothing to
protect: at MLP-neuron granularity France→Paris and Germany→Berlin ride
the same "capital-of" units (the ROME shared-relation-subspace finding,
reproduced here by a 16-neuron ablation). Layer bands agree: the k=16
cut is 12/16 in layers 16–23 — answer-writing machinery, above the
subject-specific circuitry. **The natural unit of abliteration at this
granularity is the relation family, not the individual fact.** For the
downstream application ("remove post-1687 physics") that granularity is
arguably the one we want; for single-fact surgery, finer handles are
needed (edge-level cuts inside the legal v/up rows, or subject-gated
scoring — subject-token attribution instead of answer-token).

## 4. Wholesale abliteration: the highways hold

Aggregating fact mass over the whole known battery and cutting large K:

| K cut | fact recall | holdout | agree | sentiment | topic | pos-slot | pronoun |
|---|---|---|---|---|---|---|---|
| 1,024 (0.9%) | **0.00** | 0.08 | 0.844 | 0.92 | 1.00 | 1.00 | 1.00 |
| 4,096 (3.5%) | 0.00 | 0.08 | 0.773 | 0.92 | 1.00 | 1.00 | 0.96 |
| 16,384 (14%) | 0.00 | 0.00 | 0.578 | 0.75 | 0.75 | 1.00 | 1.00 |
| 49,152 (42%) | 0.00 | 0.00 | 0.066 | 0.58 | 0.50 | 0.92 | 0.58 |

At K=1,024 (<1% of neurons) the entire battery is unrecallable —
held-out paraphrases at 0.08 — while every probe task is intact and
agreement holds 0.844. And the Day 3 stratification survives its
harshest test yet: at K=49,152 the model is *destroyed* by any general
measure (agreement 0.066, sentiment/topic/pronoun near chance), yet
**pos-slot syntax still scores 0.92**. Syntax rides the highways;
targeted destruction of 42% of the MLP neurons by fact-mass barely
touches the trunk roads.

## 5. Standing conclusions

1. **Fact-targeted abliteration in the transplanted geometry is cheap
   and generalizes**: 16–64 neurons per fact, held-out paraphrases die
   with the fact, λ tunes collateral down to zero on unrelated behavior.
2. **The collateral floor is the relation family** — same-answer and
   same-relation facts cannot be retained at MLP-neuron granularity,
   even with explicit protection. This is a measurement of shared
   circuitry, and it sets the roadmap: edge-level (within-row) cuts in
   the legal geometry for finer granularity.
3. **Whole-battery abliteration at <1% of neurons leaves the workspace
   panel intact** — the "language faculty without an encyclopedia"
   configuration exists and is reachable with the crudest possible
   scoring (one grad×act pass per fact).
4. The λ=16 + protected-retain recipe is the current best operating
   point; retain sets are the control surface the Principia run will
   use (instruct/tool-call transcripts as protected behavior).

## 6. Next

- **λ16+protected combined, adaptive K** (cut until residual p <
  threshold) — the per-fact dial made automatic.
- **Edge-level abliteration**: cut inside legal up-rows (renormalize —
  stays a legal unit-net) instead of whole down-columns; test whether
  France→Paris separates from Germany→Berlin below neuron granularity.
- **Fact-mass vs flow-mass**: is fact circuitry simply low-flow (Day 3
  capillaries), or a distinct direction? Cross the two scores.
- **Scale to an instruct model** (Qwen2.5-1.5B/7B-Instruct): retain =
  chat + tool-call transcripts; abliterate a dated knowledge slice; then
  the Principia protocol (abliterate → pre-1687 fine-tune → prime →
  measure rederivation).
- Broader eval than agreement: perplexity on held-out text, generation
  samples (does wholesale abliteration produce fluent amnesia or subtle
  babble?).

## Code map

`facts.py` (battery, held-out paraphrase convention) · `abliterate.py`
(pilot: target + all modes, K-sweeps, probe panel) · `collateral.py`
(kinship-split controls, layer bands, retain-set conditions) · results
JSONs · logs.
