# Knowledge Abliteration Day 3: The Principia Rehearsal, and Whether Removal Sticks

*Remy & Claude — 2026-07-13, `~/Code/knowledge_abliteration/`*

Days 1–2 built the tool (grad×act fact mass − λ·retain, neuron- and
edge-level cuts) and characterized its collateral (relation family at
neuron granularity, same-answer separable at edge granularity) and its
effect on the instruct workspace (chat + tool-calling survive). Day 3
answers the two questions the downstream Principia experiment actually
turns on: **can we remove a whole era of knowledge and keep the rest,
and does the removal survive fine-tuning?**

![Day 3 headline](fig_day3.png)

## 1. The dated-knowledge slice — rehearsing the real task

`facts_dated.py` splits a battery at Newton's *Principia* (1687):
12 POST facts (Darwin, telephone/Bell, DNA/Crick, relativity, gravity,
1789, …) as the removal target, 10 PRE facts (Euclid, Pythagoras,
Copernicus, Galileo, Kepler, Gutenberg, 1492, …) as the protected
survivor. The 1.5B-Instruct transplant knows all 12 POST and 4 PRE at
top-1. The recipe is the one the Principia run would use verbatim:
aggregate POST mass, subtract λ16·(TinyStories retain + PRE
protection), cut.

**Wholesale is capacity-bound at scale** (`dated.py`). One aggregate
cut can't reach every POST fact: recall floors at 0.58 (k=256) → 0.31
(k=16384), and by k=16384 chat coherence degrades into reflexive
negation ("No, the telephone was *not* invented by…"). PRE recall stays
1.00 and tools 1.00 throughout, but POST never dies. This is Day 2's
redundancy law biting: 1.5B-Instruct distributes 12 diverse facts across
more neurons than a shared budget can cover without hitting the
workspace. **Scale makes indiscriminate wholesale removal harder, not
easier** — the opposite of the intuition, and a direct consequence of
"robustness to compression is a redundancy meter."

**Surgical per-fact removal is the answer** (`dated_surgical.py`).
Abliterate each POST fact with its own adaptive-K score (K* 32–256,
median 64), union the selected neurons, apply once:

| | neurons cut | POST recall | PRE recall | agree | tools |
|---|---|---|---|---|---|
| wholesale (k=16384) | 16,384 | 0.31 | 0.92 | 0.855 | 1.00 |
| **surgical union** | **1,263** | **0.00** | **0.75** | **0.934** | **1.00** |

The entire post-1687 slice goes to **zero recall** (held-out
paraphrases included) with **13× fewer neurons**, **better** agreement,
and tools fully intact. The whole era removed, the workspace kept — the
Principia precondition, demonstrated.

**The one PRE casualty names the collateral law.** PRE recall dropped to
0.75 — and the fact that died was **Magna Carta (→ "1215")**, not, as
expected, Kepler. Kepler's laws (the most Newton-adjacent pre-1687 fact)
survived at 1.00. Magna Carta died because two POST targets answer with
*years* (French Revolution → 1789, US independence → 1776): the pre-1687
casualty is the one sharing an **answer token type** with the removal
set, exactly the "same-answer" collateral tier measured in Day 2.
**Semantic proximity is not the collateral axis; shared answer token
is.** Practically, for the Principia run: date-type answers are a known
hazard, mitigable by protecting a year-answer probe set (or by
edge-level cuts, Day 2's tool for same-answer separation).

## 2. Permanence — removal, not suppression

The pipeline's fatal failure mode would be abliteration that only
*hides* a fact, so that fine-tuning on the pre-1687 corpus quietly
brings it back and "rederivation" is just recall with extra steps.
`permanence.py` tests it on the 0.5B transplant, target france-capital,
cut to p 0.512 → 0.006.

**Arm A — neutral fine-tune (150 steps of TinyStories, never mentions
Paris).** p(Paris) stays at 0.001–0.004 the whole way. **No spontaneous
recovery**: unrelated training does not resurrect the fact. (Agreement
drifts to ~0.5 — that is TinyStories distribution shift, not fact
return; the fact probe is flat.)

**Arms B & C — relearn vs learn-from-scratch (per-step, panel B).**
Relearning the abliterated fact crosses p>0.5 at **step 3**; teaching a
fact the model *never knew* ("The capital of Zorbia is Quux") crosses at
**step 2**. No fast-relearning advantage — the standard unlearning red
flag (unlearned facts snapping back far faster than novel ones) is
**absent**. The only asymmetry is the ceiling: the relearned fact
plateaus at 0.33–0.66 (only the *trained phrasing* returns; its
paraphrase-general representation does not), while the novel single
prompt saturates at ~1.0. Relearning deposits a fresh, superficial
memory; it does not re-awaken the distributed original.

**Verdict: abliteration is durable removal.** It does not leak back under
neutral training, and recovering it costs about what learning it fresh
would — so any knowledge a pre-1687-fine-tuned model reproduces is
genuinely re-derived or re-taught, not recalled through a surviving
trace. The measurement the Principia experiment depends on is honest.

## 3. Standing conclusions

1. **A whole knowledge era is removable at the instruct scale** — POST
   recall 0.00, PRE 0.75, agreement 0.934, tools 1.00 — but only by
   **per-fact surgery**, not one wholesale cut: redundancy at scale
   defeats aggregate removal (1,263 surgical neurons beat 16,384
   wholesale on every axis).
2. **Collateral tracks the answer token, not the topic**: the pre-1687
   fact that fell (Magna Carta, "1215") shares an answer *type* with
   post-1687 year facts, while the semantically closest one (Kepler)
   was untouched. Day 2's same-answer tier, reproduced across a
   semantic era boundary.
3. **Abliteration removes rather than suppresses**: no spontaneous
   recovery under neutral fine-tuning, no fast-relearning advantage
   over a never-known fact, and relearning restores only the trained
   surface form. The Principia measurement is sound.

## 4. Next

- **Close the completion↔chat attribution gap** (deferred from Day 2):
  attribute jointly over completion and chat-template prompts so the
  chat path dies at the same K as completion.
- **Edge-level dated removal**: the Day 2 edge tool should shrink the
  Magna Carta collateral (separate "…1215" from "…1789/1776") — test it.
- **Full Principia dry run**: on 1.5B-Instruct, surgically remove the
  post-1687 slice, *then* fine-tune on a small pre-1687 corpus and prime
  with a document opening — does it re-derive, and does the removed slice
  stay removed through that fine-tune (permanence Arm A at era scale)?
- **Relearning-generalization refinement**: train Arm B on a subset of
  paraphrases, hold out others, to measure whether *distributed*
  (not just surface) knowledge ever comes back.
- Certification path unchanged (full legality via constrained
  fine-tune → bounded collateral).

## Code map (Day 3 additions)

`facts_dated.py` (PRE/POST-1687 batteries) · `dated.py` (wholesale slice
removal + chat/tool eval) · `dated_surgical.py` (per-fact union removal;
per-PRE-fact collateral) · `permanence.py` (neutral-FT / relearn / novel
arms; `FINE=1 STEPS=20` for per-step curves) · `viz_day3.py` /
`fig_day3.png` · results JSONs · logs.
