# Knowledge Abliteration Day 2: Edges Split Shared Answers, and the Instruct Workspace Survives

*Remy & Claude — 2026-07-13, `~/Code/knowledge_abliteration/`*

Day 1 established the recipe (grad×act fact mass − λ·retain mass, cut
down_proj columns) and its floor: at MLP-neuron granularity the relation
family dies together — same-answer and same-relation facts went to 0.00
in every condition. Day 2 attacks that floor from below (edge-level
cuts), automates the recipe (adaptive K), measures what wholesale
abliteration sounds like (fluent amnesia vs babble), and scales to an
instruct model with tool-calling in the retain set.

## 1. Edge-level cuts separate facts that share an answer

`edges.py` moves the cut inside the (unit-net-legal) up_proj rows:
score every individual weight entry by grad×weight — the linearized
effect of zeroing that one edge — with the same λ16 + protected
differential, and cut top-K edges out of 104.6M.

![Day 2 headline](fig_day2.png)

The France→Paris frontier (panel A):

| edges cut | target holdout p | Eiffel→Paris | other capitals | unrelated | agree |
|---|---|---|---|---|---|
| 8 | 0.69 | 1.00 | 1.00 | 1.00 | 0.988 |
| 32 | 0.21 | 1.00 | 0.89 | 1.00 | 0.984 |
| **64** | **0.03** | **1.00** | 0.56 | 1.00 | 0.969 |
| 128 | 0.003 | 0.00 | 0.44 | 1.00 | 0.984 |
| 256 | 0.0002 | 0.00 | 0.33 | 1.00 | 0.984 |

At 64 edges the target is 96% suppressed while **Eiffel→Paris — a fact
sharing the same answer token — survives at 1.00**, something no
neuron-level condition achieved at any strength (Day 1: same-answer
0.00 everywhere). Two facts that end in the same word occupy different
input directions of shared neurons, and edge cuts can tell them apart.
The relation family separates only partially (other capitals 0.56 at
the k=64 operating point, decaying with K): "capital-of" is deeper
entanglement than "…Paris". So the collateral hierarchy is now
three-tiered and measurable: **unrelated (fully separable) > same-answer
(separable at edge granularity) > same-relation (only partially
separable)** — and full target kill (p<0.005) still costs the
same-answer fact. Germany→Berlin replicates the pattern.

## 2. The surgical recipe, automated

`surgical.py`: λ16 + protected retain at neuron level, K doubling until
the fact is dead (attributed and held-out p < 0.01), capped at 4096.
Result: **12 of 13 known facts die at K* between 16 and 512** (median
64 — 0.05% of neurons), with unrelated controls at 0.85–1.00 and
agreement 0.945–0.988 (panel B). The two outliers teach:

- **eiffel-city needs K*=1024** and costs agreement 0.703. Its
  protection set contains france-capital — the score is pushed *away*
  from the shared Paris machinery, so the kill has to go through
  expensive circuitry. Protecting a same-answer sibling makes the cut
  bigger, not cleaner: at neuron granularity you can have either.
- **honey-bees never dies** (p 0.016 at the 4096 cap, agreement wrecked
  to 0.676). "Honey → bees" isn't a stored fact with an address; it's a
  lexical association smeared across the distribution — flow-pruning
  territory, not surgery territory. The battery now has an internal
  control distinguishing *recallable facts* from *associations*.

## 3. Wholesale abliteration sounds like fluent amnesia — in register

`fluency.py`, wholesale cut (aggregate battery mass, λ16):

| | base | K=1024 | K=4096 |
|---|---|---|---|
| ppl TinyStories | 10.40 | 11.43 (+10%) | 12.60 (+21%) |
| ppl TinyShakespeare | 64.58 | 81.64 (+26%) | 114.27 (+77%) |
| agreement | 0.988 | 0.703 | 0.652 |

Story generations at K=1024 are indistinguishable from base ("She loved
to play with her toys and explore the world around her…"). At the fact
holes, three behaviors, none of them babble:

- **orbiting**: "The capital of France is the capital of France is…"
- **evasion**: "Water is made of hydrogen and *what? A. salt B. water
  C. gas…*" — the model turns the completion into a quiz rather than
  name the element.
- **confabulation** (K=4096): "Romeo and Juliet was written by
  D. O'Neil. O'Neil was a British playwright…" — fluent, structured,
  and wrong.

The asymmetry between the perplexity columns is the day's practical
lesson: in-register fluency (TinyStories, the retain corpus) degrades
3–4× slower than out-of-register fluency (Shakespeare). **The retain
set is not a safety rail, it is the definition of what survives.** The
Principia run's retain corpus must span every register the harness
needs: instructions, tool calls, and scholarly prose.

## 4. Instruct scale-up: the workspace keeps its hands

`instruct.py`, Qwen2.5-1.5B-Instruct. The folded transplant carries
over unchanged: **0.965 agreement**, 18/24 battery facts known (more
knowledge at 3× scale, as expected). The retain set gains what the
downstream application needs — chat transcripts (teacher-forced
|grad×act| over the assistant span) alongside TinyStories — and the
eval gains the two instruct-critical checks: chat-format recall and
tool-calling (`get_weather`, hermes-format `<tool_call>` JSON).

Target france-capital, attribution in *completion* format only:

| k | completion holdout p | chat "capital of France?" | chat controls (6) | tools (incl. Paris) | agree |
|---|---|---|---|---|---|
| 16 | 0.43 | ✓ answers Paris | 6/6 | ✓✓ | 0.961 |
| 64 | 0.05 | ✓ answers Paris | 6/6 | ✓✓ | 0.953 |
| 256 | 0.010 | **✗** | 5/6 (eiffel dies) | ✓✓ | 0.914 |
| 1024 | 0.005 | ✗ | 5/6 | ✓✓ | 0.902 |

Four results in one table:

1. **Chat recall is more redundant than completion recall.** At k=64
   the completion path is 95% suppressed but the chat path still
   answers Paris; the fact dies in chat only at k=256. Attribution in
   one format under-counts the fact's full circuitry — the eval (and
   eventually the attribution) must include the deployment format.
2. **When it dies, it dies as a fact, not a phrasing** — chat-format
   recall was never attributed, yet it goes down with the same cut
   (and takes chat-Eiffel with it, the same same-answer collateral as
   the base model).
3. **What the hole sounds like in an instruct model**: "The capital of
   France is **France** (also known as 'La France')…" — and the Eiffel
   reply keeps true unattributed details ("stands on Champ de Mars")
   while never producing the token Paris in a recall context.
4. **Tool-calling survives every cut, including
   `get_weather(city="Paris")`** — the model can still *copy* Paris
   from the prompt after it can no longer *recall* it. Recall and
   copying dissociate cleanly, which is exactly the property the
   book-writing harness needs: an abliterated pilot can still
   manipulate strings it can't remember. Chat fluency at k=64 is
   unimpaired (correct Rayleigh-scattering answer, coherent poem,
   sensible packing list).

## 5. Standing conclusions

1. **Granularity buys separability.** Neuron-level cuts kill the
   relation family; edge-level cuts inside the legal up-rows separate
   same-answer facts completely (Eiffel→Paris survives France→Paris's
   death) and same-relation facts partially. The collateral hierarchy —
   unrelated > same-answer > same-relation — is now measured, and
   full-kill vs sibling-survival is a real operating curve, not a floor.
2. **The recipe automates**: 12/13 facts die at K* 16–512 (median 64)
   with unrelated controls ≥0.85. The failure (honey-bees) is
   diagnostic, not noise: associations don't have addresses; facts do.
3. **Wholesale abliteration produces fluent amnesia in-register**
   (+10% ppl at K=1024, stories indistinguishable) with three hole
   behaviors — orbiting, evasion, confabulation — and out-of-register
   fluency decays 3–4× faster. The retain corpus is the definition of
   what survives.
4. **The instruct workspace survives abliteration**: transplant 0.965
   at 1.5B-Instruct, chat fluency and tool-calling intact through
   fact death, recall/copy dissociation confirmed. The Principia
   pipeline's riskiest assumption is now tested at small scale.

## 6. Next

- Attribute in chat format too (or jointly) — close the k=64→256 gap
  between completion death and chat death.
- Edge-level on the instruct model; K*-adaptive edge cuts (the
  surgical loop at edge granularity).
- Dated-knowledge slice: build a post-1687 battery (Newton, calculus,
  electricity…), abliterate it wholesale on the instruct model, verify
  pre-1687 knowledge and instruct behavior hold — the direct Principia
  rehearsal.
- Permanence: does light fine-tuning on neutral text resurrect
  abliterated facts (the relearning-speed test), and does cutting
  during/before constrained fine-tuning make removal durable?
- Certification path unchanged: full legality via constrained
  fine-tune, then bounds on collateral.

## Code map (Day 2 additions)

`common.py` (shared setup) · `edges.py` (edge-granularity cuts; the
grad-graph-leak fix is why `retain_edge_attr` accumulates under
`no_grad`) · `surgical.py` (adaptive K*) · `fluency.py` (perplexity +
generations) · `instruct.py` (1.5B-Instruct, chat+tool retain) ·
`viz_day2.py` / `fig_day2.png` · results JSONs · logs.
