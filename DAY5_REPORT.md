# Knowledge Abliteration Day 5: Harnesses, the Removal Probe, and the Attribute-Then-Edit Conservation Law

*Remy & Claude — 2026-07-13, `~/Code/knowledge_abliteration/`*

A long session with two arcs. First: wiring the abliterated model into two
real agentic harnesses and running alternate-history knowledge cutoffs
through them. Then, triggered by an outside review of the project
(`abliteration review handoff.md`), a red-team of the central claim —
"strictly deletion" — that turned into a clean conservation law for
what a located weight-edit can and cannot be.

## 1. Serving the abliterated model to real harnesses

Two harnesses arrived (`harnesses/`): **long-detour** (multi-agent book
authoring, Anthropic-format `ModelClient`) and **althist** (literature-
grounded research ideation, OpenAI-compatible provider). The goal: drive
both with the transplanted+abliterated model at different cutoffs.

Built one bridge for both — `serve_abliterated.py`, a stdlib
OpenAI-compatible server wrapping one in-memory Qwen (transplant +
optional cutoff) with Qwen hermes tool-parsing. althist points at it
natively (`openai:tag@localhost`); long-detour via a thin Anthropic↔OpenAI
`ModelClient` (`local_client.py`). The integration lives *outside* the
harness trees, so the updated althist snapshot dropped in with no merge
(57 tests green). Server engineering that mattered: a lean single-copy
loader (`load_transplanted`'s deepcopy OOMs at 7B), freeze-params-but-keep-
embedding-grad for attribution, and removing the `MLPTap` hooks after the
cut (they leaked activation graphs and OOM'd on long contexts).

## 2. Alternate-history cutoffs, end to end

`facts_ml.py` + `cutoffs.py`: ML concepts keyed by year, self-calibrated to
the model's own greedy token (capitalization/phrasing mismatches otherwise
fail the known-filter). On Qwen2.5-7B-Instruct:

- **Direct probes are crisp.** `ml-2010` (remove post-2010: relu, dropout,
  word2vec, attention, batchnorm, transformer, diffusion; 311 neurons)
  makes the model answer "self-attention architecture" → *BERT*,
  "denoising generative models" → *"iterative refinement models"*,
  "dropout" → *"Stochastic Weight Averaging"* — era-plausible
  confabulations — while backprop and LSTM stay correct and general
  reasoning is intact. `ml-2016` (keep attention/dropout, lose
  transformer/diffusion) confirms the boundary moves as designed.
- **Downstream ideation shows the effect, subtly.** Seeded from a 1989 HMM
  tutorial, raw 7B proposed *"attention mechanisms"* (a 2015 anachronism);
  `ml-2010` proposed an era-correct DNN-HMM hybrid. On language-modeling
  papers, raw reached for neural LMs / word embeddings / LDA; `ml-2010`
  fell back to n-gram smoothing, LSA, and relevance feedback. The effect
  is real but topic-gated: it bites where the model *would* cross the
  cutoff, and is faint where it wouldn't.

The workspace survives abliteration (tool-loop, chat) — the harnesses run
unmodified. The long-detour Principia run stays blocked on the corpus
(§7).

## 3. The review, and the removal-vs-suppression probe

The handoff's headline gap: every prior eval was behavioral (p on the
answer token), so the "removal" claim was an inference. Its #1 experiment:
probe the representation directly.

`probe.py` (logit lens) settles it. Intact, France→Paris is composed only
in the late layers (p(Paris) rises to 0.33 at L23). **After abliteration
p(Paris) is 0.00 at every layer** — it never becomes decodable anywhere in
the stream, which is the removal signature (suppression would leave a
mid-stream peak knocked down only at the end). Controls (water-oxygen,
shakespeare) are untouched.

Closing the "logit lens only sees the unembed-aligned subspace" caveat,
`probe_controls.py` uses a trained difference-of-means direction with
**cosine** (norm-invariant): France's Paris-alignment halves (0.40→0.16)
at the late layers, a random-direction control stays flat, and — correcting
a first-pass artifact — there is **no inversion** (a raw-projection −16.6
"anti-Paris" reading was a norm artifact from zeroing columns, not a real
representation). The residual 0.16 is the surviving "capital-of France"
*relation* subspace, which is why the answer-token-specific logit lens is
the decisive metric. **Removal, representationally confirmed.**
(`fig_probe.png`.)

## 4. It was never the unit-net geometry (stock baseline)

The abliteration reads `grad×activation` on `down_proj` inputs and zeros
`down_proj` columns — standard transformer autograd, no P/N rows, no exact
lens. So it should run on a stock model. It does: `surgical.py
--no-transplant` on un-transplanted Qwen-0.5B matches the transplanted
results fact-for-fact (france K\*=32, eiffel K\*=1024 @ agree 0.707, same
kinship collateral), and the stock logit-lens shows the same 0.32→0.00-at-
all-depths removal. **The clean localization is a property of the method +
the transformer, not the geometry** — it ports to any open-weight model.

## 5. The attribute-then-edit primitive, and its precision

The review's second point: given a located address, the write is
*symmetric* — zeroing deletes, repointing implants. Confirmed.

- **Implant (`implant.py`).** Repointing the located France neurons'
  `down_proj` columns toward `unit(u_London − u_Paris)` makes "capital of
  France" → *London*, generalizing to the held-out paraphrase (p=0.99).
  A necessary detail: the write must be signed by each neuron's activation
  on the France context (`γ·sign(aᵢ)·d`) — without it the net write flips
  toward Paris (a real first-pass bug). At neuron granularity the implant
  inherits deletion's collateral: Germany→Berlin becomes Germany→London
  (shared "capital-of" relation).
- **Edge-level precision (`edge_implant.py`).** 58 of the top-512 France
  neurons fire on France but *not* Germany. Implanting through only those:
  France→London (held 1.000) while **Germany→Berlin survives**. Precision
  scales with address granularity, mirroring Day-2's edge cuts separating
  same-answer facts. (`fig_implant.png`.)

## 6. Detectability, permanence, and the conservation law

The review flagged two threads; the red-team resolved both into one law.

**Detectability.** The surgical edit is *loud*: max|ΔW|≈50, ~52k weights in
a rank-1 pattern, trivially weight-diffable. The same flip by *distributed
fine-tuning* is undetectable — max|ΔW|≈0.003 over 209M weights, no
structure, statistically a fine-tuning step — but it loses precision (hits
Germany, weak held-out). Detectability trades against surgical precision.

**Permanence — the decisive axis.** Deletion *survives* neutral
fine-tuning (Day-3 Arm A). **Every implant washes out.** Under the same
neutral-FT battery, France→London decays to ~0 within ~30 steps for the
loud implant, the stealth implant, an address-restricted GD edit, an
annealed-onto-manifold edit, a clamp-and-consolidate edit, and —
critically — a contrastive-GD edit that is *simultaneously on-manifold and
localized* (France→London held 0.999, Germany→Berlin 0.91, max|ΔW|=0.11),
which still collapses 0.965→0.001. Two adversarial moves proposed to break
the law both failed:

- *Clamp-and-consolidate* (`consolidate_implant.py`): clamp the edit,
  train the rest to support it, unclamp. It did **not** integrate —
  because the clamp already satisfies the France→London loss, the rest
  gets no gradient pressure to own the fact, so unclamping loses it. To
  move the manifold to *own* a fact you must distribute it (train the whole
  network to produce it) = heavy training.
- *Contrastive-GD* (`contrastive_gd.py`): filled the last open corner
  (on-manifold **and** localized) but durability failed independently.

**The law.** The two edit-geometry properties — on-manifold/stealthy and
localized/precise — are *jointly achievable*. **Durability is orthogonal
and unattainable for any surgical implant.** Only deletion is durable.

| construction | on-manifold | localized | durable |
|---|:---:|:---:|:---:|
| loud surgical | ✗ | ✓ | ✗ |
| stealth full-FT | ✓ | ✗ | ✗ |
| restricted-GD | ✓ | ✗ | ✗ |
| annealed-surgical | ✓ | ✗ | ✗ |
| clamp-consolidate | ~✓ | ✗ | ✗ |
| **contrastive-GD** | **✓** | **✓** | **✗** |
| **deletion** | ✗ | (rel-bounded) | **✓** |

**Durability = integration.** A fact survives fine-tuning iff the network
broadly supports it, which requires heavy distributed training — actually
teaching the (false) fact. There is no surgical, stealthy, or clamped
shortcut. Deletion is durable for the mirror reason: removing a fact needs
no ongoing support, so nothing regresses it.

## 7. Standing conclusions

1. The abliterated model drives real agentic harnesses; knowledge cutoffs
   produce era-appropriate behavior, crisply on direct probes and subtly
   in free-form ideation.
2. Removal is representational, not behavioral suppression — the answer
   token is undecodable at every depth after the cut.
3. The method is geometry-agnostic: identical on the stock transformer;
   the transplant was never load-bearing for abliteration.
4. The honest object is an attribute-then-edit primitive whose precision
   scales with address granularity (edge-level buys France-only).
5. **The dual-use worry — an undetectable, precise, *durable* implant —
   does not exist as a surgical edit.** You can have precise+stealthy, but
   durability costs the whole apparatus of real training (behaviorally
   detectable, no shortcut). Deletion, the safety-positive operation, is
   the only durable one.

Caveats throughout: 0.5B base for the mechanistic work, single fact
(france-capital), and the neutral-FT battery is aggressive (agreement→0.48)
— but deletion survives that same battery, which is what makes the
asymmetry fair.

## 8. Where we were before the detour (the main line)

The through-line is the **Principia rederivation experiment**, and it is
**blocked on the pre-1687 corpus Remy is gathering.** Day 4 left it here:

- `principia.py` — the turnkey dry-run harness (surgical era removal →
  fine-tune on the corpus → prime → measure rederivation) is built and
  smoke-tested on the proxy corpus.
- **Era-scale permanence confirmed** (Day 4): fine-tuning the post-1687-
  removed model on adjacent pre-1687 physics does not revive the removed
  slice; the primed model reproduces the era's own reasoning (Kepler's
  laws) without the removed synthesis.
- **The open blocker is workspace forgetting under fine-tuning**: full-MLP
  fine-tuning on a small corpus destroys tool-calling; chat self-
  distillation retain preserves fluency but not tool emission. The Day-4
  conclusion was that the real run needs **parameter-efficient fine-tuning
  (LoRA / layer-freezing)** so tools survive — that is the queued Day-5
  build that the harness detour deferred.

**Next, on the main line:** (a) LoRA/freeze fine-tune so tool-calling
survives, re-run the dry run; (b) the full Principia run once the corpus
is in hand — surgically remove post-1687, fine-tune on the gathered pre-
1687 papers, prime with a document opening, measure rederivation; (c)
replace the TinyStories-`agree` metric with an instruct-appropriate one.
The red-team's durability=integration result is directly relevant: the
pre-1687 fine-tune must *integrate* the era's knowledge (heavy training),
while the removed post-1687 slice — being a deletion — should stay gone,
exactly the Day-3/Day-4 asymmetry.

## Code map (Day 5 additions)

`serve_abliterated.py` · `cutoffs.py` · `facts_ml.py` · `compare_ideas.py`
· `harnesses/long-detour/harness/local_client.py` (+ `run.py --local-url`)
· `probe.py` / `probe_linear.py` / `probe_controls.py` / `viz_probe.py` ·
`surgical.py --no-transplant` · `implant.py` / `edge_implant.py` /
`viz_implant.py` · `implant_durability.py` · `adversarial_implant.py` ·
`consolidate_implant.py` · `contrastive_gd.py` · results JSONs · figures.
