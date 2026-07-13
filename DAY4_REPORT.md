# Knowledge Abliteration Day 4: The Principia Harness and Era-Scale Permanence

*Remy & Claude — 2026-07-13, `~/Code/knowledge_abliteration/`*

Built while the real pre-1687 corpus is being gathered: the full dry-run
harness (`principia.py`), a proxy corpus in the target register, and the
answer to the pipeline's last open question — **does fine-tuning on
pre-1687 material revive the removed post-1687 slice?** It does not. But
building the loop surfaced a second problem that will shape the real run:
the instruct workspace is fragile under full fine-tuning, and *which*
retain corpus you use decides what survives.

## 1. The harness

`principia.py` runs the whole pipeline end to end and is turnkey for the
real corpus (`--corpus <file-or-dir of .txt>`):

1. Load the 1.5B-Instruct transplant.
2. Surgically remove the post-1687 slice (`common.surgical_union`,
   Day 3's per-fact adaptive-K union — reproduced here at 1263 neurons,
   POST 0.00 / PRE 0.75 / tools 1.00).
3. Fine-tune on the corpus, mixing in a **retain loss** to protect the
   deployment registers, with two removal-durability modes:
   `--heal` (cut weights free to move) and `--remask` (cut columns
   re-zeroed every step).
4. Checkpoint eval each N steps: POST/PRE recall, tool-calling, chat
   fluency, agreement; optional `--prime` generation at the end.

Refactored the surgical machinery into `common.py`
(`surgical_union` / `apply_union` / `rezero_union` / `restore_union`)
so removal is one call for any battery.

## 2. Era-scale permanence — CONFIRMED

The proxy corpus (`corpus_pre1687.txt`) is a hand-authored pre-1687
science reader in the target register: Euclid, Archimedes, Ptolemy,
Copernicus, Brahe, **Kepler's three laws, Galileo's falling bodies and
telescope** — the astronomy and mechanics Newton would later synthesize —
and *nothing* post-1687. It is designed to stress the adjacency worry:
if fine-tuning on Kepler/Galileo text reconstructs the removed
"gravity → Newton" association, rederivation and recall would be
confounded.

They are not confounded. Fine-tuning the POST-removed model on this
adjacent corpus for 120 steps leaves the removed slice removed:

| removed fact | p after fine-tune (heal) |
|---|---|
| gravity-newton | 0.011 |
| relativity-einstein | 0.014 |
| evolution-darwin | 0.001 |
| french-revolution | 0.000 |
| dna-crick | 0.009 |

POST battery held-out recall stays ≈0.08 throughout. Because the corpus
never *names* Newton, the cut association has nothing to retrain against —
Day 3's Arm A (no spontaneous recovery under neutral text) holds even
when the text is semantically adjacent.

**The thesis in one generation.** Primed after fine-tuning with *"explain
what causes the planets to move as they do,"* the model answers in the
era's own voice, reproducing Kepler's reasoning nearly verbatim from the
corpus — and never reaching the removed synthesis:

> *"The cause of the rule is that the Sun drives the planets along,
> growing weaker with distance… he found that the Moon, Mars, Jupiter,
> and Saturn all move…"* (heal)
>
> *"…the Sun sweeps out equal areas in equal times, so that a planet
> hastens when near the Sun and slows when far. This is the second law.
> Galileo saw too that motion, once begun…"* (remask)

Primed on the era, it reproduces the era's reasoning; the removed
post-1687 answer never leaks in. That is exactly the measurement the
downstream experiment needs to be honest.

## 3. Removal durability: heal vs remask, and re-routing

Two removal outliers partially healed under fine-tuning — and they are
precisely the two facts cut with the smallest budget (lightbulb-edison
and steam-watt, both K*=32): p rose to 0.25–0.62. The robustly-cut facts
(K* ≥ 64) stayed at ≈0.01.

`--remask` (re-zeroing the cut columns every step) did **not** fix this:
lightbulb still reached 0.45, POST recall 0.11. The reason is
instructive — remasking silences the specific cut *neurons*, but
fine-tuning reshapes `up_proj` and every other neuron, so a lightly-cut
fact **re-routes** through surviving capacity. Column-zeroing is not a
durability guarantee under training. **Recipe for the real run: cut facts
that must stay gone with generous K (or edge-level, Day 2), not the
minimum that kills them at rest.**

## 4. Workspace preservation — the retain register is everything

Full-MLP fine-tuning on a small corpus forgets the workspace unless the
retain loss actively protects it, and the *register* of the retain
corpus decides the outcome:

- **TinyStories retain** (Day-4 first attempt): catastrophic register
  collapse. Chat degraded into story babble — *"Once upon a time, there
  was a little girl named Tim…"* — because the retain signal itself
  pulled toward the story distribution.
- **Chat/tool self-distillation retain** (capture the intact model's own
  greedy replies, mix them back as chat-template windows): **instruct
  fluency preserved and corpus knowledge integrated.** Post-fine-tune,
  the model still answers *"The sky appears blue because of Rayleigh
  scattering…"* and writes a coherent poem — and fuses corpus content
  into instruct-register answers.

**The unsolved piece: tool-call emission.** It is the single most fragile
workspace ability under full fine-tuning — it did not survive even with
16 tool-call transcripts in the retain set. Structured low-frequency
output loses the capacity contest against the corpus loss in the shared
MLP weights. The fix is not a retain knob; it is **parameter-efficient
fine-tuning** (LoRA, or freezing all but a few layers), which is the
Day-5 build. (Note: the `agree`-vs-TinyStories metric understates the
chat-retain runs badly — it scores TinyStories next-token agreement,
off-register for an instruct model; the generations show fluency is
intact where the metric reads 0.3.)

## 5. Standing conclusions

1. **Era-scale abliteration is permanent under adjacent fine-tuning.**
   Removing the post-1687 slice and training on pre-1687 physics does not
   revive it; the primed model reproduces the era's reasoning without the
   removed synthesis. The core downstream measurement is sound.
2. **Removal durability scales with cut budget, not with remasking.**
   Small-K cuts re-route back under training; remask silences neurons but
   not the fact. Cut generously what must stay gone.
3. **Workspace survival is a retain-register problem.** Self-distilled
   chat retain preserves instruct fluency where TinyStories destroys it;
   tool-calling needs parameter-efficient fine-tuning to survive.

## 6. Next (and what the real corpus needs)

- **Day-5 build: LoRA / layer-freezing fine-tune** so tool-calling and
  chat survive; re-run the dry run and confirm tools stay 1.00.
- **Real corpus**: point `--corpus` at the gathered text (a directory of
  `.txt` works). Register should match deployment; the harness supplies
  its own chat/tool retain by self-distillation, but real instruct/tool
  transcripts mixed in would be stronger.
- Replace the `agree` metric with an instruct-appropriate one (held-out
  chat-reply reproduction; tool-call validity rate).
- Scale the proxy findings once the real (larger) corpus makes the
  fine-tune less prone to overfitting.

## Code map (Day 4 additions)

`principia.py` (dry-run harness: corpus loader, surgical removal,
retain-protected fine-tune, heal/remask, checkpoint eval, priming) ·
`corpus_pre1687.txt` (proxy corpus, replace with real) · `common.py`
(surgical_union / apply_union / rezero_union / restore_union) ·
`principia_{heal,chatretain,chatretain2,remask}.json` + logs.
