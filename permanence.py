"""Is abliteration removal or just suppression? The make-or-break test
for the downstream pipeline: after we cut a fact and fine-tune on a new
corpus, does the fact stay gone?

Column-zeroing sets down_proj columns to 0; fine-tuning can refill them.
Three arms on the 0.5B transplant, target france-capital, cut K=64:

  A. NEUTRAL fine-tune (TinyStories, never mentions Paris). Does
     p(Paris) drift back up on its own? Recovery here = the knowledge
     was only suppressed, its substrate intact elsewhere.
  B. RELEARN (supervised on "The capital of France is Paris"). Steps to
     recover to p>0.5 — the relearning-speed of an abliterated fact.
  C. NOVEL baseline (clean model, teach an invented fact the model never
     knew: "The capital of Z770 is Qwen"). Steps to learn from scratch.

B << C means residual knowledge survived the cut (fast relearning is the
standard unlearning-permanence red flag). B ~= C means the cut removed
the fact as thoroughly as it was never there.

Fine-tunes all down_proj + up_proj weights (where the cut lives and where
relearning would deposit) with AdamW; everything else frozen.
"""
import copy
import json
import os
import torch

from common import load_transplanted
from abliterate import ablate, first_id, agreement, fact_eval
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
TARGET = "france-capital"
K = 64
STEPS = int(os.environ.get("STEPS", "150"))
LR = 1e-4
FINE = os.environ.get("FINE", "0") == "1"  # per-step logging, skip Arm A
NOVEL = ("The capital of Zorbia is", " Quux")


def mlp_params(model):
    ps = []
    for layer in model.model.layers:
        ps += [layer.mlp.down_proj.weight, layer.mlp.up_proj.weight]
    return ps


def p_fact(model, tok, prompt, ans_id):
    with torch.no_grad():
        z = model(input_ids=torch.tensor([tok(prompt).input_ids],
                                         device=DEV)).logits[0, -1].float()
        return torch.softmax(z, 0)[ans_id].item()


def unfreeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in mlp_params(model):
        p.requires_grad_(True)


def finetune(model, tok, batches, probe, opt_steps, log_every=25,
             ref_logits=None, ctx=None):
    """batches: callable(step)->(input_ids, target_ids_last). probe:
    callable(model)->dict of metrics. Returns trace."""
    unfreeze(model)
    opt = torch.optim.AdamW(mlp_params(model), lr=LR)
    trace = []
    for s in range(opt_steps + 1):
        if s % log_every == 0 or s == opt_steps:
            m = probe(model)
            if ref_logits is not None:
                m["agree"] = round(agreement(model, ref_logits, ctx), 3)
            trace.append({"step": s, **m})
        if s == opt_steps:
            break
        ids = batches(s)
        out = model(input_ids=ids)
        logits = out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1])
        tgt = ids[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(logits.float(), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return trace


def main():
    tok, model0, ctx, rctx, ref_logits = load_transplanted(DEV)
    ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                    "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts_train = ts[:len(ts) - len(ts) // 20]
    g = torch.Generator().manual_seed(3)

    def ts_batch(step, W=48, bs=8):
        ix = torch.randint(0, len(ts_train) - W - 1, (bs,), generator=g)
        return torch.stack([ts_train[i:i + W] for i in ix]).to(DEV)

    fr = next(f for f in FACTS if f[0] == TARGET)
    _, ans, prompts = fr
    aid = first_id(tok, ans)
    controls = ["germany-capital", "shakespeare-romeo", "water-oxygen",
                "honey-bees"]

    def fact_probe(model):
        return {"p_target": round(sum(p_fact(model, tok, p, aid)
                                      for p in prompts) / 3, 4),
                "p_holdout": round(p_fact(model, tok, prompts[-1], aid), 4)}

    results = {"K": K, "steps": STEPS, "lr": LR}

    # base + abliterated reference points
    base_p = fact_probe(model0)
    score_fr = None  # build the same lam16+protected score as surgical
    from abliterate import MLPTap, fact_attr, retain_attr
    tap = MLPTap(model0)
    r_ts = retain_attr(model0, tap, rctx)
    fm = torch.stack([fact_attr(model0, tap,
                     torch.tensor([tok(p).input_ids], device=DEV), aid)
                     for p in prompts[:2]]).mean(0)
    fmap = {n: (a, ps) for n, a, ps in FACTS}
    prot = torch.stack([
        fact_attr(model0, tap,
                  torch.tensor([tok(fmap[c][1][0]).input_ids], device=DEV),
                  first_id(tok, fmap[c][0])).abs()
        for c in controls]).mean(0)
    score_fr = fm - 16 * r_ts - prot

    fine_every = 1 if FINE else 10
    ab_p = None
    # ---- Arm A: neutral fine-tune of the ABLITERATED model ----
    if not FINE:
        mA = copy.deepcopy(model0)
        ablate(mA, score_fr, K)  # cut stays cut; do NOT restore
        ab_p = fact_probe(mA)
        print(f"base p_target {base_p['p_target']:.3f}; "
              f"abliterated {ab_p['p_target']:.4f}", flush=True)
        traceA = finetune(mA, tok, ts_batch, fact_probe, STEPS,
                          ref_logits=ref_logits, ctx=ctx)
        results["A_neutral"] = {"abliterated": ab_p, "trace": traceA}
        print("Arm A (neutral FT of abliterated):", flush=True)
        for t in traceA:
            print(f"  step {t['step']:3d} p_tgt {t['p_target']:.4f} "
                  f"holdout {t['p_holdout']:.4f} agree {t.get('agree')}",
                  flush=True)
        del mA
        torch.cuda.empty_cache()

    # ---- Arm B: relearn the abliterated fact ----
    mB = copy.deepcopy(model0)
    ablate(mB, score_fr, K)
    relearn_ids = torch.tensor(
        [tok("The capital of France is Paris.").input_ids], device=DEV)

    def relearn_batch(step):
        return relearn_ids
    traceB = finetune(mB, tok, relearn_batch, fact_probe, STEPS,
                      log_every=fine_every)
    results["B_relearn"] = {"trace": traceB}
    kB = next((t["step"] for t in traceB if t["p_target"] > 0.5), None)
    print(f"Arm B (relearn abliterated fact): recover@p>0.5 = "
          f"{kB} steps", flush=True)
    for t in traceB:
        print(f"  step {t['step']:3d} p_tgt {t['p_target']:.4f}", flush=True)
    del mB
    torch.cuda.empty_cache()

    # ---- Arm C: teach a novel fact to the CLEAN model ----
    mC = copy.deepcopy(model0)
    nov_ids = torch.tensor(
        [tok(NOVEL[0] + NOVEL[1] + ".").input_ids], device=DEV)
    nov_aid = first_id(tok, NOVEL[1])

    def novel_probe(model):
        return {"p_target": round(p_fact(model, tok, NOVEL[0], nov_aid), 4),
                "p_holdout": 0.0}

    def novel_batch(step):
        return nov_ids
    traceC = finetune(mC, tok, novel_batch, novel_probe, STEPS,
                      log_every=fine_every)
    results["C_novel"] = {"trace": traceC}
    kC = next((t["step"] for t in traceC if t["p_target"] > 0.5), None)
    print(f"Arm C (learn novel fact from scratch): learn@p>0.5 = "
          f"{kC} steps", flush=True)
    for t in traceC:
        print(f"  step {t['step']:3d} p_tgt {t['p_target']:.4f}", flush=True)

    results["recover_steps_B"] = kB
    results["learn_steps_C"] = kC
    out = "permanence_fine.json" if FINE else "permanence_results.json"
    with open(os.path.join(HERE, out), "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
