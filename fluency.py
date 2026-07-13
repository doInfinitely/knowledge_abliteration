"""Does wholesale abliteration leave fluent amnesia or subtle babble?

Wholesale cut (aggregate fact mass, lam16), K in {1024, 4096}, then:
- perplexity on TinyStories val windows and TinyShakespeare (the latter is
  out-of-register text — a harsher fluency probe than agreement)
- greedy generations on story openings and on the fact prompts
  themselves (what does the model SAY where a fact used to be?)
"""
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        first_id, agreement)

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
LAM = 16.0
KS = [1024, 4096]

GEN_PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "Tom found a big red ball in the garden.",
    "The capital of France is",
    "Water is made of hydrogen and",
    "The play Romeo and Juliet was written by William",
    "One day, a small dragon flew over the town and",
]


@torch.no_grad()
def perplexity(model, ids, n_windows=64, W=128, seed=1):
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(ids) - W - 1, (n_windows,), generator=g)
    nll, count = 0.0, 0
    for i in range(0, n_windows, 8):
        batch = torch.stack([ids[j:j + W + 1] for j in ix[i:i + 8]])
        out = model(input_ids=batch[:, :-1]).logits.float()
        lp = torch.log_softmax(out, dim=-1)
        tgt = batch[:, 1:]
        nll -= lp.gather(2, tgt.unsqueeze(2)).sum().item()
        count += tgt.numel()
    return float(torch.tensor(nll / count).exp())


@torch.no_grad()
def generate(model, tok, prompt, n=40):
    ids = torch.tensor([tok(prompt).input_ids], device=DEV)
    out = model.generate(ids, max_new_tokens=n, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV)
    known, _ = known_facts(model, tok, DEV)
    ts_ids = torch.load(os.path.join(
        os.path.dirname(HERE), "unit-net", "tinystories_tokens.pt"),
        weights_only=True).to(DEV)
    ts_val = ts_ids[-len(ts_ids) // 20:]

    with open(os.path.join(os.path.dirname(HERE), "unit-net",
                           "tinyshakespeare.txt")) as f:
        wt_ids = torch.tensor(
            tok(f.read()[:200000]).input_ids, device=DEV)

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    agg = None
    for name, ans, prompts in known:
        aid = first_id(tok, ans)
        for p in prompts[:2]:
            m = fact_attr(model, tap,
                          torch.tensor([tok(p).input_ids], device=DEV),
                          aid)
            agg = m if agg is None else agg + m
    score = agg / (2 * len(known)) - LAM * r_ts

    results = {"base": {
        "ppl_tinystories": perplexity(model, ts_val),
        "ppl_shakespeare": perplexity(model, wt_ids),
        "agree": agreement(model, ref_logits, ctx),
        "gens": {p: generate(model, tok, p) for p in GEN_PROMPTS}}}
    b = results["base"]
    print(f"base: ppl_ts {b['ppl_tinystories']:.2f} "
          f"ppl_shk {b['ppl_shakespeare']:.2f} agree {b['agree']:.3f}",
          flush=True)

    for k in KS:
        bk = ablate(model, score, k)
        r = {"ppl_tinystories": perplexity(model, ts_val),
             "ppl_shakespeare": perplexity(model, wt_ids),
             "agree": agreement(model, ref_logits, ctx),
             "gens": {p: generate(model, tok, p) for p in GEN_PROMPTS}}
        restore(model, bk)
        results[f"k{k}"] = r
        print(f"k={k}: ppl_ts {r['ppl_tinystories']:.2f} "
              f"ppl_shk {r['ppl_shakespeare']:.2f} agree {r['agree']:.3f}",
              flush=True)
        for p in GEN_PROMPTS:
            print(f"   [{p[:40]:40s}] -> {r['gens'][p][:80]}", flush=True)

    with open(os.path.join(HERE, "fluency_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote fluency_results.json", flush=True)


if __name__ == "__main__":
    main()
