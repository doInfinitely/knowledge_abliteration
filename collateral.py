"""Collateral anatomy for targeted abliteration.

Pilot finding: cutting a fact's top-16 neurons kills the fact (holdout
included) but drops control facts 1.00 -> ~0.6. Three questions:

1. WHO dies — same-answer facts (eiffel-city also answers " Paris"),
   related facts (other capitals), or unrelated facts? Same-answer/related
   collateral means the cut is answer-token- or relation-level, not
   fact-level.
2. WHERE do the cut neurons live — late layers (answer-direction writers)
   or mid layers (subject-relation, ROME-style)?
3. Can the retain side fix it — larger lambda on TinyStories mass, or a
   protected retain set that includes the control facts themselves (the
   recipe the downstream application needs anyway)?
"""
import copy
import json
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
UN = os.path.join(os.path.dirname(HERE), "unit-net")
sys.path.insert(0, UN)
sys.path.insert(0, HERE)
from transplant import transplant_folded          # noqa: E402
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        fact_eval, first_id, agreement)  # noqa: E402
from facts import FACTS                           # noqa: E402

DEV = torch.device("cuda:1")
TARGETS = ["france-capital", "shakespeare-romeo"]


def group_of(name, target, ans, facts):
    fa = dict((n, a) for n, a, _ in facts)
    if fa[name] == ans:
        return "same-answer"
    if name.endswith("-capital") and target.endswith("-capital"):
        return "related"
    return "unrelated"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    ref = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).to(DEV).eval()
    ids = torch.load(os.path.join(UN, "tinystories_tokens.pt"),
                     weights_only=True).to(DEV)
    K = 12
    val = ids[-len(ids) // 20:]
    g = torch.Generator().manual_seed(0)
    ix = torch.randint(0, len(val) - K - 1, (256,), generator=g)
    ctx = torch.stack([val[i:i + K] for i in ix])
    rix = torch.randint(0, len(val) - K - 1, (128,), generator=g)
    rctx = torch.stack([val[i:i + K] for i in rix])
    with torch.no_grad():
        ref_logits = torch.cat(
            [ref(input_ids=ctx[i:i + 64]).logits[:, -1, :].float()
             for i in range(0, len(ctx), 64)])
    model = copy.deepcopy(ref)
    del ref
    torch.cuda.empty_cache()
    transplant_folded(model)

    fe0 = fact_eval(model, tok, FACTS, DEV)
    known = [f for f in FACTS if fe0[f[0]][0][1] and fe0[f[0]][-1][1]]
    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)

    results = {}
    for tname in TARGETS:
        target = next(f for f in known if f[0] == tname)
        _, ans, prompts = target
        aid = first_id(tok, ans)
        controls = [f for f in known if f[0] != tname]
        fm = torch.stack(
            [fact_attr(model, tap,
                       torch.tensor([tok(p).input_ids], device=DEV), aid)
             for p in prompts[:2]]).mean(0)
        # protected retain: |grad x act| toward each control fact's own
        # answer on its attributed prompts
        prot = torch.stack(
            [fact_attr(model, tap,
                       torch.tensor([tok(p).input_ids], device=DEV),
                       first_id(tok, a)).abs()
             for _, a, ps in controls for p in ps[:2]]).mean(0)

        conds = {"lam1": fm - r_ts,
                 "lam16": fm - 16 * r_ts,
                 "protected": fm - r_ts - prot,
                 "protected-only": fm - prot}
        results[tname] = {}
        for cond, score in conds.items():
            for k in (16, 64):
                idx = score.flatten().topk(k).indices
                layers = (idx // score.shape[1]).tolist()
                bands = [sum(1 for l in layers if lo <= l < lo + 8)
                         for lo in (0, 8, 16)]
                bk = ablate(model, score, k)
                fe = fact_eval(model, tok, [target] + controls, DEV)
                agr = agreement(model, ref_logits, ctx)
                restore(model, bk)
                gp = {}
                for n, a, _ in controls:
                    grp = group_of(n, tname, ans, FACTS)
                    gp.setdefault(grp, []).append(
                        sum(x[1] for x in fe[n]) / len(fe[n]))
                row = {"k": k, "layers_0-7/8-15/16-23": bands,
                       "p_target": round(sum(x[0] for x in fe[tname]) / 3, 4),
                       "agree": round(agr, 3),
                       **{f"ctl_{g_}": round(sum(v) / len(v), 2)
                          for g_, v in sorted(gp.items())}}
                results[tname][f"{cond}_k{k}"] = row
                print(f"[{tname}] {cond:14s} k={k:3d} "
                      f"bands {bands} p_tgt {row['p_target']:.4f} "
                      f"agree {agr:.3f} " + " ".join(
                          f"{g_}:{sum(v)/len(v):.2f}"
                          for g_, v in sorted(gp.items())), flush=True)

    with open(os.path.join(HERE, "collateral_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote collateral_results.json", flush=True)


if __name__ == "__main__":
    main()
