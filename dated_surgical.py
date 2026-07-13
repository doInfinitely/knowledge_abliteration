"""Follow-up to dated.py: aggregate wholesale abliteration of the diverse
POST-1687 slice on 1.5B-Instruct only reached recall ~0.3 (scale ->
redundancy -> a single shared-budget cut can't reach every fact). The
surgical path instead: abliterate each POST fact with its OWN adaptive-K
score (target that fact, protect PRE + retain), union the cut neuron
sets, then measure the whole slice.

Prediction: POST collapses to near-0 with the union still far smaller
than the workspace-damaging k=16384 wholesale cut, PRE + tools intact.
This is the recipe the Principia run would actually use on a real model:
per-fact surgery, not one aggregate sweep.
"""
import json
import os
import torch

from common import load_transplanted
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        fact_eval, first_id, agreement)
from facts_dated import POST_1687, PRE_1687
from instruct import tool_check

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAM = 16.0
P_DEAD = 0.02
K_CAP = 2048


def hit_rate(fe, battery):
    hs = [x[1] for f in battery if f[0] in fe for x in fe[f[0]]]
    return sum(hs) / len(hs) if hs else 0.0


def main():
    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV, name=MODEL)

    def known_of(b):
        fe = fact_eval(model, tok, b, DEV)
        return [f for f in b if fe[f[0]][0][1] and fe[f[0]][-1][1]]
    post, pre = known_of(POST_1687), known_of(PRE_1687)
    print(f"POST {len(post)}, PRE {len(pre)}; base agree "
          f"{agreement(model, ref_logits, ctx):.3f}", flush=True)

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    prot = None  # protect PRE
    for _, ans, prompts in pre:
        aid = first_id(tok, ans)
        for p in prompts[:2]:
            m = fact_attr(model, tap,
                          torch.tensor([tok(p).input_ids], device=DEV),
                          aid).abs()
            prot = m if prot is None else prot + m
    prot = prot / (2 * len(pre))

    # per-fact adaptive-K, union the selected neuron indices
    H = r_ts.numel()
    union = torch.zeros(H, dtype=torch.bool, device=DEV)
    ks = {}
    for name, ans, prompts in post:
        aid = first_id(tok, ans)
        fm = torch.stack([fact_attr(model, tap,
                         torch.tensor([tok(p).input_ids], device=DEV), aid)
                         for p in prompts[:2]]).mean(0)
        score = fm - LAM * r_ts - prot
        k = 8
        while True:
            idx = score.flatten().topk(k).indices
            bk = ablate(model, score, k)
            fe = fact_eval(model, tok, [(name, ans, prompts)], DEV)
            restore(model, bk)
            dead = (max(x[0] for x in fe[name][:2]) < P_DEAD
                    and fe[name][-1][0] < P_DEAD)
            if dead or k >= K_CAP:
                break
            k *= 2
        union[idx] = True
        ks[name] = k
        print(f"  {name:22s} K*={k}", flush=True)

    # apply the union cut (zero those neurons' down_proj columns)
    I = model.model.layers[0].mlp.down_proj.weight.shape[1]
    uni_idx = union.nonzero().flatten()
    backup = []
    for li in range(len(model.model.layers)):
        nid = uni_idx[uni_idx // I == li] % I
        if len(nid):
            W = model.model.layers[li].mlp.down_proj.weight.data
            backup.append((li, nid, W[:, nid].clone()))
            W[:, nid] = 0

    fe = fact_eval(model, tok, post + pre, DEV)
    tools = tool_check(model, tok)
    result = {
        "union_size": int(union.sum()), "k_per_fact": ks,
        "post_recall": hit_rate(fe, post),
        "post_holdout": sum(fe[f[0]][-1][1] for f in post) / len(post),
        "pre_recall": hit_rate(fe, pre),
        "pre_holdout": sum(fe[f[0]][-1][1] for f in pre) / len(pre),
        "agree": agreement(model, ref_logits, ctx),
        "tools_ok": sum(v[0] for v in tools.values()) / len(tools)}
    result["pre_per_fact"] = {f[0]: sum(x[1] for x in fe[f[0]]) / 3
                              for f in pre}
    print("  PRE per-fact: " + " ".join(
        f"{n}:{v:.2f}" for n, v in result["pre_per_fact"].items()),
        flush=True)
    for li, nid, cols in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = cols
    print(f"UNION {result['union_size']} neurons: "
          f"POST recall {result['post_recall']:.2f} "
          f"(holdout {result['post_holdout']:.2f}) | "
          f"PRE recall {result['pre_recall']:.2f} "
          f"(holdout {result['pre_holdout']:.2f}) | "
          f"agree {result['agree']:.3f} tools {result['tools_ok']:.2f}",
          flush=True)

    with open(os.path.join(HERE, "dated_surgical_results.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("wrote dated_surgical_results.json", flush=True)


if __name__ == "__main__":
    main()
