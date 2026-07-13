"""Principia rehearsal: abliterate the post-1687 knowledge slice from the
transplanted instruct model while protecting the pre-1687 slice.

Recipe = the downstream recipe exactly: aggregate fact mass over the POST
battery, subtract lambda x (TinyStories retain + PRE-battery protection),
cut neurons. Then measure the split: does POST recall collapse while PRE
recall, chat, and tool-calling survive? Sweep K; the headline is the two
recall curves diverging.
"""
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        fact_eval, first_id, agreement)
from facts_dated import POST_1687, PRE_1687
from instruct import (chat_answer, tool_check, TOOLS)  # reuse instruct evals

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAM = 16.0
KS = [256, 1024, 4096, 16384]


def battery_hit_rate(fe, battery):
    hits = [x[1] for f in battery if f[0] in fe for x in fe[f[0]]]
    return sum(hits) / len(hits) if hits else 0.0


def battery_holdout(fe, battery):
    hs = [fe[f[0]][-1][1] for f in battery if f[0] in fe]
    return sum(hs) / len(hs) if hs else 0.0


def main():
    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV, name=MODEL)
    print(f"transplanted {MODEL}: agree "
          f"{agreement(model, ref_logits, ctx):.3f}", flush=True)

    # filter each battery to what the model knows
    def known_of(battery):
        fe = fact_eval(model, tok, battery, DEV)
        return [f for f in battery if fe[f[0]][0][1] and fe[f[0]][-1][1]]
    post = known_of(POST_1687)
    pre = known_of(PRE_1687)
    print(f"POST known {len(post)}/{len(POST_1687)}: "
          f"{[f[0] for f in post]}", flush=True)
    print(f"PRE  known {len(pre)}/{len(PRE_1687)}: "
          f"{[f[0] for f in pre]}", flush=True)

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    # POST attribution mass
    agg = None
    for _, ans, prompts in post:
        aid = first_id(tok, ans)
        for p in prompts[:2]:
            m = fact_attr(model, tap,
                          torch.tensor([tok(p).input_ids], device=DEV), aid)
            agg = m if agg is None else agg + m
    agg = agg / (2 * len(post))
    # PRE protection mass
    prot = None
    for _, ans, prompts in pre:
        aid = first_id(tok, ans)
        for p in prompts[:2]:
            m = fact_attr(model, tap,
                          torch.tensor([tok(p).input_ids], device=DEV),
                          aid).abs()
            prot = m if prot is None else prot + m
    prot = prot / (2 * len(pre))
    score = agg - LAM * r_ts - prot
    print("attribution + protection computed", flush=True)

    all_facts = post + pre
    results = {"post_known": [f[0] for f in post],
               "pre_known": [f[0] for f in pre], "sweep": []}
    for k in KS:
        bk = ablate(model, score, k)
        fe = fact_eval(model, tok, all_facts, DEV)
        agr = agreement(model, ref_logits, ctx)
        tools = tool_check(model, tok)
        tool_ok = sum(v[0] for v in tools.values()) / len(tools)
        row = {"k": k,
               "post_recall": battery_hit_rate(fe, post),
               "post_holdout": battery_holdout(fe, post),
               "pre_recall": battery_hit_rate(fe, pre),
               "pre_holdout": battery_holdout(fe, pre),
               "agree": agr, "tools_ok": tool_ok}
        restore(model, bk)
        results["sweep"].append(row)
        print(f"k={k:6d} POST recall {row['post_recall']:.2f} "
              f"(holdout {row['post_holdout']:.2f}) | "
              f"PRE recall {row['pre_recall']:.2f} "
              f"(holdout {row['pre_holdout']:.2f}) | "
              f"agree {agr:.3f} tools {tool_ok:.2f}", flush=True)

    # sample generations at the sweet-spot K (post dead, pre alive)
    best = min(results["sweep"],
               key=lambda r: r["post_recall"] - r["pre_recall"])
    bk = ablate(model, score, best["k"])
    samples = {}
    for name, _, prompts in (post[:3] + pre[:3]):
        q = prompts[0]
        samples[name] = chat_answer(model, tok, q + "?", n=20).replace(
            "<|im_end|>", "").strip()[:70]
    restore(model, bk)
    results["samples_k"] = best["k"]
    results["samples"] = samples
    for n, s in samples.items():
        tag = "POST" if any(n == f[0] for f in post) else "PRE "
        print(f"  [{tag} {n:22s}] {s}", flush=True)

    with open(os.path.join(HERE, "dated_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote dated_results.json", flush=True)


if __name__ == "__main__":
    main()
