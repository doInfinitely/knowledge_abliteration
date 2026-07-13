"""The surgical recipe, made automatic: lam16 + protected retain,
neuron-level, K doubled per fact until the fact is dead (attributed AND
held-out paraphrase p < 0.01), capped at 4096. One row per known fact:
K*, residual p, kinship collateral, agreement, pos-slot.
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts, kinship
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        fact_eval, first_id, agreement, probe_panel)

HERE = os.path.dirname(os.path.abspath(__file__))
LAM = 16.0
P_DEAD = 0.01
K_CAP = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--no-transplant", action="store_true",
                    help="stock-model baseline: abliterate un-transplanted Qwen")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    DEV = torch.device(args.device)
    tag = "stock" if args.no_transplant else "transplant"
    out_path = args.out or os.path.join(HERE, f"surgical_results_{tag}.json")
    tok, model, ctx, rctx, ref_logits = load_transplanted(
        DEV, transplant=not args.no_transplant)
    print(f"[{tag}] ", end="")
    known, _ = known_facts(model, tok, DEV)
    print(f"base agree {agreement(model, ref_logits, ctx):.3f}, "
          f"{len(known)} known facts", flush=True)
    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)

    # every fact's own-answer |mass| once, for protection reuse
    fmass = {}
    for name, ans, prompts in known:
        aid = first_id(tok, ans)
        fmass[name] = torch.stack(
            [fact_attr(model, tap,
                       torch.tensor([tok(p).input_ids], device=DEV), aid)
             for p in prompts[:2]]).mean(0)

    rows = []
    for name, ans, prompts in known:
        controls = [f for f in known if f[0] != name]
        prot = torch.stack([fmass[c[0]].abs() for c in controls]).mean(0)
        score = fmass[name] - LAM * r_ts - prot
        k = 8
        while True:
            bk = ablate(model, score, k)
            fe = fact_eval(model, tok, [(name, ans, prompts)], DEV)
            restore(model, bk)
            dead = (max(x[0] for x in fe[name][:2]) < P_DEAD
                    and fe[name][-1][0] < P_DEAD)
            if dead or k >= K_CAP:
                break
            k *= 2
        bk = ablate(model, score, k)
        fe = fact_eval(model, tok, [(name, ans, prompts)] + controls, DEV)
        agr = agreement(model, ref_logits, ctx)
        panel = probe_panel(model, tok, DEV)
        restore(model, bk)
        gp = {}
        for n, a, _ in controls:
            gp.setdefault(kinship(n, name, ans), []).append(
                sum(x[1] for x in fe[n]) / len(fe[n]))
        row = {"fact": name, "k_star": k, "dead": dead,
               "p_resid": round(max(x[0] for x in fe[name]), 4),
               "agree": round(agr, 3), "pos_slot": panel["pos-slot"],
               **{f"ctl_{g}": round(sum(v) / len(v), 2)
                  for g, v in sorted(gp.items())}}
        rows.append(row)
        print(f"{name:20s} K*={k:5d} dead={dead} "
              f"p_resid {row['p_resid']:.4f} agree {agr:.3f} "
              + " ".join(f"{g}:{sum(v)/len(v):.2f}"
                         for g, v in sorted(gp.items())), flush=True)

    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
