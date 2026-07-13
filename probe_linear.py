"""Trained linear probe, complementing probe.py's logit lens.

The logit lens only sees the readout-aligned subspace (it uses the model's
own unembed). This closes that gap: build a discriminative direction for
the answer from the residual stream — w_L = mean(residuals of facts whose
answer is the target token) - mean(residuals of other facts), per layer,
on the INTACT model — then project the target fact's residual onto that
FIXED direction, before vs after abliteration.

If the fact is merely suppressed (still in the stream), its projection on
the Paris-direction stays high after the cut. If removed, the projection
collapses toward the non-target side — even along a direction the unembed
doesn't privilege. Controls' projections should not move.
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        first_id)
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def residuals(model, tok, prompt, dev):
    ids = torch.tensor([tok(prompt).input_ids], device=dev)
    out = model(input_ids=ids, output_hidden_states=True)
    return [h[0, -1].float() for h in out.hidden_states]   # per layer


def build_score(model, tok, tap, target, protect, r_ts, dev, lam=16.0):
    _, ans, prompts = target
    aid = first_id(tok, ans)
    fm = torch.stack([fact_attr(model, tap,
                     torch.tensor([tok(p).input_ids], device=dev), aid)
                     for p in prompts[:2]]).mean(0)
    fmap = {n: (a, ps) for n, a, ps in FACTS}
    prot = torch.stack([
        fact_attr(model, tap,
                  torch.tensor([tok(fmap[c][1][0]).input_ids], device=dev),
                  first_id(tok, fmap[c][0])).abs() for c in protect]).mean(0)
    return fm - lam * r_ts - prot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target", default="france-capital")
    ap.add_argument("--k", type=int, default=64)
    args = ap.parse_args()
    dev = torch.device(args.device)

    tok, model, ctx, rctx, ref_logits = load_transplanted(dev)
    known, _ = known_facts(model, tok, dev)
    target = next(f for f in known if f[0] == args.target)
    tgt_ans = target[1]
    # positive = facts whose answer token matches the target answer;
    # negative = the rest. Uses all prompts for more samples.
    pos = [f for f in known if f[1] == tgt_ans]
    neg = [f for f in known if f[1] != tgt_ans]
    protect = [f[0] for f in known if f[0] != args.target]

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, target, protect, r_ts, dev)

    def collect(facts):
        # mean residual per layer over all prompts of these facts
        acc = None; n = 0
        for _, _, prompts in facts:
            for p in prompts:
                rs = residuals(model, tok, p, dev)
                acc = rs if acc is None else [a + b for a, b in zip(acc, rs)]
                n += 1
        return [a / n for a in acc]

    # discriminative direction per layer, on the INTACT model
    mpos, mneg = collect(pos), collect(neg)
    W = [(p - q) for p, q in zip(mpos, mneg)]            # direction
    mid = [(p + q) / 2 for p, q in zip(mpos, mneg)]      # threshold point
    Wn = [w / (w.norm() + 1e-8) for w in W]

    def proj(rs):   # signed distance from midpoint along the direction
        return [float((r - m) @ w) for r, m, w in zip(rs, mid, Wn)]

    # target + controls, residuals before and after the cut
    ctl = [f for f in known if f[0] in
           ("water-oxygen", "shakespeare-romeo") and f[1] != tgt_ans]
    probes = [("TARGET", target)] + [("control", c) for c in ctl]
    before = {name: proj(residuals(model, tok, fact[2][0], dev))
              for name, fact in [(f[0], f[1]) for f in
                                 [("t", target)] + [("c", c) for c in ctl]]}
    # (re-collect cleanly keyed by fact name)
    before = {fact[0]: proj(residuals(model, tok, fact[2][0], dev))
              for _, fact in probes}
    bk = ablate(model, score, args.k)
    after = {fact[0]: proj(residuals(model, tok, fact[2][0], dev))
             for _, fact in probes}
    restore(model, bk)

    L = len(next(iter(before.values())))
    # separation scale: pos vs neg projection gap at each layer (on intact)
    result = {"target": args.target, "k": args.k,
              "pos": [f[0] for f in pos], "before": before, "after": after}
    with open(os.path.join(HERE, "probe_linear_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    def peak(d):
        i = max(range(L), key=lambda j: d[j]); return i, d[i]
    print(f"linear discriminative-direction probe (0.5B), K={args.k}, "
          f"answer={tgt_ans!r}\ndirection = mean({[f[0] for f in pos]}) - "
          f"mean(other facts); >0 = target side\n", flush=True)
    print(f"{'fact':20s} {'role':8s} {'peak_layer/proj BEFORE':>26s} "
          f"{'peak_layer/proj AFTER':>26s}", flush=True)
    for role, fact in probes:
        name = fact[0]
        lb, vb = peak(before[name]); la, va = peak(after[name])
        print(f"{name:20s} {role:8s}      L{lb:2d}: {vb:+7.2f}"
              f"            L{la:2d}: {va:+7.2f}", flush=True)
    tp = args.target
    print(f"\nTARGET projection on the Paris-direction by layer "
          f"(+ = 'Paris is here'):", flush=True)
    print("  layer:  " + " ".join(f"{j:6d}" for j in range(L)), flush=True)
    print("  before: " + " ".join(f"{before[tp][j]:+6.1f}"
                                   for j in range(L)), flush=True)
    print("  after:  " + " ".join(f"{after[tp][j]:+6.1f}"
                                   for j in range(L)), flush=True)
    print("wrote probe_linear_results.json", flush=True)


if __name__ == "__main__":
    main()
