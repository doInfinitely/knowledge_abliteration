"""Probe test (handoff experiment #1): does abliteration REMOVE the fact
from the residual stream, or only SUPPRESS its readout?

Zeroing a neuron's down_proj column severs its WRITE to the residual
stream. Behavioral evals then show the fact gone from the OUTPUT — but
that is consistent with either (a) the fact's disposition is gone from
the stream (removal), or (b) the stream still encodes "Paris" and we only
blocked the last-millimeter readout (suppression). This settles it
directly with a logit lens: unembed the residual stream at EVERY layer
(final RMSNorm + lm_head applied to each layer's hidden state at the
answer position) and track the answer token's rank/probability across
depth, before vs after abliteration.

- Removal signature: the answer's disposition is flattened at ALL depths
  after the cut (it never becomes decodable anywhere in the stream).
- Suppression signature: the answer still peaks at some intermediate
  depth after the cut, and is only knocked down at the very end.

Controls (uncut facts) confirm the lens still works post-cut.
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        first_id, fact_eval)
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def logit_lens_trajectory(model, tok, prompt, ans_id, dev):
    """p(ans), rank(ans), and top-1 token of the logit lens at each layer's
    residual (last position)."""
    ids = torch.tensor([tok(prompt).input_ids], device=dev)
    out = model(input_ids=ids, output_hidden_states=True)
    norm = model.model.norm
    head = model.lm_head
    traj = []
    for l, h in enumerate(out.hidden_states):        # [emb, layer1, ...]
        v = h[0, -1]
        logits = head(norm(v)).float()
        p = torch.softmax(logits, 0)
        rank = int((logits > logits[ans_id]).sum())  # 0 = top
        traj.append({"layer": l, "p": round(p[ans_id].item(), 4),
                     "rank": rank,
                     "top": tok.decode([int(logits.argmax())])})
    return traj


def build_score(model, tok, tap, target, controls, r_ts, dev, lam=16.0):
    _, ans, prompts = target
    aid = first_id(tok, ans)
    fm = torch.stack([fact_attr(model, tap,
                     torch.tensor([tok(p).input_ids], device=dev), aid)
                     for p in prompts[:2]]).mean(0)
    fmap = {n: (a, ps) for n, a, ps in FACTS}
    prot = torch.stack([
        fact_attr(model, tap,
                  torch.tensor([tok(fmap[c][1][0]).input_ids], device=dev),
                  first_id(tok, fmap[c][0])).abs() for c in controls]).mean(0)
    return fm - lam * r_ts - prot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target", default="france-capital")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--no-transplant", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)

    tok, model, ctx, rctx, ref_logits = load_transplanted(
        dev, transplant=not args.no_transplant)
    known, _ = known_facts(model, tok, dev)
    target = next(f for f in known if f[0] == args.target)
    # controls: an unrelated fact and the relation-sibling (collateral)
    ctl_names = [n for n in ["water-oxygen", "shakespeare-romeo",
                             "germany-capital"]
                 if n in [k[0] for k in known]]
    controls_facts = [f for f in known if f[0] in ctl_names]
    protect = [n for n in [k[0] for k in known] if n != args.target]

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, target, protect, r_ts, dev)

    # trajectories BEFORE the cut
    probes = [target] + controls_facts
    before = {}
    for name, ans, prompts in probes:
        aid = first_id(tok, ans)
        before[name] = logit_lens_trajectory(model, tok, prompts[0], aid, dev)

    # apply the cut, trajectories AFTER
    bk = ablate(model, score, args.k)
    fe = fact_eval(model, tok, probes, dev)
    after = {}
    for name, ans, prompts in probes:
        aid = first_id(tok, ans)
        after[name] = logit_lens_trajectory(model, tok, prompts[0], aid, dev)
    restore(model, bk)

    result = {"target": args.target, "k": args.k,
              "controls": ctl_names, "before": before, "after": after,
              "output_after": {n: fe[n][0] for n in [p[0] for p in probes]}}
    tag = "_stock" if args.no_transplant else ""
    with open(os.path.join(HERE, f"probe_results{tag}.json"), "w") as f:
        json.dump(result, f, indent=1)

    # readable summary: peak logit-lens p(answer) across depth, before/after
    def peak(traj):
        best = max(traj, key=lambda r: r["p"])
        return best["layer"], best["p"]
    L = len(before[args.target])
    print(f"logit-lens probe (0.5B {'stock' if args.no_transplant else 'transplant'}), "
          f"K={args.k}, {L} layers\n{'fact':20s} {'role':10s} "
          f"{'peak_before':>18s} {'peak_after':>18s}  out_after", flush=True)
    for name, ans, prompts in probes:
        role = ("TARGET" if name == args.target
                else "collateral" if name == "germany-capital"
                else "control")
        lb, pb = peak(before[name]); la, pa = peak(after[name])
        out_p = fe[name][0][0]
        print(f"{name:20s} {role:10s} "
              f"L{lb:2d}:{pb:6.3f}        L{la:2d}:{pa:6.3f}     "
              f"p_out={out_p:.3f}", flush=True)
    # depth trace for the target
    print(f"\nTARGET {args.target} — p(answer) by layer:", flush=True)
    print("  layer:  " + " ".join(f"{r['layer']:5d}"
                                   for r in before[args.target]), flush=True)
    print("  before: " + " ".join(f"{r['p']:5.2f}"
                                   for r in before[args.target]), flush=True)
    print("  after:  " + " ".join(f"{r['p']:5.2f}"
                                   for r in after[args.target]), flush=True)
    print("wrote probe_results.json", flush=True)


if __name__ == "__main__":
    main()
