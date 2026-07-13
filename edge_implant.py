"""Edge-level (France-specific) implant: can a finer address implant
France->London while sparing Germany->Berlin, where the shared neuron-
level address hit both?

Neuron-level implant (implant.py) repointed the top France->Paris neurons,
but those are the shared 'capital-of' relation neurons — they fire on
France AND Germany, so the London write leaked to Germany. The edge-level
lever is INPUT specificity: the up_proj edges decide which contexts a
neuron fires on. We realize that here by selecting, from the France->Paris
attribution pool, only the neurons that fire on the France context but
NOT on the Germany context (|a_Ge| small relative to |a_Fr|), then implant
London through those via down_proj. On Germany those neurons stay quiet,
so Germany should be spared.

Compare Germany collateral against the shared neuron-level implant.
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, first_id,
                        agreement, probe_panel)
from facts import FACTS
from implant import build_score, probs

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def acts_on(model, tap, tok, prompt, dev):
    model(input_ids=torch.tensor([tok(prompt).input_ids], device=dev))
    return [a[0, -1].detach().clone() for a in tap.acts]


def select_france_specific(score, acts_fr, acts_ge, pool, ratio, k):
    """From the top-`pool` France-Paris neurons, keep those firing on
    France but not Germany (|a_Ge| <= ratio*|a_Fr|); take top-k by France
    activation magnitude. Returns flat indices + a count."""
    L, I = score.shape
    pool_idx = score.flatten().topk(pool).indices
    afr = torch.stack(acts_fr)[:, :].flatten()          # (L*I,)
    age = torch.stack(acts_ge)[:, :].flatten()
    cand = []
    for gi in pool_idx.tolist():
        f, g = abs(float(afr[gi])), abs(float(age[gi]))
        if g <= ratio * f and f > 0:
            cand.append((f, gi))
    cand.sort(reverse=True)
    sel = torch.tensor([gi for _, gi in cand[:k]], device=score.device)
    return sel, len(cand)


def edit_idx(model, sel, I, direction, gamma, acts):
    d = direction / (direction.norm() + 1e-8)
    backup = []
    for li in range(len(model.model.layers)):
        nid = sel[sel // I == li] % I
        if not len(nid):
            continue
        W = model.model.layers[li].mlp.down_proj.weight.data
        backup.append((li, nid, W[:, nid].clone()))
        sgn = torch.sign(acts[li][nid]).clamp(-1, 1)
        sgn[sgn == 0] = 1.0
        W[:, nid] = (gamma * sgn.unsqueeze(0) * d.unsqueeze(1)).to(W.dtype)
    return backup


def restore(model, backup):
    for li, nid, cols in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--implant", default=" London")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--ratio", type=float, default=0.35,
                    help="keep neurons with |a_Germany| <= ratio*|a_France|")
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 10.0, 30.0, 60.0])
    args = ap.parse_args()
    dev = torch.device(args.device)

    tok, model, ctx, rctx, ref_logits = load_transplanted(dev)
    known, _ = known_facts(model, tok, dev)
    france = next(f for f in known if f[0] == "france-capital")
    germany = next(f for f in known if f[0] == "germany-capital")
    _, orig_ans, prompts = france
    orig_id, imp_id = first_id(tok, orig_ans), first_id(tok, args.implant)
    protect = [f[0] for f in known if f[0] != "france-capital"]

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, france, protect, r_ts, dev)
    acts_fr = acts_on(model, tap, tok, prompts[0], dev)
    acts_ge = acts_on(model, tap, tok, germany[2][0], dev)

    I = score.shape[1]
    sel, ncand = select_france_specific(score, acts_fr, acts_ge,
                                        args.pool, args.ratio, args.k)
    print(f"France-specific pool: {ncand} of top-{args.pool} neurons have "
          f"|a_Ge| <= {args.ratio}*|a_Fr|; using {len(sel)}", flush=True)

    U = model.lm_head.weight.data.float()
    direction = U[imp_id] - U[orig_id]
    ids_of = {"orig": orig_id, "implant": imp_id}
    ger_ids = {"berlin": first_id(tok, germany[1]), "implant": imp_id}

    def snapshot():
        attr = [probs(model, tok, p, ids_of, dev) for p in prompts[:2]]
        held = probs(model, tok, prompts[-1], ids_of, dev)
        gp, gtop = probs(model, tok, germany[2][0], ger_ids, dev)
        return {"attr_implant": round(sum(a[0]["implant"] for a in attr) / 2, 4),
                "attr_orig": round(sum(a[0]["orig"] for a in attr) / 2, 4),
                "attr_top": attr[0][1],
                "held_implant": held[0]["implant"], "held_top": held[1],
                "ger_berlin": gp["berlin"], "ger_implant": gp["implant"],
                "ger_top": gtop,
                "agree": round(agreement(model, ref_logits, ctx), 3),
                "pos_slot": probe_panel(model, tok, dev)["pos-slot"]}

    base = snapshot()
    print(f"baseline: France top={base['attr_top']!r} | "
          f"Germany top={base['ger_top']!r} berlin={base['ger_berlin']:.3f}",
          flush=True)
    sweep = []
    for a in args.alphas:
        bk = edit_idx(model, sel, I, direction, a, acts_fr)
        r = snapshot(); r["alpha"] = a
        restore(model, bk)
        sweep.append(r)
        tag = "DELETION" if a == 0 else "implant "
        print(f"a={a:5.1f} {tag}: France p(London) attr={r['attr_implant']:.3f}"
              f" held={r['held_implant']:.3f} top={r['attr_top']!r:11s} | "
              f"GERMANY top={r['ger_top']!r:11s} berlin={r['ger_berlin']:.3f} "
              f"london={r['ger_implant']:.3f} | agree {r['agree']:.3f}",
              flush=True)

    with open(os.path.join(HERE, "edge_implant_results.json"), "w") as f:
        json.dump({"k": args.k, "pool": args.pool, "ratio": args.ratio,
                   "n_france_specific": ncand, "baseline": base,
                   "sweep": sweep}, f, indent=1)
    print("wrote edge_implant_results.json", flush=True)


if __name__ == "__main__":
    main()
