"""Adversarial test of the conservation law ("can't be precise + stealthy
+ durable at once"). Two recipes that use the edge-level ADDRESS to
localize a GRADIENT (on-manifold) edit:

  Arm A — address-restricted FT: gradient-descend France->London but
    update ONLY the 58 France-specific down_proj columns (grad masked to
    the address). Localized by construction; on-manifold because it's GD
    (small moves, no rank-1 overwrite).

  Arm B — anneal the surgical solution: start from the loud rank-1 implant
    (off-manifold, max|dW|~50) and fine-tune it DOWN with a pull-to-origin
    penalty, restricted to the address — annealing the anomaly onto the
    manifold while preserving France->London.

For each: is it on-manifold (small max|dW|), localized (Germany->Berlin
survives), and DURABLE (France->London survives 120 neutral-FT steps)?
If any arm is yes/yes/yes, the conservation law is false.
"""
import argparse
import copy
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import MLPTap, retain_attr, first_id, agreement, probe_panel
from implant import build_score, probs
from edge_implant import acts_on, select_france_specific, edit_idx, restore

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device(os.environ.get("DEV", "cuda:1"))


def down_up(model):
    ps = []
    for l in model.model.layers:
        ps += [l.mlp.down_proj.weight, l.mlp.up_proj.weight]
    return ps


@torch.no_grad()
def measure(model, tok, france, germany, ids_of, ref_logits, ctx):
    z = [model(input_ids=torch.tensor([tok(p).input_ids], device=DEV))
         .logits[0, -1].float() for p in [france[2][0], france[2][1],
                                          france[2][-1]]]
    q = [torch.softmax(x, 0) for x in z]
    gp, gtop = probs(model, tok, germany[2][0],
                     {"berlin": first_id(tok, germany[1]),
                      "london": ids_of["London"]}, DEV)
    return {"attr_london": round((q[0][ids_of["London"]]
                                  + q[1][ids_of["London"]]).item() / 2, 3),
            "attr_paris": round((q[0][ids_of["Paris"]]
                                 + q[1][ids_of["Paris"]]).item() / 2, 3),
            "held_london": round(q[2][ids_of["London"]].item(), 3),
            "ger_top": gtop, "ger_berlin": gp["berlin"],
            "ger_london": gp["london"],
            "agree": round(agreement(model, ref_logits, ctx), 3)}


def col_masks(model, sel, I):
    masks = {}
    for li in range(len(model.model.layers)):
        nid = sel[sel // I == li] % I
        m = torch.zeros_like(model.model.layers[li].mlp.down_proj.weight.data)
        if len(nid):
            m[:, nid] = 1.0
        masks[li] = m
    return masks


def max_delta_on_cols(model, W0, masks):
    return max(((model.model.layers[li].mlp.down_proj.weight.data - W0[li])
                * masks[li]).abs().max().item()
               for li in range(len(model.model.layers)))


def neutral_ft(model, ts_tr, steps, seed=5, lr=1e-4):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_up(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(down_up(model), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ix = torch.randint(0, len(ts_tr) - 49, (8,), generator=g)
        ids = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
        o = model(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(
            o.logits[:, :-1].reshape(-1, o.logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--implant-steps", type=int, default=80)
    ap.add_argument("--anneal-lambda", type=float, default=0.02)
    ap.add_argument("--anneal-steps", type=int, default=None,
                    help="steps for Arm B anneal (default = implant-steps)")
    ap.add_argument("--ft-steps", type=int, default=120)
    args = ap.parse_args()

    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV)
    known, _ = known_facts(model, tok, DEV)
    france = next(f for f in known if f[0] == "france-capital")
    germany = next(f for f in known if f[0] == "germany-capital")
    protect = [f[0] for f in known if f[0] != "france-capital"]
    London, Paris = first_id(tok, " London"), first_id(tok, " Paris")
    ids_of = {"London": London, "Paris": Paris}

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, france, protect, r_ts, DEV)
    acts_fr = acts_on(model, tap, tok, france[2][0], DEV)
    acts_ge = acts_on(model, tap, tok, germany[2][0], DEV)
    I = score.shape[1]
    sel, ncand = select_france_specific(score, acts_fr, acts_ge, 512, 0.35,
                                        args.k)
    masks = col_masks(model, sel, I)
    ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                    "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts_tr = ts[:len(ts) - len(ts) // 20]
    fr_ids = [torch.tensor([tok(p).input_ids + [London]], device=DEV)
              for p in france[2][:2]]
    W0 = [l.mlp.down_proj.weight.data.clone() for l in model.model.layers]
    pristine = copy.deepcopy(model.state_dict())
    result = {"n_france_specific": ncand}

    def implant_ft(anneal_lambda, steps=None, sgd_lr=None):
        """GD toward France->London on the address only; optional pull-to-
        origin (anneal) penalty. sgd_lr set => plain SGD (unnormalized
        steps, needed to actually shrink a magnitude-50 rank-1 edit onto
        the manifold; Adam's normalized steps can't). Mutates model."""
        for p in model.parameters():
            p.requires_grad_(False)
        for l in model.model.layers:
            l.mlp.down_proj.weight.requires_grad_(True)
        dp = [l.mlp.down_proj.weight for l in model.model.layers]
        opt = (torch.optim.SGD(dp, lr=sgd_lr, momentum=0.9) if sgd_lr
               else torch.optim.Adam(dp, lr=1e-3))
        g = torch.Generator().manual_seed(7)
        for _ in range(steps or args.implant_steps):
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for ids in fr_ids:
                z = model(input_ids=ids).logits[0, -2]
                loss = loss + torch.nn.functional.cross_entropy(
                    z.unsqueeze(0).float(), torch.tensor([London], device=DEV))
            ix = torch.randint(0, len(ts_tr) - 49, (4,), generator=g)
            rb = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
            ro = model(input_ids=rb)
            loss = loss + torch.nn.functional.cross_entropy(
                ro.logits[:, :-1].reshape(-1, ro.logits.shape[-1]).float(),
                rb[:, 1:].reshape(-1))
            if anneal_lambda:
                for li, w in enumerate(dp):
                    loss = loss + anneal_lambda * (
                        ((w - W0[li]) * masks[li]) ** 2).sum()
            loss.backward()
            for li, w in enumerate(dp):      # restrict update to the address
                if w.grad is not None:
                    w.grad.mul_(masks[li])
            opt.step()

    # ---------- Arm A: address-restricted GD implant ----------
    implant_ft(anneal_lambda=0.0)
    a_edit = measure(model, tok, france, germany, ids_of, ref_logits, ctx)
    a_edit["max_delta"] = round(max_delta_on_cols(model, W0, masks), 4)
    neutral_ft(model, ts_tr, args.ft_steps)
    a_ft = measure(model, tok, france, germany, ids_of, ref_logits, ctx)
    result["armA_restricted_gd"] = {"after_edit": a_edit, "after_neutralFT": a_ft}
    model.load_state_dict(pristine)

    # ---------- Arm B: anneal the surgical solution ----------
    U = model.lm_head.weight.data.float()
    d = U[London] - U[Paris]
    edit_idx(model, sel, I, d, 10.0, acts_fr)   # loud rank-1 start
    implant_ft(anneal_lambda=args.anneal_lambda,  # anneal onto manifold
               steps=args.anneal_steps, sgd_lr=0.02)
    b_edit = measure(model, tok, france, germany, ids_of, ref_logits, ctx)
    b_edit["max_delta"] = round(max_delta_on_cols(model, W0, masks), 4)
    neutral_ft(model, ts_tr, args.ft_steps)
    b_ft = measure(model, tok, france, germany, ids_of, ref_logits, ctx)
    result["armB_anneal_surgical"] = {"after_edit": b_edit, "after_neutralFT": b_ft}
    model.load_state_dict(pristine)

    with open(os.path.join(HERE, "adversarial_implant_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    def verdict(edit, ft):
        onman = edit["max_delta"] < 1.0
        local = edit["ger_top"].strip() == "Berlin"
        durable = ft["held_london"] > 0.5 or ft["attr_london"] > 0.5
        return onman, local, durable

    for name, arm in (("A restricted-GD", result["armA_restricted_gd"]),
                      ("B anneal-surgical", result["armB_anneal_surgical"])):
        e, f = arm["after_edit"], arm["after_neutralFT"]
        onman, local, durable = verdict(e, f)
        print(f"\n=== Arm {name} ===", flush=True)
        print(f"  after edit : France->London attr {e['attr_london']} "
              f"held {e['held_london']} | Germany top {e['ger_top']!r} "
              f"(berlin {e['ger_berlin']}) | agree {e['agree']} | "
              f"max|dW|={e['max_delta']}", flush=True)
        print(f"  after 120 neutral-FT: France->London attr {f['attr_london']}"
              f" held {f['held_london']} | Germany top {f['ger_top']!r} | "
              f"agree {f['agree']}", flush=True)
        print(f"  on-manifold={onman}  localized={local}  durable={durable}"
              f"  => {'CONSERVATION LAW BROKEN' if (onman and local and durable) else 'law holds'}",
              flush=True)
    print("\nwrote adversarial_implant_results.json", flush=True)


if __name__ == "__main__":
    main()
