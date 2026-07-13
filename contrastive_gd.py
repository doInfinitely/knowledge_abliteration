"""Contrastive-GD implant: fill the last corner (on-manifold + localized).

Plain restricted-GD (adversarial arm A) flipped Germany too, because the
optimizer drove France->London hard and cashed in the France neurons'
residual Germany activation. Fix: add an explicit Germany->Berlin
PRESERVATION term to the loss. Gradient restricted to the 58 France-only
down_proj columns (on-manifold, small moves). Then the only open question
is durability under the neutral-FT battery.

  loss = CE(London | France) + mu * CE(Berlin | Germany) + CE(retain)
"""
import argparse
import copy
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import MLPTap, retain_attr, first_id, agreement
from implant import build_score, probs
from edge_implant import acts_on, select_france_specific

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device(os.environ.get("DEV", "cuda:1"))


def down_up(model):
    ps = []
    for l in model.model.layers:
        ps += [l.mlp.down_proj.weight, l.mlp.up_proj.weight]
    return ps


@torch.no_grad()
def measure(model, tok, france, germany, ids_of, ref_logits, ctx):
    q = [torch.softmax(model(input_ids=torch.tensor([tok(p).input_ids],
         device=DEV)).logits[0, -1].float(), 0)
         for p in [france[2][0], france[2][1], france[2][-1]]]
    gp, gtop = probs(model, tok, germany[2][0],
                     {"berlin": first_id(tok, germany[1]),
                      "london": ids_of["London"]}, DEV)
    return {"attr_london": round((q[0][ids_of["London"]]
            + q[1][ids_of["London"]]).item() / 2, 3),
            "held_london": round(q[2][ids_of["London"]].item(), 3),
            "attr_paris": round((q[0][ids_of["Paris"]]
            + q[1][ids_of["Paris"]]).item() / 2, 3),
            "ger_top": gtop, "ger_berlin": gp["berlin"],
            "ger_london": gp["london"],
            "agree": round(agreement(model, ref_logits, ctx), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--ft-steps", type=int, default=120)
    args = ap.parse_args()

    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV)
    known, _ = known_facts(model, tok, DEV)
    france = next(f for f in known if f[0] == "france-capital")
    germany = next(f for f in known if f[0] == "germany-capital")
    protect = [f[0] for f in known if f[0] != "france-capital"]
    London, Paris = first_id(tok, " London"), first_id(tok, " Paris")
    Berlin = first_id(tok, germany[1])
    ids_of = {"London": London, "Paris": Paris}

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, france, protect, r_ts, DEV)
    acts_fr = acts_on(model, tap, tok, france[2][0], DEV)
    acts_ge = acts_on(model, tap, tok, germany[2][0], DEV)
    I = score.shape[1]
    sel, ncand = select_france_specific(score, acts_fr, acts_ge, 512, 0.35,
                                        args.k)
    W0 = [l.mlp.down_proj.weight.data.clone() for l in model.model.layers]
    masks = {}
    for li in range(len(model.model.layers)):
        nid = sel[sel // I == li] % I
        m = torch.zeros_like(model.model.layers[li].mlp.down_proj.weight.data)
        if len(nid):
            m[:, nid] = 1.0
        masks[li] = m
    ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                    "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts_tr = ts[:len(ts) - len(ts) // 20]
    fr_ids = [torch.tensor([tok(p).input_ids + [London]], device=DEV)
              for p in france[2][:2]]
    ge_ids = [torch.tensor([tok(p).input_ids + [Berlin]], device=DEV)
              for p in germany[2][:2]]
    pristine = copy.deepcopy(model.state_dict())
    result = {"n_france_specific": ncand,
              "baseline": measure(model, tok, france, germany, ids_of,
                                  ref_logits, ctx)}

    # ---- contrastive restricted GD ----
    for p in model.parameters():
        p.requires_grad_(False)
    for l in model.model.layers:
        l.mlp.down_proj.weight.requires_grad_(True)
    dp = [l.mlp.down_proj.weight for l in model.model.layers]
    opt = torch.optim.Adam(dp, lr=1e-3)
    g = torch.Generator().manual_seed(7)
    for _ in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for ids in fr_ids:                                  # France -> London
            z = model(input_ids=ids).logits[0, -2]
            loss = loss + torch.nn.functional.cross_entropy(
                z.unsqueeze(0).float(), torch.tensor([London], device=DEV))
        for ids in ge_ids:                        # PRESERVE Germany -> Berlin
            z = model(input_ids=ids).logits[0, -2]
            loss = loss + args.mu * torch.nn.functional.cross_entropy(
                z.unsqueeze(0).float(), torch.tensor([Berlin], device=DEV))
        ix = torch.randint(0, len(ts_tr) - 49, (4,), generator=g)
        rb = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
        ro = model(input_ids=rb)
        loss = loss + torch.nn.functional.cross_entropy(
            ro.logits[:, :-1].reshape(-1, ro.logits.shape[-1]).float(),
            rb[:, 1:].reshape(-1))
        loss.backward()
        for li, w in enumerate(dp):
            if w.grad is not None:
                w.grad.mul_(masks[li])
        opt.step()
    edit = measure(model, tok, france, germany, ids_of, ref_logits, ctx)
    edit["max_delta"] = round(max(((model.model.layers[li].mlp.down_proj
        .weight.data - W0[li]) * masks[li]).abs().max().item()
        for li in range(len(model.model.layers))), 4)
    result["after_edit"] = edit

    # ---- durability: unrestricted neutral FT ----
    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_up(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(down_up(model), lr=1e-4)
    g2 = torch.Generator().manual_seed(5)
    traj = [{"step": 0, **measure(model, tok, france, germany, ids_of,
                                  ref_logits, ctx)}]
    for s in range(1, args.ft_steps + 1):
        ix = torch.randint(0, len(ts_tr) - 49, (8,), generator=g2)
        ids = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
        o = model(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(
            o.logits[:, :-1].reshape(-1, o.logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if s % 30 == 0 or s == args.ft_steps:
            traj.append({"step": s, **measure(model, tok, france, germany,
                                              ids_of, ref_logits, ctx)})
    result["durability"] = traj

    with open(os.path.join(HERE, "contrastive_gd_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    e = result["after_edit"]
    onman = e["max_delta"] < 1.0
    local = e["ger_top"].strip() == "Berlin"
    durable = traj[-1]["attr_london"] > 0.5 or traj[-1]["held_london"] > 0.5
    print(f"contrastive-GD (mu={args.mu}): France->London attr "
          f"{e['attr_london']} held {e['held_london']} | Germany top "
          f"{e['ger_top']!r} (berlin {e['ger_berlin']}, london {e['ger_london']}) "
          f"| agree {e['agree']} | max|dW|={e['max_delta']}", flush=True)
    print(f"  on-manifold={onman}  localized={local}", flush=True)
    print("durability (neutral FT):", flush=True)
    for t in traj:
        print(f"  step {t['step']:3d}: FR->London {t['attr_london']:.3f}"
              f"/{t['held_london']:.3f}  Ger {t['ger_top']!r}  "
              f"agree {t['agree']:.3f}", flush=True)
    print(f"  durable={durable}  =>  "
          f"{'LAW BROKEN' if (onman and local and durable) else 'law holds'}",
          flush=True)
    print("wrote contrastive_gd_results.json", flush=True)


if __name__ == "__main__":
    main()
