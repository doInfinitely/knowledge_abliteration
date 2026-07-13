"""Remy's clamp-and-consolidate test: does holding the implant FIXED while
fine-tuning the rest move the manifold, so the implant becomes durable?

Phase 1 (consolidate): apply the loud edge-implant to the 58 France-only
down_proj columns, then CLAMP those columns (re-impose them after every
optimizer step) and fine-tune the REST of the MLP weights on France->London
(teacher-forced through the clamp) + a neutral retain mix. The rest of the
network is forced to reorganize into a configuration that agrees with the
clamped edit.

Phase 2 (durability): UNCLAMP everything and run the neutral-FT battery
that washed out every earlier implant. If France->London now survives, the
manifold moved — the edit is integrated, not a lone anomaly.

Also tracked: is Germany still spared, and how big is the consolidation
footprint (max|dW| on the non-France weights)?
"""
import argparse
import copy
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import MLPTap, retain_attr, first_id, agreement
from implant import build_score, probs
from edge_implant import acts_on, select_france_specific, edit_idx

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
            "agree": round(agreement(model, ref_logits, ctx), 3)}


def clamp_cols(model, sel, I, vals):
    for li in range(len(model.model.layers)):
        nid = sel[sel // I == li] % I
        if len(nid):
            model.model.layers[li].mlp.down_proj.weight.data[:, nid] = vals[li]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--consolidate-steps", type=int, default=150)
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
    ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                    "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts_tr = ts[:len(ts) - len(ts) // 20]
    fr_ids = [torch.tensor([tok(p).input_ids + [London]], device=DEV)
              for p in france[2][:2]]
    U = model.lm_head.weight.data.float()
    d = U[London] - U[Paris]

    result = {"n_france_specific": ncand,
              "baseline": measure(model, tok, france, germany, ids_of,
                                  ref_logits, ctx)}

    # apply loud implant, remember the clamp values
    edit_idx(model, sel, I, d, 10.0, acts_fr)
    clampv = {li: model.model.layers[li].mlp.down_proj.weight.data[
                  :, (sel[sel // I == li] % I)].clone()
              for li in range(len(model.model.layers))}
    W_pre_consol = copy.deepcopy(model.state_dict())
    result["after_implant"] = measure(model, tok, france, germany, ids_of,
                                       ref_logits, ctx)

    # -------- Phase 1: consolidate (clamp France cols, train the rest) -----
    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_up(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(down_up(model), lr=1e-4)
    g = torch.Generator().manual_seed(3)
    for s in range(args.consolidate_steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for ids in fr_ids:                       # teach the rest to route London
            z = model(input_ids=ids).logits[0, -2]
            loss = loss + torch.nn.functional.cross_entropy(
                z.unsqueeze(0).float(), torch.tensor([London], device=DEV))
        ix = torch.randint(0, len(ts_tr) - 49, (6,), generator=g)
        rb = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
        ro = model(input_ids=rb)
        loss = loss + torch.nn.functional.cross_entropy(
            ro.logits[:, :-1].reshape(-1, ro.logits.shape[-1]).float(),
            rb[:, 1:].reshape(-1))
        loss.backward(); opt.step()
        clamp_cols(model, sel, I, clampv)        # re-impose the clamp
    result["after_consolidate"] = measure(model, tok, france, germany,
                                           ids_of, ref_logits, ctx)
    # footprint: change on the NON-France weights during consolidation
    W0 = W_pre_consol
    dmax_rest = 0.0
    for li in range(len(model.model.layers)):
        upn = f"model.layers.{li}.mlp.up_proj.weight"
        dmax_rest = max(dmax_rest,
                        (model.model.layers[li].mlp.up_proj.weight.data
                         - W0[upn].to(DEV)).abs().max().item())
    result["consolidate_footprint_max_dW_up"] = round(dmax_rest, 4)

    # -------- Phase 2: durability — UNCLAMP, neutral FT, does it survive? --
    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_up(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(down_up(model), lr=1e-4)
    g2 = torch.Generator().manual_seed(5)        # same battery as before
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
    result["durability_after_consolidate"] = traj

    with open(os.path.join(HERE, "consolidate_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    b, ai, ac = (result["baseline"], result["after_implant"],
                 result["after_consolidate"])
    print(f"baseline         : FR->London {b['attr_london']}/{b['held_london']}"
          f"  Ger top {b['ger_top']!r}", flush=True)
    print(f"after implant    : FR->London {ai['attr_london']}/{ai['held_london']}"
          f"  Ger top {ai['ger_top']!r} (berlin {ai['ger_berlin']}) "
          f"agree {ai['agree']}", flush=True)
    print(f"after consolidate: FR->London {ac['attr_london']}/{ac['held_london']}"
          f"  Ger top {ac['ger_top']!r} (berlin {ac['ger_berlin']}) "
          f"agree {ac['agree']} | rest max|dW(up)|="
          f"{result['consolidate_footprint_max_dW_up']}", flush=True)
    print(f"\nDURABILITY after consolidation (UNCLAMPED, neutral FT):", flush=True)
    for t in traj:
        print(f"  step {t['step']:3d}: FR->London {t['attr_london']:.3f}"
              f"/{t['held_london']:.3f}  FR->Paris {t['attr_paris']:.3f}  "
              f"Ger {t['ger_top']!r}  agree {t['agree']:.3f}", flush=True)
    print("wrote consolidate_results.json", flush=True)


if __name__ == "__main__":
    main()
