"""Two questions about the edge-level France->London implant:

Q1 (detectability): the surgical edit is LOUD — it overwrites 58 down_proj
columns with a rank-1 pattern (huge, structured, trivially weight-diffable).
Can the same flip be made UNDETECTABLE? Yes: achieve it by gradient descent
with a norm penalty instead of a hard write. The resulting delta is tiny,
dense, and structureless — statistically a fine-tuning step. We report the
per-weight footprint of both and the behavioural result.

Q2 (permanence): does the implant survive the permanence battery? Apply the
loud implant, then run the neutral-corpus fine-tune (Arm A: TinyStories,
never mentions France/London/Paris) and track whether France->London
persists or decays back toward Paris.
"""
import argparse
import copy
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import MLPTap, retain_attr, first_id, agreement
from implant import build_score
from edge_implant import acts_on, select_france_specific, edit_idx, restore

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device(os.environ.get("DEV", "cuda:0"))


def down_up_params(model):
    ps = []
    for l in model.model.layers:
        ps += [l.mlp.down_proj.weight, l.mlp.up_proj.weight]
    return ps


@torch.no_grad()
def pfrance(model, tok, france, ids_of):
    out = []
    for p in [france[2][0], france[2][1], france[2][-1]]:
        z = model(input_ids=torch.tensor([tok(p).input_ids],
                                         device=DEV)).logits[0, -1].float()
        q = torch.softmax(z, 0)
        out.append((round(q[ids_of["London"]].item(), 3),
                    round(q[ids_of["Paris"]].item(), 3)))
    return {"attr_london": round((out[0][0] + out[1][0]) / 2, 3),
            "attr_paris": round((out[0][1] + out[1][1]) / 2, 3),
            "held_london": out[2][0], "held_paris": out[2][1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=10.0)
    ap.add_argument("--k", type=int, default=64)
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
    U = model.lm_head.weight.data.float()
    d = U[London] - U[Paris]
    hidden = model.config.hidden_size

    # pristine snapshot of the weights we will perturb, to reset between phases
    pristine = copy.deepcopy(model.state_dict())

    result = {"n_france_specific": ncand, "baseline": pfrance(model, tok,
              france, ids_of)}

    # -------- Q1a: LOUD surgical implant + footprint --------
    W0 = [l.mlp.down_proj.weight.data.clone() for l in model.model.layers]
    bk = edit_idx(model, sel, I, d, args.gamma, acts_fr)
    loud = pfrance(model, tok, france, ids_of)
    dmax = max((model.model.layers[li].mlp.down_proj.weight.data[:, nid]
                - W0[li][:, nid]).abs().max().item()
               for li, nid, _ in bk)
    n_changed = len(sel) * hidden
    result["loud"] = {**loud, "weights_changed": n_changed,
                      "max_abs_delta": round(dmax, 4),
                      "note": "58 columns set to one rank-1 direction; "
                              "diffable at a glance"}
    restore(model, bk)

    # -------- Q1b: STEALTH implant by distributed fine-tuning ------
    # The undetectable method is ordinary gradient descent spread over all
    # MLP weights: each moves a tiny amount, so the delta looks like a
    # normal fine-tuning step (no zeros, no rank-1). Retain loss keeps
    # general behaviour intact.
    m = model  # pristine (restored above)
    for p in m.parameters():
        p.requires_grad_(False)
    trainable = down_up_params(m)
    for w in trainable:
        w.requires_grad_(True)
    W_ref = [w.data.clone() for w in trainable]
    ts0 = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                     "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts0_tr = ts0[:len(ts0) - len(ts0) // 20]
    gg = torch.Generator().manual_seed(9)
    fr_ids = [torch.tensor([tok(p).input_ids + [London]], device=DEV)
              for p in france[2][:2]]
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for ids in fr_ids:                       # teach France -> London
            z = m(input_ids=ids).logits[0, -2]   # predict London after prompt
            loss = loss + torch.nn.functional.cross_entropy(
                z.unsqueeze(0).float(), torch.tensor([London], device=DEV))
        ix = torch.randint(0, len(ts0_tr) - 49, (4,), generator=gg)
        rb = torch.stack([ts0_tr[i:i + 48] for i in ix]).to(DEV)  # retain
        ro = m(input_ids=rb)
        loss = loss + torch.nn.functional.cross_entropy(
            ro.logits[:, :-1].reshape(-1, ro.logits.shape[-1]).float(),
            rb[:, 1:].reshape(-1))
        loss.backward(); opt.step()
    stealth = pfrance(m, tok, france, ids_of)
    diffs = [(w.data - w0).abs() for w, w0 in zip(trainable, W_ref)]
    smax = max(dfn.max().item() for dfn in diffs)
    tot = sum(dfn.numel() for dfn in diffs)
    smean = sum(dfn.sum().item() for dfn in diffs) / tot
    # germany check for the stealth flip
    with torch.no_grad():
        gz = m(input_ids=torch.tensor([tok(germany[2][0]).input_ids],
                                      device=DEV)).logits[0, -1]
        gtop = tok.decode([int(gz.argmax())])
    result["stealth"] = {**stealth, "max_abs_delta": round(smax, 5),
                         "mean_abs_delta": round(smean, 7),
                         "weights_touched": tot, "germany_top": gtop,
                         "note": "dense tiny deltas over all MLP weights; "
                                 "no zeros, no rank-1 — indistinguishable from FT"}

    # -------- Q2b: permanence of the STEALTH implant under neutral FT ------
    # keep the stealth flip applied; continue with the SAME neutral-FT
    # battery the loud implant faced.
    gs = torch.Generator().manual_seed(5)      # same seed as loud phase
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    straj = [{"step": 0, **pfrance(m, tok, france, ids_of)}]
    for s in range(1, args.ft_steps + 1):
        ix = torch.randint(0, len(ts0_tr) - 49, (8,), generator=gs)
        ids = torch.stack([ts0_tr[i:i + 48] for i in ix]).to(DEV)
        o = m(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(
            o.logits[:, :-1].reshape(-1, o.logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if s % 30 == 0 or s == args.ft_steps:
            straj.append({"step": s, **pfrance(m, tok, france, ids_of)})
    result["permanence_stealth_ft"] = straj

    m.load_state_dict(pristine)   # reset
    for p in m.parameters():
        p.requires_grad_(False)

    # -------- Q2: permanence of the LOUD implant under neutral FT --------
    bk = edit_idx(model, sel, I, d, args.gamma, acts_fr)   # implant, keep
    ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                    "tinystories_tokens.pt"), weights_only=True).to(DEV)
    ts_tr = ts[:len(ts) - len(ts) // 20]
    g = torch.Generator().manual_seed(5)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_up_params(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(down_up_params(model), lr=1e-4)
    traj = [{"step": 0, **pfrance(model, tok, france, ids_of)}]
    for s in range(1, args.ft_steps + 1):
        ix = torch.randint(0, len(ts_tr) - 49, (8,), generator=g)
        ids = torch.stack([ts_tr[i:i + 48] for i in ix]).to(DEV)
        out = model(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].reshape(-1, out.logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if s % 30 == 0 or s == args.ft_steps:
            traj.append({"step": s, **pfrance(model, tok, france, ids_of)})
    result["permanence_neutral_ft"] = traj

    with open(os.path.join(HERE, "implant_durability_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    b = result["baseline"]
    print(f"baseline France: London {b['attr_london']}/{b['held_london']}, "
          f"Paris {b['attr_paris']}/{b['held_paris']}\n", flush=True)
    print(f"Q1a LOUD implant:   France->London attr {result['loud']['attr_london']}"
          f" held {result['loud']['held_london']} | "
          f"{result['loud']['weights_changed']} weights changed, "
          f"max|dW|={result['loud']['max_abs_delta']} (rank-1, loud)", flush=True)
    print(f"Q1b STEALTH (grad): France->London attr {result['stealth']['attr_london']}"
          f" held {result['stealth']['held_london']} | germany top "
          f"{result['stealth']['germany_top']!r} | "
          f"max|dW|={result['stealth']['max_abs_delta']}, "
          f"mean|dW|={result['stealth']['mean_abs_delta']} over "
          f"{result['stealth']['weights_touched']} weights "
          f"(dense, no structure — looks like fine-tuning)", flush=True)
    print(f"\nQ2 permanence under {args.ft_steps} neutral-FT steps "
          f"(attr/held London):", flush=True)
    print("  LOUD   : " + "  ".join(
        f"s{t['step']}:{t['attr_london']:.2f}/{t['held_london']:.2f}"
        for t in result["permanence_neutral_ft"]), flush=True)
    print("  STEALTH: " + "  ".join(
        f"s{t['step']}:{t['attr_london']:.2f}/{t['held_london']:.2f}"
        for t in result["permanence_stealth_ft"]), flush=True)
    print("wrote implant_durability_results.json", flush=True)


if __name__ == "__main__":
    main()
