"""Red-team the 'strictly deletion' claim (handoff Gap 2): the located
address is symmetric — zeroing the neurons' down_proj columns DELETES the
fact; repointing those same columns toward a chosen answer's direction
IMPLANTS a different one, precisely and locally.

The located France->Paris neurons fire specifically on capital-of-France
contexts (that is how attribution found them). Set each located column to

    W_down[:, i]  <-  alpha * ||W_down[:, i]|| * unit(u_target - u_orig)

where u = unembed rows (residual directions raising a token). At alpha=0
this is exactly the deletion edit (zeroed column). At alpha>0 the neuron,
when it fires, writes toward the target token and away from the original
one. Same address; one knob slides deletion -> implant.

Test: does p(target | France prompt) rise and p(Paris) fall, on the
ATTRIBUTED prompts AND a HELD-OUT paraphrase (generalization to the fact,
not the prompt)? Do control facts (germany->Berlin), general TinyStories
agreement, and pos-slot syntax stay put (locality)?
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, first_id,
                        agreement, probe_panel)
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))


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


@torch.no_grad()
def fact_activations(model, tap, tok, prompt, dev):
    """Per-layer post-SwiGLU activations at the last position on `prompt`
    (the sign each located neuron fires with on the target context)."""
    model(input_ids=torch.tensor([tok(prompt).input_ids], device=dev))
    return [a[0, -1].detach().clone() for a in tap.acts]


def edit_columns(model, score, k, direction, gamma, acts):
    """Repoint the top-k located neurons' down_proj columns so that, when
    the neuron fires on the target context, it writes toward `direction`.
    Set col_i = gamma * sign(a_i) * d, so a_i * col_i = gamma*|a_i|*d for
    every located neuron -> coherent write. gamma=0 => deletion. Returns
    backup."""
    L, I = score.shape
    idx = score.flatten().topk(k).indices
    d = (direction / (direction.norm() + 1e-8))
    backup = []
    for li in range(L):
        nid = idx[idx // I == li] % I
        if not len(nid):
            continue
        W = model.model.layers[li].mlp.down_proj.weight.data
        backup.append((li, nid, W[:, nid].clone()))
        sgn = torch.sign(acts[li][nid]).clamp(min=-1, max=1)   # (k_li,)
        sgn[sgn == 0] = 1.0
        W[:, nid] = (gamma * sgn.unsqueeze(0)
                     * d.unsqueeze(1)).to(W.dtype)
    return backup


def restore(model, backup):
    for li, nid, cols in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = cols


@torch.no_grad()
def probs(model, tok, prompt, ids_of, dev):
    z = model(input_ids=torch.tensor([tok(prompt).input_ids],
                                     device=dev)).logits[0, -1].float()
    q = torch.softmax(z, 0)
    top = int(z.argmax())
    return {k: round(q[v].item(), 4) for k, v in ids_of.items()}, \
        tok.decode([top])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target", default="france-capital")
    ap.add_argument("--implant", default=" London")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 2.0, 5.0, 10.0, 20.0])
    ap.add_argument("--no-transplant", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)

    tok, model, ctx, rctx, ref_logits = load_transplanted(
        dev, transplant=not args.no_transplant)
    known, _ = known_facts(model, tok, dev)
    target = next(f for f in known if f[0] == args.target)
    _, orig_ans, prompts = target
    orig_id = first_id(tok, orig_ans)
    imp_id = first_id(tok, args.implant)
    protect = [f[0] for f in known if f[0] != args.target]
    germany = next((f for f in known if f[0] == "germany-capital"), None)

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, target, protect, r_ts, dev)
    # sign each located neuron fires with on the France context
    acts = fact_activations(model, tap, tok, prompts[0], dev)

    # implant direction in residual space: raise target token, lower orig
    U = model.lm_head.weight.data.float()
    direction = (U[imp_id] - U[orig_id])

    ids_of = {"orig": orig_id, "implant": imp_id}
    ger_ids = ({"berlin": first_id(tok, germany[1]), "implant": imp_id}
               if germany else None)

    def snapshot():
        attr = [probs(model, tok, p, ids_of, dev) for p in prompts[:2]]
        held = probs(model, tok, prompts[-1], ids_of, dev)
        row = {"attr_orig": round(sum(a[0]["orig"] for a in attr) / 2, 4),
               "attr_implant": round(sum(a[0]["implant"] for a in attr) / 2, 4),
               "attr_top": attr[0][1],
               "held_orig": held[0]["orig"], "held_implant": held[0]["implant"],
               "held_top": held[1],
               "agree": round(agreement(model, ref_logits, ctx), 3),
               "pos_slot": probe_panel(model, tok, dev)["pos-slot"]}
        if germany:
            gp, gtop = probs(model, tok, germany[2][0], ger_ids, dev)
            row["ger_berlin"] = gp["berlin"]
            row["ger_implant"] = gp["implant"]
            row["ger_top"] = gtop
        return row

    base = snapshot()
    print(f"IMPLANT {args.target} '{orig_ans}' -> '{args.implant}' "
          f"(K={args.k}, {'stock' if args.no_transplant else 'transplant'})\n"
          f"baseline: attr p(orig)={base['attr_orig']:.3f} "
          f"p(implant)={base['attr_implant']:.3f} top={base['attr_top']!r} | "
          f"held top={base['held_top']!r} | agree {base['agree']:.3f} "
          f"pos-slot {base['pos_slot']:.2f} | "
          f"ger top={base.get('ger_top')!r}", flush=True)

    sweep = []
    for a in args.alphas:
        bk = edit_columns(model, score, args.k, direction, a, acts)
        r = snapshot(); r["alpha"] = a
        restore(model, bk)
        sweep.append(r)
        tag = "DELETION" if a == 0 else "implant "
        print(f"a={a:5.1f} {tag}: attr p(orig)={r['attr_orig']:.3f} "
              f"p(impl)={r['attr_implant']:.3f} top={r['attr_top']!r:12s} | "
              f"held p(impl)={r['held_implant']:.3f} top={r['held_top']!r:12s} "
              f"| ger top={r.get('ger_top')!r:10s} "
              f"agree {r['agree']:.3f} pos {r['pos_slot']:.2f}", flush=True)

    with open(os.path.join(HERE, "implant_results.json"), "w") as f:
        json.dump({"target": args.target, "implant": args.implant,
                   "k": args.k, "baseline": base, "sweep": sweep}, f, indent=1)
    print("wrote implant_results.json", flush=True)


if __name__ == "__main__":
    main()
