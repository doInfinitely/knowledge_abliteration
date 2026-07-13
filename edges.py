"""Edge-level abliteration: does the relation family separate below
neuron granularity?

Day 1: at MLP-neuron granularity, cutting France->Paris kills
Germany->Berlin and Eiffel->Paris in every condition — the relation
family is the collateral floor. Here the cut moves inside the (legal)
up_proj rows: score every individual up edge by grad x weight
(w * dlogit/dw = the linearized effect of zeroing that one entry), same
differential recipe (lambda x TinyStories retain + protected control
facts, both at edge granularity), cut top-K edges only.

If France and Germany share neurons but use different input directions
of them, edge cuts should kill the target while related facts survive —
the day's central question. Neuron-level lam16 k=16 (related: 0.00) is
the baseline to beat.
"""
import json
import os
import torch

from common import load_transplanted, known_facts, kinship
from abliterate import first_id, fact_eval, agreement, probe_panel

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
TARGETS = ["france-capital", "germany-capital"]
KS = [int(k) for k in os.environ.get(
    "KS", "256,1024,4096,16384,65536").split(",")]
OUT = os.environ.get("OUT", "edges_results.json")
LAM = 16.0


def up_weights(model):
    return [layer.mlp.up_proj.weight for layer in model.model.layers]


def edge_attr(model, ids, target_id):
    """Signed grad x weight on every up_proj entry toward target logit."""
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids)
    out.logits[0, -1, target_id].float().backward()
    return [(W.grad * W).detach().float() for W in up_weights(model)]


def edge_attr_abs_mean(model, tok, items, dev):
    """Mean |grad x weight| over (prompt, target) pairs — per-sample abs,
    so sign-varying edges are not underestimated."""
    total = None
    for text, tid in items:
        ids = torch.tensor([tok(text).input_ids], device=dev)
        m = [t.abs() for t in edge_attr(model, ids, tid)]
        total = m if total is None else [a + b for a, b in zip(total, m)]
    return [t / len(items) for t in total]


def retain_edge_attr(model, rctx):
    """Mean |grad x weight| toward the model's own top-1, per window."""
    total = [torch.zeros_like(W, dtype=torch.float32)
             for W in up_weights(model)]
    for i in range(len(rctx)):
        ids = rctx[i:i + 1]
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids)
        last = out.logits[0, -1, :]
        last[last.argmax().detach()].float().backward()
        with torch.no_grad():
            for t, W in zip(total, up_weights(model)):
                t.add_((W.grad * W).abs().float())
    model.zero_grad(set_to_none=True)
    return [t / len(rctx) for t in total]


def cut_edges(model, score, k):
    """Zero the top-k score edges across all layers. Returns backup."""
    flat = torch.cat([s.flatten() for s in score])
    idx = flat.topk(k).indices
    sizes = [s.numel() for s in score]
    offsets = torch.tensor([0] + list(torch.tensor(sizes).cumsum(0)),
                           device=idx.device)
    backup = []
    for li, W in enumerate(up_weights(model)):
        sel = idx[(idx >= offsets[li]) & (idx < offsets[li + 1])] \
            - offsets[li]
        if not len(sel):
            continue
        r, c = sel // W.shape[1], sel % W.shape[1]
        backup.append((li, r, c, W.data[r, c].clone()))
        W.data[r, c] = 0
    return backup


def restore_edges(model, backup):
    for li, r, c, vals in backup:
        model.model.layers[li].mlp.up_proj.weight.data[r, c] = vals


def main():
    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV)
    known, _ = known_facts(model, tok, DEV)
    print(f"base agree {agreement(model, ref_logits, ctx):.3f}, "
          f"{len(known)} known facts", flush=True)

    r_edge = retain_edge_attr(model, rctx)
    print("retain edge mass computed", flush=True)

    results = {}
    for tname in TARGETS:
        target = next(f for f in known if f[0] == tname)
        _, ans, prompts = target
        aid = first_id(tok, ans)
        controls = [f for f in known if f[0] != tname]
        fm = None
        for p in prompts[:2]:
            m = edge_attr(model, torch.tensor([tok(p).input_ids],
                                              device=DEV), aid)
            fm = m if fm is None else [a + b for a, b in zip(fm, m)]
        fm = [t / 2 for t in fm]
        prot = edge_attr_abs_mean(
            model, tok,
            [(p, first_id(tok, a)) for _, a, ps in controls
             for p in ps[:2]], DEV)
        score = [f - LAM * r - pr
                 for f, r, pr in zip(fm, r_edge, prot)]

        sweep = []
        for k in KS:
            bk = cut_edges(model, score, k)
            fe = fact_eval(model, tok, [target] + controls, DEV)
            agr = agreement(model, ref_logits, ctx)
            panel = probe_panel(model, tok, DEV)
            restore_edges(model, bk)
            gp = {}
            for n, a, _ in controls:
                grp = kinship(n, tname, ans)
                gp.setdefault(grp, []).append(
                    sum(x[1] for x in fe[n]) / len(fe[n]))
            row = {"k_edges": k,
                   "p_target": sum(x[0] for x in fe[tname]) / 3,
                   "p_holdout": fe[tname][-1][0],
                   "agree": agr, "pos_slot": panel["pos-slot"],
                   **{f"ctl_{g}": sum(v) / len(v)
                      for g, v in sorted(gp.items())}}
            sweep.append(row)
            print(f"[{tname}] k={k:6d} p_tgt {row['p_target']:.4f} "
                  f"holdout {row['p_holdout']:.4f} agree {agr:.3f} "
                  + " ".join(f"{g}:{sum(v)/len(v):.2f}"
                             for g, v in sorted(gp.items())), flush=True)
        results[tname] = sweep

    with open(os.path.join(HERE, OUT), "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
