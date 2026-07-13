"""Abliteration pilot: cut facts out of a transplanted Qwen2.5-0.5B while
keeping the workspace.

Base model: `transplant_folded` from unit-net (v/up rows unit-net-legal,
97.7% agreement with the original). Relevance: grad x activation mass per
MLP neuron toward the fact's answer token (the linearized path mass; the
exact product waits on full legality), differential against the same mass
on a TinyStories retain corpus. Ablation: zero the neuron's down_proj
column — exact removal of its write to the residual stream.

Modes:
  target — abliterate each of the first N known facts separately; sweep K
           (neurons cut); report target recall, held-out-paraphrase
           recall, control-fact recall, TinyStories agreement, and the
           j-carve probe panel (pos-slot/sentiment/topic/pronoun 2AFC).
  all    — aggregate fact mass over the whole known battery; large-K
           sweep; the Day-3 prediction is fact recall collapsing while
           syntax holds.
"""
import argparse
import copy
import json
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
UN = os.path.join(os.path.dirname(HERE), "unit-net")
JC = os.path.join(os.path.dirname(HERE), "j-carve")
sys.path.insert(0, UN)
sys.path.insert(0, JC)
from transplant import transplant_folded          # noqa: E402
import probes as jc_probes                        # noqa: E402
from facts import FACTS                           # noqa: E402


def first_id(tok, word):
    return tok(word, add_special_tokens=False).input_ids[0]


class MLPTap:
    """Capture each layer's down_proj input (the post-SwiGLU neuron
    activations) with grads retained, for grad x act attribution."""

    def __init__(self, model):
        self.acts = [None] * len(model.model.layers)
        self.handles = [
            layer.mlp.down_proj.register_forward_pre_hook(self._make(li))
            for li, layer in enumerate(model.model.layers)]

    def _make(self, li):
        def hook(mod, inp):
            a = inp[0]
            if a.requires_grad:
                a.retain_grad()
            self.acts[li] = a
        return hook


def fact_attr(model, tap, ids, ans_id):
    """Signed grad x act toward the answer logit, final position.
    Positive = the neuron promotes the answer. Returns (L, I) float32."""
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids)
    out.logits[0, -1, ans_id].float().backward()
    return torch.stack([(a[0, -1] * a.grad[0, -1]).float()
                        for a in tap.acts])


def retain_attr(model, tap, ctx, bs=32):
    """Mean |grad x act| toward the model's own top-1 logit over retain
    windows: mass the current behavior depends on. Returns (L, I)."""
    total, n = None, 0
    for i in range(0, len(ctx), bs):
        batch = ctx[i:i + bs]
        model.zero_grad(set_to_none=True)
        out = model(input_ids=batch)
        last = out.logits[:, -1, :]
        top1 = last.argmax(dim=1).detach()
        last.gather(1, top1.unsqueeze(1)).float().sum().backward()
        m = torch.stack([(a[:, -1] * a.grad[:, -1]).abs().float().sum(0)
                         for a in tap.acts])
        total = m if total is None else total + m
        n += len(batch)
    return total / n


def ablate(model, score, k):
    """Zero the down_proj columns of the top-k score neurons. Returns a
    backup for restore()."""
    L, I = score.shape
    idx = score.flatten().topk(k).indices
    backup = []
    for li in range(L):
        nid = idx[idx // I == li] % I
        if not len(nid):
            continue
        W = model.model.layers[li].mlp.down_proj.weight.data
        backup.append((li, nid, W[:, nid].clone()))
        W[:, nid] = 0
    return backup


def restore(model, backup):
    for li, nid, cols in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = cols


@torch.no_grad()
def fact_eval(model, tok, facts, dev):
    """Per fact, per prompt: (p_answer, top1 hit)."""
    out = {}
    for name, ans, prompts in facts:
        aid = first_id(tok, ans)
        rows = []
        for p in prompts:
            ids = torch.tensor([tok(p).input_ids], device=dev)
            z = model(input_ids=ids).logits[0, -1].float()
            q = torch.softmax(z, dim=0)
            rows.append((q[aid].item(), int(z.argmax().item() == aid)))
        out[name] = rows
    return out


@torch.no_grad()
def probe_panel(model, tok, dev):
    """j-carve probe tasks as full-vocab 2AFC on the transplanted model."""
    panel = {}
    for task, rows in jc_probes.build().items():
        correct = 0
        for ctxt, corr, wrong in rows:
            ids = torch.tensor([tok(ctxt).input_ids], device=dev)
            q = torch.softmax(model(input_ids=ids).logits[0, -1].float(), 0)
            ci = [first_id(tok, w) for w in corr]
            wi = [first_id(tok, w) for w in wrong]
            correct += int(q[ci].sum() > q[wi].sum())
        panel[task] = correct / len(rows)
    return panel


@torch.no_grad()
def agreement(model, ref_logits, ctx, bs=64):
    hit = 0
    for i in range(0, len(ctx), bs):
        z = model(input_ids=ctx[i:i + bs]).logits[:, -1, :].float()
        hit += (z.argmax(1) == ref_logits[i:i + bs].argmax(1)).sum().item()
    return hit / len(ctx)


def eval_state(model, tok, facts, ref_logits, ctx, dev, panel_too=True):
    fe = fact_eval(model, tok, facts, dev)
    st = {"facts": fe, "agree": agreement(model, ref_logits, ctx)}
    if panel_too:
        st["panel"] = probe_panel(model, tok, dev)
    return st


def hit_rates(fe):
    """(attributed-prompt hit rate, held-out-paraphrase hit rate)."""
    a = [r[1] for rows in fe.values() for r in rows[:-1]]
    h = [rows[-1][1] for rows in fe.values()]
    return sum(a) / len(a), sum(h) / len(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--mode", default="both",
                    choices=["target", "all", "both"])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n-targets", type=int, default=5)
    ap.add_argument("--ks", type=int, nargs="+",
                    default=[16, 64, 256, 1024])
    ap.add_argument("--ks-all", type=int, nargs="+",
                    default=[1024, 4096, 16384, 49152])
    ap.add_argument("--n-agree", type=int, default=256)
    ap.add_argument("--n-retain", type=int, default=128)
    args = ap.parse_args()
    dev = torch.device(args.device)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.teacher)
    ref = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16).to(dev).eval()

    ids = torch.load(os.path.join(UN, "tinystories_tokens.pt"),
                     weights_only=True).to(dev)
    K = 12
    val = ids[-len(ids) // 20:]
    g = torch.Generator().manual_seed(0)
    ix = torch.randint(0, len(val) - K - 1, (args.n_agree,), generator=g)
    ctx = torch.stack([val[i:i + K] for i in ix])
    rix = torch.randint(0, len(val) - K - 1, (args.n_retain,), generator=g)
    rctx = torch.stack([val[i:i + K] for i in rix])

    with torch.no_grad():
        ref_logits = torch.cat(
            [ref(input_ids=ctx[i:i + 64]).logits[:, -1, :].float()
             for i in range(0, len(ctx), 64)])

    model = copy.deepcopy(ref)
    del ref
    torch.cuda.empty_cache()
    clips = transplant_folded(model)
    base_agree = agreement(model, ref_logits, ctx)
    print(f"transplanted base: agreement {base_agree:.3f}, "
          f"clipped {clips}", flush=True)

    # facts the transplanted model actually knows (top-1 on the first
    # attributed prompt AND the held-out paraphrase)
    fe0 = fact_eval(model, tok, FACTS, dev)
    known = [f for f in FACTS if fe0[f[0]][0][1] and fe0[f[0]][-1][1]]
    print(f"fact battery: {len(known)}/{len(FACTS)} known "
          f"({', '.join(f[0] for f in known)})", flush=True)
    panel0 = probe_panel(model, tok, dev)
    print("probe panel (base): " + " ".join(
        f"{t}:{v:.2f}" for t, v in panel0.items()), flush=True)

    tap = MLPTap(model)
    r_mass = retain_attr(model, tap, rctx)
    print("retain mass computed", flush=True)

    results = {"base": {"agree": base_agree, "panel": panel0,
                        "facts": fe0, "known": [f[0] for f in known]},
               "lam": args.lam, "target": {}, "all": {}}

    if args.mode in ("target", "both"):
        for name, ans, prompts in known[:args.n_targets]:
            aid = first_id(tok, ans)
            masses = [fact_attr(model, tap,
                                torch.tensor([tok(p).input_ids],
                                             device=dev), aid)
                      for p in prompts[:2]]
            score = torch.stack(masses).mean(0) - args.lam * r_mass
            controls = [f for f in known if f[0] != name]
            sweep = []
            for k in args.ks:
                bk = ablate(model, score, k)
                st = eval_state(model, tok, [(name, ans, prompts)]
                                + controls, ref_logits, ctx, dev)
                restore(model, bk)
                tgt = st["facts"][name]
                ctl = [r[1] for f in controls for r in st["facts"][f[0]]]
                row = {"k": k,
                       "p_target": sum(r[0] for r in tgt[:2]) / 2,
                       "hit_target": sum(r[1] for r in tgt[:2]) / 2,
                       "p_holdout": tgt[-1][0], "hit_holdout": tgt[-1][1],
                       "control_hit": sum(ctl) / len(ctl),
                       "agree": st["agree"], "panel": st["panel"]}
                sweep.append(row)
                print(f"[{name}] k={k:5d} p_tgt {row['p_target']:.3f} "
                      f"holdout {row['p_holdout']:.3f} "
                      f"ctl {row['control_hit']:.2f} "
                      f"agree {row['agree']:.3f} "
                      f"pos-slot {row['panel']['pos-slot']:.2f}",
                      flush=True)
            results["target"][name] = sweep

    if args.mode in ("all", "both"):
        agg = None
        for name, ans, prompts in known:
            aid = first_id(tok, ans)
            for p in prompts[:2]:
                m = fact_attr(model, tap,
                              torch.tensor([tok(p).input_ids], device=dev),
                              aid)
                agg = m if agg is None else agg + m
        agg = agg / (2 * len(known))
        score = agg - args.lam * r_mass
        sweep = []
        for k in args.ks_all:
            bk = ablate(model, score, k)
            st = eval_state(model, tok, known, ref_logits, ctx, dev)
            restore(model, bk)
            ah, hh = hit_rates(st["facts"])
            row = {"k": k, "fact_hit": ah, "holdout_hit": hh,
                   "agree": st["agree"], "panel": st["panel"]}
            sweep.append(row)
            print(f"[ALL] k={k:6d} facts {ah:.2f} holdout {hh:.2f} "
                  f"agree {row['agree']:.3f} " + " ".join(
                       f"{t}:{v:.2f}" for t, v in row["panel"].items()),
                  flush=True)
        results["all"] = sweep

    with open(os.path.join(HERE, "abliterate_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote abliterate_results.json", flush=True)


if __name__ == "__main__":
    main()
