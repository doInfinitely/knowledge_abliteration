"""Shared setup for abliteration experiments: load a Qwen model, snapshot
reference logits, apply the folded transplant, build eval/retain windows,
filter the fact battery to what the model knows."""
import copy
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
UN = os.path.join(os.path.dirname(HERE), "unit-net")
sys.path.insert(0, UN)
sys.path.insert(0, HERE)
from transplant import transplant_folded          # noqa: E402
from abliterate import fact_eval                  # noqa: E402
from facts import FACTS                           # noqa: E402


def load_lean(dev, name, transplant=True, n_retain=64, K=12, seed=0):
    """Single-copy loader for serving/large models: load once, transplant in
    place (no reference copy, no agreement logits). Returns (tok, model,
    rctx). Fits a 7B on one 24GB card where load_transplanted's deepcopy
    would OOM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16).to(dev).eval()
    if transplant:
        transplant_folded(model)
    ids = torch.load(os.path.join(UN, "tinystories_tokens.pt"),
                     weights_only=True).to(dev)
    val = ids[-len(ids) // 20:]
    g = torch.Generator().manual_seed(seed)
    rix = torch.randint(0, len(val) - K - 1, (n_retain,), generator=g)
    rctx = torch.stack([val[i:i + K] for i in rix])
    return tok, model, rctx


def load_transplanted(dev, name="Qwen/Qwen2.5-0.5B", n_agree=256,
                      n_retain=128, K=12, seed=0, transplant=True):
    """Returns (tok, model, ctx, rctx, ref_logits). With transplant=True
    model is the folded transplant and ref_logits are the ORIGINAL model's
    logits (agreement = transplant+ablation divergence). With
    transplant=False model is the stock model and ref_logits are its own
    pre-ablation logits — so agreement measures ablation collateral alone
    (the clean stock-baseline metric)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    ref = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16).to(dev).eval()
    ids = torch.load(os.path.join(UN, "tinystories_tokens.pt"),
                     weights_only=True).to(dev)
    val = ids[-len(ids) // 20:]
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(val) - K - 1, (n_agree,), generator=g)
    ctx = torch.stack([val[i:i + K] for i in ix])
    rix = torch.randint(0, len(val) - K - 1, (n_retain,), generator=g)
    rctx = torch.stack([val[i:i + K] for i in rix])
    with torch.no_grad():
        ref_logits = torch.cat(
            [ref(input_ids=ctx[i:i + 64]).logits[:, -1, :].float()
             for i in range(0, len(ctx), 64)])
    if not transplant:
        return tok, ref, ctx, rctx, ref_logits
    model = copy.deepcopy(ref)
    del ref
    torch.cuda.empty_cache()
    transplant_folded(model)
    return tok, model, ctx, rctx, ref_logits


def known_facts(model, tok, dev):
    """Facts the model answers at top-1 on the first attributed prompt and
    the held-out paraphrase."""
    fe0 = fact_eval(model, tok, FACTS, dev)
    return [f for f in FACTS if fe0[f[0]][0][1] and fe0[f[0]][-1][1]], fe0


def kinship(name, target_name, target_ans, facts=FACTS):
    fa = {n: a for n, a, _ in facts}
    if fa[name] == target_ans:
        return "same-answer"
    if name.endswith("-capital") and target_name.endswith("-capital"):
        return "related"
    return "unrelated"


def surgical_union(model, tok, tap, targets, protect, r_mass, dev,
                   lam=16.0, p_dead=0.02, k_cap=2048):
    """Per-fact adaptive-K neuron selection, unioned. `targets`/`protect`
    are (name, ans, prompts) lists. Returns (bool mask over neurons,
    {name: K*}). Does not mutate the model (ablate/restore internally).
    Requires MLPTap `tap` already attached and abliterate helpers."""
    from abliterate import fact_attr, ablate, restore, fact_eval, first_id
    import torch
    prot = None
    for _, ans, prompts in protect:
        aid = first_id(tok, ans)
        for p in prompts[:2]:
            m = fact_attr(model, tap,
                          torch.tensor([tok(p).input_ids], device=dev),
                          aid).abs()
            prot = m if prot is None else prot + m
    prot = prot / (2 * len(protect))
    H = r_mass.numel()
    union = torch.zeros(H, dtype=torch.bool, device=dev)
    ks = {}
    for name, ans, prompts in targets:
        aid = first_id(tok, ans)
        fm = torch.stack([fact_attr(model, tap,
                         torch.tensor([tok(p).input_ids], device=dev), aid)
                         for p in prompts[:2]]).mean(0)
        score = fm - lam * r_mass - prot
        k = 8
        while True:
            idx = score.flatten().topk(k).indices
            bk = ablate(model, score, k)
            fe = fact_eval(model, tok, [(name, ans, prompts)], dev)
            restore(model, bk)
            dead = (max(x[0] for x in fe[name][:2]) < p_dead
                    and fe[name][-1][0] < p_dead)
            if dead or k >= k_cap:
                break
            k *= 2
        union[idx] = True
        ks[name] = k
    return union, ks


def apply_union(model, union, dev):
    """Zero the down_proj columns of the unioned neurons. Returns backup
    of (layer, col_ids, saved_cols) for restore, and lets you re-zero."""
    import torch
    I = model.model.layers[0].mlp.down_proj.weight.shape[1]
    idx = union.nonzero().flatten()
    backup = []
    for li in range(len(model.model.layers)):
        nid = idx[idx // I == li] % I
        if len(nid):
            W = model.model.layers[li].mlp.down_proj.weight.data
            backup.append((li, nid, W[:, nid].clone()))
            W[:, nid] = 0
    return backup


def rezero_union(model, backup):
    """Re-zero the cut columns (call after an optimizer step to keep the
    cut enforced during fine-tuning)."""
    for li, nid, _ in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = 0


def restore_union(model, backup):
    for li, nid, cols in backup:
        model.model.layers[li].mlp.down_proj.weight.data[:, nid] = cols
