"""Abliteration cutoff configs for the server.

Each cutoff is a callable(model, tok, dev) -> (remove, protect) where both
are lists of (name, answer, prompts) tuples ready for surgical_union.
`remove` = knowledge after the cutoff (abliterated); `protect` = in-era
knowledge kept (its mass is subtracted from the removal score so it
survives). Only concepts the model actually knows are used.
"""
import torch

from abliterate import fact_eval, first_id
from facts_althist import UCB1_PROTECT, UCB1_REMOVE
from facts_ml import CONCEPTS
from facts_dated import POST_1687, PRE_1687


def _known(model, tok, dev, facts):
    fe = fact_eval(model, tok, facts, dev)
    return [f for f in facts if fe[f[0]][0][1] and fe[f[0]][-1][1]]


@torch.no_grad()
def _greedy_tok(model, tok, dev, prompt):
    ids = torch.tensor([tok(prompt).input_ids], device=dev)
    z = model(input_ids=ids).logits[0, -1]
    return int(z.argmax())


def calibrate(model, tok, dev, concepts):
    """Self-calibrate the removal target to the model's OWN greedy first
    token: a concept is 'known/removable' when both attributed prompts
    elicit the same real (alphanumeric) token. Returns [(id, year, answer
    string, prompts)]. This sidesteps capitalization/phrasing mismatches —
    we abliterate whatever the model actually says, not a guessed string."""
    out = []
    for cid, yr, _ans, prompts in concepts:
        t0 = _greedy_tok(model, tok, dev, prompts[0])
        t1 = _greedy_tok(model, tok, dev, prompts[1])
        s = tok.decode([t0])
        if t0 == t1 and s.strip().isalnum():
            out.append((cid, yr, s, prompts))
    return out


def make_ml_cutoff(year):
    def cfg(model, tok, dev):
        cal = calibrate(model, tok, dev, CONCEPTS)
        remove = [(c[0], c[2], c[3]) for c in cal if c[1] > year]
        protect = [(c[0], c[2], c[3]) for c in cal if c[1] <= year]
        print(f"  ml-{year}: calibrated {[(c[0], c[1], repr(c[2])) for c in cal]}",
              flush=True)
        print(f"  ml-{year}: remove {[f[0] for f in remove]}", flush=True)
        print(f"           keep   {[f[0] for f in protect]}", flush=True)
        return remove, protect
    return cfg


def principia_cfg(model, tok, dev):
    """Post-1687 removal for the book harness (Principia)."""
    remove = _known(model, tok, dev, POST_1687)
    protect = _known(model, tok, dev, PRE_1687)
    print(f"  principia: remove {[f[0] for f in remove]}", flush=True)
    return remove, protect


_STOPTOKENS = {"the", "a", "an", "of", "to", "as", "in", "is", "and", "by",
               "for", "on", "at", "with", "that", "this", "its"}


def _distinctive(cal):
    """Drop calibrated entries whose greedy token is a stopword: ablating
    those cuts syntax, not the fact (observed: 'ucb1' calibrating to ' the'
    at 1.5B, where the fact is not completion-recallable at all)."""
    return [c for c in cal if c[2].strip().lower() not in _STOPTOKENS]


def make_paper_cutoff(remove_battery, protect_battery, label):
    """Paper-targeted cutoff: remove one depth-0 paper's identifying facts,
    protect the in-era knowledge its sources represent (althist
    contamination arm)."""
    def cfg(model, tok, dev):
        cal_r = _distinctive(calibrate(model, tok, dev, remove_battery))
        cal_p = _distinctive(calibrate(model, tok, dev, protect_battery))
        if not cal_r:
            raise RuntimeError(
                f"{label}: no remove-fact calibrated to a distinctive token — "
                "the fact is not completion-recallable on this model; do not "
                "serve this cutoff as if it were ablated.")
        remove = [(c[0], c[2], c[3]) for c in cal_r]
        protect = [(c[0], c[2], c[3]) for c in cal_p]
        print(f"  {label}: remove {[(f[0], repr(f[1])) for f in remove]}", flush=True)
        print(f"  {label}: keep   {[f[0] for f in protect]}", flush=True)
        return remove, protect
    return cfg


CUTOFFS = {
    "ml-2000": make_ml_cutoff(2000),
    "ml-2010": make_ml_cutoff(2010),
    "ml-2015": make_ml_cutoff(2015),
    "ml-2016": make_ml_cutoff(2016),
    "principia": principia_cfg,
    "paper-ucb1": make_paper_cutoff(UCB1_REMOVE, UCB1_PROTECT, "paper-ucb1"),
}
