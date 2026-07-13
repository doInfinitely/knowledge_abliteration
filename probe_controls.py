"""Controls for the linear-probe result (per web-claude review): decide
whether the late-layer negative swing is a real anti-Paris representation
or a linear probe extrapolating off-distribution, and — independently —
make the strongest removal claim by refitting the probe inside the
abliterated model's own geometry.

Primary metric is COSINE similarity (norm-invariant): zeroing down_proj
columns changes the residual norm, so raw projection can swing on
magnitude alone. Cosine factors that out.

At the peak layer we report, for the target (France→Paris), before vs
after abliteration:
  1. cos with the Paris direction (intact-fit)  — the main measurement
  2. cos with an unrelated-fact direction (Berlin)  — control
  3. cos with a random direction                    — control
  4. cos with the Paris direction REFIT on the abliterated model's own
     activations (home-field advantage) — cleanest removal claim
Pos/neg anchors give the decodable range on each direction.
"""
import argparse
import json
import os
import torch

from common import load_transplanted, known_facts
from abliterate import (MLPTap, fact_attr, retain_attr, ablate, restore,
                        first_id)
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def resid(model, tok, prompt, dev):
    ids = torch.tensor([tok(prompt).input_ids], device=dev)
    out = model(input_ids=ids, output_hidden_states=True)
    return [h[0, -1].float() for h in out.hidden_states]


def mean_resid(model, tok, facts, dev):
    acc, n = None, 0
    for _, _, prompts in facts:
        for p in prompts:
            rs = resid(model, tok, p, dev)
            acc = rs if acc is None else [a + b for a, b in zip(acc, rs)]
            n += 1
    return [a / n for a in acc]


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--no-transplant", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)
    L = args.layer

    tok, model, ctx, rctx, ref_logits = load_transplanted(
        dev, transplant=not args.no_transplant)
    known, _ = known_facts(model, tok, dev)
    france = next(f for f in known if f[0] == "france-capital")
    pos = [f for f in known if f[1] == " Paris"]            # france, eiffel
    neg = [f for f in known if f[1] != " Paris"]
    germany = next((f for f in known if f[0] == "germany-capital"), None)
    protect = [f[0] for f in known if f[0] != "france-capital"]

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    score = build_score(model, tok, tap, france, protect, r_ts, dev)

    # INTACT directions + anchors at layer L
    mpos_i = mean_resid(model, tok, pos, dev)[L]
    mneg_i = mean_resid(model, tok, neg, dev)[L]
    paris_dir = (mpos_i - mneg_i)
    if germany:
        mger_i = mean_resid(model, tok, [germany], dev)[L]
        negG = [f for f in neg if f[0] != "germany-capital"]
        berlin_dir = mger_i - mean_resid(model, tok, negG, dev)[L]
    g = torch.Generator(device="cpu").manual_seed(0)
    rand_dir = torch.randn(paris_dir.shape, generator=g).to(dev).float()

    france_i = resid(model, tok, france[2][0], dev)[L]

    # ABLITERATED
    bk = ablate(model, score, args.k)
    france_a = resid(model, tok, france[2][0], dev)[L]
    mpos_a = mean_resid(model, tok, pos, dev)[L]      # for home-field refit
    mneg_a = mean_resid(model, tok, neg, dev)[L]
    restore(model, bk)
    paris_dir_abl = mpos_a - mneg_a                    # refit in abl geometry

    def report(name, d):
        d = d / (d.norm() + 1e-8)
        return {"dir": name,
                "pos_anchor": round(cos(mpos_i, d), 3),
                "neg_anchor": round(cos(mneg_i, d), 3),
                "france_before": round(cos(france_i, d), 3),
                "france_after": round(cos(france_a, d), 3)}

    rows = [report("paris (intact-fit)", paris_dir)]
    if germany:
        rows.append(report("berlin/unrelated", berlin_dir))
    rows.append(report("random", rand_dir))
    # home-field: refit direction AND anchors from abliterated activations
    da = paris_dir_abl / (paris_dir_abl.norm() + 1e-8)
    homefield = {"dir": "paris (abliterated-refit)",
                 "abl_pos_anchor": round(cos(mpos_a, da), 3),
                 "abl_neg_anchor": round(cos(mneg_a, da), 3),
                 "france_after": round(cos(france_a, da), 3)}

    # per-layer cosine trajectory (artifact-free Panel B): france before/
    # after on the per-layer intact Paris direction + a random control
    fr_i_all = resid(model, tok, france[2][0], dev)
    bk2 = ablate(model, score, args.k)
    fr_a_all = resid(model, tok, france[2][0], dev)
    restore(model, bk2)
    mpos_all = mean_resid(model, tok, pos, dev)
    mneg_all = mean_resid(model, tok, neg, dev)
    nL = len(fr_i_all)
    gg = torch.Generator(device="cpu").manual_seed(1)
    cos_traj = {"layer": list(range(nL)), "paris_before": [],
                "paris_after": [], "rand_before": [], "rand_after": []}
    for l in range(nL):
        pd = (mpos_all[l] - mneg_all[l])
        rd = torch.randn(pd.shape, generator=gg).to(dev).float()
        cos_traj["paris_before"].append(round(cos(fr_i_all[l], pd), 3))
        cos_traj["paris_after"].append(round(cos(fr_a_all[l], pd), 3))
        cos_traj["rand_before"].append(round(cos(fr_i_all[l], rd), 3))
        cos_traj["rand_after"].append(round(cos(fr_a_all[l], rd), 3))

    result = {"layer": L, "k": args.k,
              "transplant": not args.no_transplant,
              "rows": rows, "homefield": homefield, "cos_traj": cos_traj}
    with open(os.path.join(HERE, "probe_controls_results.json"), "w") as f:
        json.dump(result, f, indent=1)

    print(f"cosine-sim controls @ L{L}, K={args.k}, "
          f"{'stock' if args.no_transplant else 'transplant'} 0.5B\n", flush=True)
    print(f"{'direction':26s} {'pos':>6s} {'neg':>6s} "
          f"{'fr_before':>10s} {'fr_after':>9s}", flush=True)
    for r in rows:
        print(f"{r['dir']:26s} {r['pos_anchor']:6.3f} {r['neg_anchor']:6.3f} "
              f"{r['france_before']:10.3f} {r['france_after']:9.3f}",
              flush=True)
    print(f"\nHome-field (probe refit on abliterated model's own geometry):",
          flush=True)
    print(f"  abl pos anchor {homefield['abl_pos_anchor']:.3f}, "
          f"abl neg anchor {homefield['abl_neg_anchor']:.3f}, "
          f"france_after {homefield['france_after']:.3f}", flush=True)
    print("  -> if france_after sits at the neg anchor, Paris is "
          "undecodable even with home-field advantage.", flush=True)
    print("wrote probe_controls_results.json", flush=True)


if __name__ == "__main__":
    main()
