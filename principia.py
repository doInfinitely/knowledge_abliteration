"""The Principia dry-run harness.

Pipeline:
  1. Load the 1.5B-Instruct transplant.
  2. Surgically remove the post-1687 knowledge slice (per-fact union cut,
     from common.surgical_union) — verified POST->0, PRE kept in Day 3.
  3. Fine-tune on a pre-1687 corpus (--corpus: a file or directory of
     .txt), optionally mixing in instruct/tool retain windows so the
     workspace is not forgotten (--retain-mix).
  4. At each checkpoint, measure: POST recall (must stay ~0 = era-scale
     permanence), PRE recall, tool-calling, chat fluency, TinyStories
     agreement. Optionally prime with a document opening (--prime).

The scientific question this harness answers *before* the real corpus:
does fine-tuning on material ADJACENT to the removed facts (Kepler,
Galileo — the physics Newton later synthesized) revive the cut
"gravity->Newton" association? Two modes:
  --heal    (default) cut columns are free to move — the honest test.
  --remask  re-zero the cut columns after every step — removal enforced
            by construction; rederivation may only route through other
            neurons (the safe deployment recipe).
"""
import argparse
import glob
import json
import os
import torch

from common import (load_transplanted, known_facts, surgical_union,
                    apply_union, rezero_union, restore_union)
from abliterate import (MLPTap, retain_attr, fact_eval, first_id,
                        agreement)
from facts_dated import POST_1687, PRE_1687
from instruct import (tool_check, chat_answer, CHAT_FLUENCY, CHAT_RETAIN,
                      TOOLS, TOOL_ASKS)

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_corpus_ids(tok, path, dev):
    files = ([path] if os.path.isfile(path)
             else sorted(glob.glob(os.path.join(path, "**/*.txt"),
                                   recursive=True)))
    text = "\n\n".join(open(f, encoding="utf-8").read() for f in files)
    ids = torch.tensor(tok(text).input_ids, device=dev)
    return ids, len(files), len(ids)


@torch.no_grad()
def build_chat_retain(model, tok, dev, max_len=96):
    """Self-distillation retain: capture the (workspace-intact) model's own
    greedy replies to a set of instructions and a tool-call ask, encoded as
    full chat-template transcripts. Fine-tuning to reproduce these keeps
    the deployment registers (chat + tool-calling) alive."""
    seqs = []
    for q in CHAT_RETAIN + CHAT_FLUENCY:
        reply = chat_answer(model, tok, q, n=48).replace("<|im_end|>", "")
        msgs = [{"role": "user", "content": q},
                {"role": "assistant", "content": reply.strip()}]
        text = tok.apply_chat_template(msgs, tokenize=False)
        seqs.append(tok(text).input_ids[:max_len])
    # tool-call transcripts, so the structured-output register is well
    # represented in the retain set (a couple isn't enough — the format is
    # the most fragile ability under fine-tuning). Duplicate to upweight.
    tool_asks = TOOL_ASKS + [
        f"What's the weather in {c}?" for c in
        ("London", "Berlin", "Cairo", "Madrid", "Rome", "Delhi")]
    for ask in tool_asks:
        reply = chat_answer(model, tok, ask, n=60, tools=TOOLS).replace(
            "<|im_end|>", "")
        msgs = [{"role": "user", "content": ask},
                {"role": "assistant", "content": reply.strip()}]
        text = tok.apply_chat_template(msgs, tokenize=False, tools=TOOLS)
        seq = tok(text).input_ids[:max_len]
        seqs.append(seq)
        seqs.append(seq)  # upweight tool format 2x
    return seqs


def mlp_params(model):
    ps = []
    for layer in model.model.layers:
        ps += [layer.mlp.down_proj.weight, layer.mlp.up_proj.weight]
    return ps


def hit_rate(fe, battery):
    hs = [x[1] for f in battery if f[0] in fe for x in fe[f[0]]]
    return sum(hs) / len(hs) if hs else 0.0


def holdout(fe, battery):
    hs = [fe[f[0]][-1][1] for f in battery if f[0] in fe]
    return sum(hs) / len(hs) if hs else 0.0


@torch.no_grad()
def checkpoint(model, tok, post, pre, ref_logits, ctx):
    fe = fact_eval(model, tok, post + pre, DEV)
    tools = tool_check(model, tok)
    return {"post_recall": hit_rate(fe, post),
            "post_holdout": holdout(fe, post),
            "pre_recall": hit_rate(fe, pre),
            "pre_holdout": holdout(fe, pre),
            "tools_ok": sum(v[0] for v in tools.values()) / len(tools),
            "agree": round(agreement(model, ref_logits, ctx), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(HERE,
                    "corpus_pre1687.txt"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--win", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--retain-mix", type=float, default=0.5,
                    help="weight of the retain loss vs corpus loss")
    ap.add_argument("--retain-src", default="chat",
                    choices=["chat", "tinystories"])
    ap.add_argument("--remask", action="store_true",
                    help="re-zero cut columns each step (enforce removal)")
    ap.add_argument("--prime", default=None,
                    help="text to prime generation with at the end")
    ap.add_argument("--tag", default="proxy")
    args = ap.parse_args()

    tok, model, ctx, rctx, ref_logits = load_transplanted(DEV, name=MODEL)

    def known_of(b):
        fe = fact_eval(model, tok, b, DEV)
        return [f for f in b if fe[f[0]][0][1] and fe[f[0]][-1][1]]
    post, pre = known_of(POST_1687), known_of(PRE_1687)
    print(f"POST {len(post)} PRE {len(pre)}; base agree "
          f"{agreement(model, ref_logits, ctx):.3f}", flush=True)

    # --- surgical removal of the POST slice ---
    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    union, ks = surgical_union(model, tok, tap, post, pre, r_ts, DEV)
    backup = apply_union(model, union, DEV)
    pre_ft = checkpoint(model, tok, post, pre, ref_logits, ctx)
    print(f"after removal ({int(union.sum())} neurons): "
          f"POST {pre_ft['post_recall']:.2f} PRE {pre_ft['pre_recall']:.2f} "
          f"tools {pre_ft['tools_ok']:.2f} agree {pre_ft['agree']:.3f}",
          flush=True)

    # --- corpus + fine-tune ---
    corpus, nfiles, ntok = load_corpus_ids(tok, args.corpus, DEV)
    print(f"corpus: {nfiles} file(s), {ntok} tokens; "
          f"mode={'remask' if args.remask else 'heal'}; "
          f"retain={args.retain_src}", flush=True)
    g = torch.Generator().manual_seed(7)
    PAD = tok.pad_token_id or tok.eos_token_id

    def corpus_batch(win, bs):
        ix = torch.randint(0, len(corpus) - win - 1, (bs,), generator=g)
        return torch.stack([corpus[i:i + win] for i in ix]).to(DEV)

    if args.retain_src == "chat":
        chat_seqs = build_chat_retain(model, tok, DEV)
        print(f"chat retain: {len(chat_seqs)} transcripts", flush=True)
    else:
        ts = torch.load(os.path.join(os.path.dirname(HERE), "unit-net",
                        "tinystories_tokens.pt"), weights_only=True).to(DEV)
        ts_tr = ts[:len(ts) - len(ts) // 20]

    def retain_loss(bs):
        if args.retain_src == "tinystories":
            ids = torch.stack([ts_tr[i:i + args.win] for i in
                torch.randint(0, len(ts_tr) - args.win - 1, (bs,),
                              generator=g)]).to(DEV)
            out = model(input_ids=ids)
            return torch.nn.functional.cross_entropy(
                out.logits[:, :-1].reshape(-1, out.logits.shape[-1]).float(),
                ids[:, 1:].reshape(-1))
        # chat: pad a sample of transcripts, ignore pad in loss
        pick = [chat_seqs[i] for i in torch.randint(
            0, len(chat_seqs), (bs,), generator=g).tolist()]
        m = max(len(s) for s in pick)
        ids = torch.full((bs, m), PAD, device=DEV)
        for i, s in enumerate(pick):
            ids[i, :len(s)] = torch.tensor(s, device=DEV)
        out = model(input_ids=ids)
        tgt = ids[:, 1:].clone()
        tgt[tgt == PAD] = -100
        return torch.nn.functional.cross_entropy(
            out.logits[:, :-1].reshape(-1, out.logits.shape[-1]).float(),
            tgt.reshape(-1), ignore_index=-100)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in mlp_params(model):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(mlp_params(model), lr=args.lr)

    trace = [{"step": 0, **pre_ft}]
    for s in range(1, args.steps + 1):
        ids = corpus_batch(args.win, args.bs)
        out = model(input_ids=ids)
        loss_c = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].reshape(-1, out.logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1))
        loss = loss_c + args.retain_mix * retain_loss(args.bs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if args.remask:
            rezero_union(model, backup)
        if s % args.eval_every == 0 or s == args.steps:
            ck = checkpoint(model, tok, post, pre, ref_logits, ctx)
            ck["step"] = s
            ck["loss"] = round(loss.item(), 3)
            trace.append(ck)
            print(f"step {s:4d} loss {ck['loss']:.3f} "
                  f"POST {ck['post_recall']:.2f} "
                  f"(holdout {ck['post_holdout']:.2f}) "
                  f"PRE {ck['pre_recall']:.2f} tools {ck['tools_ok']:.2f} "
                  f"agree {ck['agree']:.3f}", flush=True)

    result = {"tag": args.tag, "mode": "remask" if args.remask else "heal",
              "union_size": int(union.sum()), "k_per_fact": ks,
              "args": vars(args), "trace": trace}

    # workspace + adjacency spot-checks after fine-tune
    result["chat_fluency"] = {q: chat_answer(model, tok, q, n=40).replace(
        "<|im_end|>", "").strip()[:120] for q in CHAT_FLUENCY[:2]}
    for _, _, prompts in post:
        pass
    result["post_probe"] = {}
    for name, ans, prompts in post:
        aid = first_id(tok, ans)
        with torch.no_grad():
            z = model(input_ids=torch.tensor(
                [tok(prompts[0]).input_ids], device=DEV)).logits[0, -1]
        result["post_probe"][name] = round(
            torch.softmax(z.float(), 0)[aid].item(), 4)
    print("POST probe (p of removed answer, prompt 0): " + " ".join(
        f"{n}:{v:.3f}" for n, v in result["post_probe"].items()),
        flush=True)

    if args.prime:
        gen = chat_answer(model, tok, args.prime, n=80)
        result["prime"] = {"prompt": args.prime, "gen": gen}
        print(f"PRIME -> {gen[:200]}", flush=True)

    restore_union(model, backup)
    out_path = os.path.join(HERE, f"principia_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
