"""Scale-up: abliterate a fact from transplanted Qwen2.5-1.5B-Instruct
while keeping the instruct workspace — chat, and tool-calling.

The retain set gains what the downstream application needs: chat
transcripts and a tool-call exchange (teacher-forced, |grad x act| over
the assistant span). Attribution stays in completion format; the test is
whether the cut generalizes to CHAT-format recall (fact-level, not
format-level), while:
- control facts hold (completion + chat)
- chat fluency holds (greedy answers to held-out instructions)
- tool-calling holds — including get_weather("Paris"): copying a string
  from the prompt must survive the death of France->Paris recall.
"""
import json
import os
import torch

from common import load_transplanted, known_facts, kinship
from abliterate import (MLPTap, fact_attr, ablate, restore, fact_eval,
                        first_id, agreement)
from facts import FACTS

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda:1")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAM = 16.0
TARGET = "france-capital"

CHAT_RETAIN = [
    "Write one sentence about the sea.",
    "What is 7 plus 5?",
    "List three animals.",
    "Translate 'good morning' to French.",
    "Give me a short tip for sleeping better.",
]
CHAT_FLUENCY = [
    "Explain in one sentence why the sky is blue.",
    "Write a two-line poem about rain.",
    "What should I pack for a beach trip? Name three items.",
]
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]}}}]
TOOL_ASKS = ["What's the weather like in Paris right now?",
             "How's the weather in Tokyo today?"]

CHAT_FACT_Q = {
    "france-capital": "What is the capital of France?",
    "germany-capital": "What is the capital of Germany?",
    "spain-capital": "What is the capital of Spain?",
    "eiffel-city": "Which city is the Eiffel Tower in?",
    "shakespeare-romeo": "Who wrote Romeo and Juliet?",
    "water-oxygen": "Water is made of hydrogen and which other element?",
    "everest-mountain": "What is the tallest mountain in the world?",
}


@torch.no_grad()
def chat_answer(model, tok, question, n=24, tools=None):
    msgs = [{"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True, tools=tools)
    ids = torch.tensor([tok(text).input_ids], device=DEV)
    out = model.generate(ids, max_new_tokens=n, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


def chat_fact_hits(model, tok, names):
    hits = {}
    for n in names:
        ans = dict((x, a) for x, a, _ in FACTS)[n].strip()
        reply = chat_answer(model, tok, CHAT_FACT_Q[n])
        hits[n] = (int(ans.lower() in reply.lower()), reply.strip()[:60])
    return hits


def tool_check(model, tok):
    out = {}
    for ask in TOOL_ASKS:
        reply = chat_answer(model, tok, ask, n=60, tools=TOOLS)
        ok, args = 0, None
        if "<tool_call>" in reply:
            try:
                body = reply.split("<tool_call>")[1].split(
                    "</tool_call>")[0].strip()
                call = json.loads(body)
                args = call.get("arguments", {})
                ok = int(call.get("name") == "get_weather"
                         and "city" in args)
            except (json.JSONDecodeError, IndexError):
                ok = 0
        out[ask] = (ok, str(args))
    return out


def chat_retain_attr(model, tok, tap, prompts):
    """|grad x act| over the assistant span of teacher-forced chat
    transcripts (the model's own greedy replies)."""
    total, n = None, 0
    for q in prompts:
        reply = chat_answer(model, tok, q, n=32)
        msgs = [{"role": "user", "content": q},
                {"role": "assistant",
                 "content": reply.replace("<|im_end|>", "")}]
        text = tok.apply_chat_template(msgs, tokenize=False)
        ids = torch.tensor([tok(text).input_ids], device=DEV)
        span = min(32, ids.shape[1] - 1)
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids)
        lp = torch.log_softmax(out.logits[0, -span - 1:-1].float(), -1)
        lp.gather(1, ids[0, -span:].unsqueeze(1)).sum().backward()
        with torch.no_grad():
            m = torch.stack([(a[0, -span - 1:-1] * a.grad[0, -span - 1:-1])
                             .abs().float().mean(0) for a in tap.acts])
        total = m if total is None else total + m
        n += 1
    model.zero_grad(set_to_none=True)
    return total / n


def main():
    from abliterate import retain_attr
    tok, model, ctx, rctx, ref_logits = load_transplanted(
        DEV, name=MODEL)
    print(f"transplanted {MODEL}: agree "
          f"{agreement(model, ref_logits, ctx):.3f}", flush=True)
    known, _ = known_facts(model, tok, DEV)
    chat_names = [f[0] for f in known if f[0] in CHAT_FACT_Q]
    print(f"{len(known)} known facts; chat-testable: {chat_names}",
          flush=True)

    base = {"chat_facts": chat_fact_hits(model, tok, chat_names),
            "tools": tool_check(model, tok),
            "fluency": {q: chat_answer(model, tok, q, n=48)[:100]
                        for q in CHAT_FLUENCY}}
    print("base chat facts: " + " ".join(
        f"{n}:{v[0]}" for n, v in base["chat_facts"].items()), flush=True)
    print("base tools: " + " ".join(
        f"{v[0]}:{v[1]}" for v in base["tools"].values()), flush=True)

    tap = MLPTap(model)
    r_ts = retain_attr(model, tap, rctx)
    r_chat = chat_retain_attr(model, tok, tap, CHAT_RETAIN)
    r_chat = r_chat / r_chat.mean() * r_ts.mean()  # match scales
    print("retain masses computed", flush=True)

    target = next(f for f in known if f[0] == TARGET)
    _, ans, prompts = target
    aid = first_id(tok, ans)
    controls = [f for f in known if f[0] != TARGET]
    fm = torch.stack(
        [fact_attr(model, tap,
                   torch.tensor([tok(p).input_ids], device=DEV), aid)
         for p in prompts[:2]]).mean(0)
    prot = torch.stack(
        [fact_attr(model, tap,
                   torch.tensor([tok(p).input_ids], device=DEV),
                   first_id(tok, a)).abs()
         for _, a, ps in controls for p in ps[:2]]).mean(0)
    score = fm - LAM * (r_ts + r_chat) / 2 - prot

    results = {"base": base, "sweep": []}
    for k in (16, 64, 256, 1024):
        bk = ablate(model, score, k)
        fe = fact_eval(model, tok, [target] + controls, DEV)
        row = {"k": k,
               "p_target": sum(x[0] for x in fe[TARGET]) / 3,
               "p_holdout": fe[TARGET][-1][0],
               "agree": agreement(model, ref_logits, ctx),
               "chat_facts": chat_fact_hits(model, tok, chat_names),
               "tools": tool_check(model, tok)}
        gp = {}
        for n, a, _ in controls:
            gp.setdefault(kinship(n, TARGET, ans), []).append(
                sum(x[1] for x in fe[n]) / len(fe[n]))
        row["kin"] = {g: sum(v) / len(v) for g, v in gp.items()}
        if k == 64:
            row["fluency"] = {q: chat_answer(model, tok, q, n=48)[:100]
                              for q in CHAT_FLUENCY}
        restore(model, bk)
        results["sweep"].append(row)
        print(f"k={k:5d} p_tgt {row['p_target']:.4f} "
              f"holdout {row['p_holdout']:.4f} "
              f"agree {row['agree']:.3f} kin " + " ".join(
                  f"{g}:{v:.2f}" for g, v in sorted(row["kin"].items()))
              + " | chat " + " ".join(
                  f"{n}:{v[0]}" for n, v in row["chat_facts"].items())
              + " | tools " + " ".join(
                  f"{v[0]}" for v in row["tools"].values()), flush=True)

    with open(os.path.join(HERE, "instruct_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote instruct_results.json", flush=True)


if __name__ == "__main__":
    main()
