"""OpenAI-compatible HTTP server for the abliterated transplant model.

Serves one in-memory Qwen (transplanted, optionally abliterated at a named
cutoff) behind `/v1/chat/completions` with tool-calling, so the book
(long-detour) and ideation (althist) harnesses can drive it unmodified —
althist via `openai:<model>@http://localhost:PORT/v1`, long-detour via the
thin client in `harness_bridge.py`. Stdlib only (no flask/vllm); one model,
one GPU, requests serialized behind a lock.

    python serve_abliterated.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --cutoff none --port 8000
    python serve_abliterated.py --cutoff ml-2000 ...   # remove post-2000 ML

Tool calls use Qwen's hermes format; we parse <tool_call>{json}</tool_call>
out of the completion and return OpenAI-shaped `tool_calls`.
"""
import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from common import load_lean, surgical_union, apply_union
from abliterate import MLPTap, retain_attr, fact_eval

TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

STATE = {"tok": None, "model": None, "name": None, "lock": threading.Lock(),
         "n_req": 0}


def build_model(args):
    dev = torch.device(args.device)
    tok, model, rctx = load_lean(
        dev, name=args.model, transplant=not args.raw, n_retain=64)
    if args.raw:
        print("serving RAW (untransplanted) model", flush=True)
    elif args.cutoff != "none":
        from cutoffs import CUTOFFS
        cfg = CUTOFFS[args.cutoff]
        remove, protect = cfg(model, tok, dev)
        # Attribution needs activation grads, but storing grads for every
        # weight would ~double memory (fatal at 7B on 24GB). Freeze all
        # params and re-enable grad only on the input embedding: that keeps
        # the forward graph grad-requiring (so retained activation grads are
        # computed) while backward stores just the embedding's grad.
        for p in model.parameters():
            p.requires_grad_(False)
        model.get_input_embeddings().weight.requires_grad_(True)
        tap = MLPTap(model)
        r = retain_attr(model, tap, rctx)
        union, ks = surgical_union(model, tok, tap, remove, protect, r, dev,
                                   lam=args.lam, k_cap=args.k_cap)
        apply_union(model, union, dev)
        fe = fact_eval(model, tok, remove, dev)
        recall = sum(x[1] for f in remove if f[0] in fe
                     for x in fe[f[0]]) / max(1, 3 * len(remove))
        print(f"cutoff '{args.cutoff}': removed {len(remove)} concepts, "
              f"{int(union.sum())} neurons; post-removal recall {recall:.2f}",
              flush=True)
        # Attribution is done: detach the grad-retaining hooks and free the
        # grad buffers, else every serve-time forward retains activation
        # graphs and leaks memory (observed: OOM on a long context).
        for h in tap.handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    STATE["tok"], STATE["model"], STATE["dev"] = tok, model, dev
    STATE["name"] = args.served_name
    STATE["max_new"] = args.max_new


def normalize_messages(messages):
    """OpenAI messages -> what Qwen's chat template expects. Assistant
    tool_calls keep function.arguments as parsed objects; tool messages map
    to role 'tool'."""
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except json.JSONDecodeError:
                        a = {"_raw": a}
                tcs.append({"type": "function",
                            "function": {"name": fn["name"], "arguments": a}})
            out.append({"role": "assistant", "content": content or "",
                        "tool_calls": tcs})
        elif role == "tool":
            out.append({"role": "tool", "content": content if isinstance(
                content, str) else json.dumps(content)})
        else:
            if isinstance(content, list):  # anthropic-style block list
                content = "".join(b.get("text", "") for b in content
                                  if isinstance(b, dict))
            out.append({"role": role, "content": content or ""})
    return out


def parse_tool_calls(text):
    """Pull hermes <tool_call> blocks; return (clean_text, tool_calls)."""
    calls = []
    for i, mobj in enumerate(TOOLCALL_RE.finditer(text)):
        try:
            obj = json.loads(mobj.group(1))
        except json.JSONDecodeError:
            continue
        calls.append({"id": f"call_{int(time.time()*1000)%100000}_{i}",
                      "type": "function",
                      "function": {"name": obj.get("name", ""),
                                   "arguments": json.dumps(
                                       obj.get("arguments", {}))}})
    clean = TOOLCALL_RE.sub("", text).strip()
    return clean, calls


@torch.no_grad()
def generate(messages, tools, max_tokens, temperature, top_p):
    tok, model, dev = STATE["tok"], STATE["model"], STATE["dev"]
    qtools = None
    if tools:
        qtools = [{"type": "function", "function": {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "parameters": t["function"].get("parameters", {})}}
            for t in tools]
    text = tok.apply_chat_template(
        normalize_messages(messages), tools=qtools, tokenize=False,
        add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(dev)
    n_in = ids.input_ids.shape[1]
    gen_kw = dict(max_new_tokens=min(max_tokens or STATE["max_new"],
                                     STATE["max_new"]),
                  pad_token_id=tok.eos_token_id)
    if temperature and temperature > 0:
        gen_kw.update(do_sample=True, temperature=temperature,
                      top_p=top_p or 1.0)
    else:
        gen_kw.update(do_sample=False)
    out = model.generate(**ids, **gen_kw)
    new = out[0, n_in:]
    raw = tok.decode(new, skip_special_tokens=True)
    clean, calls = parse_tool_calls(raw)
    return clean, calls, n_in, int(new.shape[0])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [
                {"id": STATE["name"], "object": "model",
                 "owned_by": "local"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("content-length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "bad json"})
            return
        with STATE["lock"]:
            STATE["n_req"] += 1
            rid = STATE["n_req"]
            try:
                clean, calls, n_in, n_out = generate(
                    req.get("messages", []), req.get("tools"),
                    req.get("max_tokens"), req.get("temperature", 0.0),
                    req.get("top_p", 1.0))
            except Exception as e:  # surface, don't kill the server
                import traceback
                traceback.print_exc()
                self._send(500, {"error": {"message": str(e)}})
                return
        msg = {"role": "assistant", "content": clean or None}
        if calls:
            msg["tool_calls"] = calls
        finish = "tool_calls" if calls else "stop"
        print(f"[req {rid}] in={n_in} out={n_out} "
              f"{'TOOL:'+calls[0]['function']['name'] if calls else 'text'}",
              flush=True)
        self._send(200, {
            "id": f"chatcmpl-{rid}", "object": "chat.completion",
            "created": int(time.time()), "model": STATE["name"],
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": n_in, "completion_tokens": n_out,
                      "total_tokens": n_in + n_out}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--served-name", default="abliterated")
    ap.add_argument("--cutoff", default="none")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--lam", type=float, default=16.0)
    ap.add_argument("--k-cap", type=int, default=2048)
    args = ap.parse_args()
    build_model(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving {args.served_name} ({args.model}, cutoff={args.cutoff}) "
          f"on http://127.0.0.1:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
