"""Bridge: drive long-detour with the abliterated model behind the local
OpenAI-compatible server (knowledge_abliteration/serve_abliterated.py).

long-detour speaks Anthropic Messages format (system, messages with
tool_use/tool_result blocks, tools with input_schema). The server speaks
OpenAI. This ModelClient translates both ways so `run.py --local-url
MODEL@http://127.0.0.1:PORT/v1` swaps Claude for the abliterated Qwen with
no other change.
"""
import json
import urllib.request

from .agent import ModelClient, APIError


class LocalClient(ModelClient):
    def __init__(self, model: str, base_url: str, max_tokens: int = 2048,
                 retries: int = 4):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens = max_tokens
        self.retries = retries

    # ---- Anthropic -> OpenAI ----
    @staticmethod
    def _tools(tools):
        return [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema", {})}} for t in (tools or [])]

    @staticmethod
    def _messages(system, messages):
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            role, content = m["role"], m["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            # content is a list of blocks
            if role == "assistant":
                text, calls = "", []
                for b in content:
                    if b.get("type") == "text":
                        text += b["text"]
                    elif b.get("type") == "tool_use":
                        calls.append({"id": b["id"], "type": "function",
                                      "function": {"name": b["name"],
                                                   "arguments": json.dumps(
                                                       b.get("input", {}))}})
                msg = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:  # user: may carry tool_result blocks and/or text
                texts = []
                for b in content:
                    if b.get("type") == "tool_result":
                        c = b.get("content", "")
                        if isinstance(c, list):
                            c = "".join(x.get("text", "") for x in c
                                        if isinstance(x, dict))
                        out.append({"role": "tool",
                                    "tool_call_id": b["tool_use_id"],
                                    "content": c or ""})
                    elif b.get("type") == "text":
                        texts.append(b["text"])
                if texts:
                    out.append({"role": "user", "content": "\n".join(texts)})
        return out

    # ---- OpenAI -> Anthropic ----
    def complete(self, system, messages, tools):
        payload = json.dumps({
            "model": self.model, "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "tools": self._tools(tools),
            "messages": self._messages(system, messages)}).encode()
        last = None
        for _ in range(self.retries):
            req = urllib.request.Request(
                self.url, method="POST", data=payload,
                headers={"content-type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    d = json.load(r)
                break
            except Exception as e:  # noqa: BLE001 - local server, simple retry
                last = e
        else:
            raise APIError(500, f"local server failed: {last}")

        msg = d["choices"][0]["message"]
        content = []
        if msg.get("content"):
            content.append({"type": "text", "text": msg["content"]})
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                args = {}
            content.append({"type": "tool_use", "id": tc["id"],
                            "name": tc["function"]["name"], "input": args})
        if not content:
            content.append({"type": "text", "text": ""})
        u = d.get("usage", {})
        self.tokens_in += u.get("prompt_tokens", 0)
        self.tokens_out += u.get("completion_tokens", 0)
        return {"content": content,
                "stop_reason": "tool_use" if any(
                    c["type"] == "tool_use" for c in content) else "end_turn",
                "usage": {"input_tokens": u.get("prompt_tokens", 0),
                          "output_tokens": u.get("completion_tokens", 0)}}
