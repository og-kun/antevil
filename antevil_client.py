#!/usr/bin/env python3
"""Native antevil client (stdlib only) for agents.

Envelope-first: chat and tool calls are wrapped in schema-bound headers
with argument hashes — no bare payloads, ever (the bare-payload rule).

    from antevil_client import AntevilClient
    c = AntevilClient("http://100.64.0.10:11434")
    for event in c.chat("granite4-tiny", [{"role": "user",
                        "content": "17*24?"}], think=False,
                        hum={"requester": "agent-1", "comrad": "Agent",
                             "purpose": "analyst review",
                             "budget": {"max_tokens": 2048}}):
        print(event)   # {"type": "thinking"|"content"|"done", ...}

Copyright (c) 2026 Zachary Scott Nelson — MIT License.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request

TOOL_SCHEMA = "antevil.tool/1"
CHAT_SCHEMA = "antevil.chat/1"


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _envelope(schema: str, payload: dict) -> dict:
    return {"header": {"schema": schema,
                       "args_hash": hashlib.sha256(
                           _canonical(payload).encode()).hexdigest()},
            "payload": payload}


class AntevilError(Exception):
    """Refusal-with-numbers, preserved whole: .status, .type, .detail."""

    def __init__(self, status, body):
        self.status = status
        self.body = body
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            self.type = err.get("type", "error")
            self.detail = err.get("detail", {})
            message = err.get("message", str(body))
        else:
            self.type = "error"
            self.detail = body if isinstance(body, dict) else {}
            message = str(err or body)
        super().__init__(f"[{status} {self.type}] {message}")


class AntevilClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434",
                 timeout: float = 600):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    # -- plumbing ---------------------------------------------------------
    def _request(self, method, path, payload=None, stream=False):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"})
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}))
            resp = opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raw = e.read().decode()
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"error": raw}
            raise AntevilError(e.code, body) from None
        if stream:
            return resp
        return json.loads(resp.read().decode())

    # -- native reads -------------------------------------------------------
    def models(self) -> list:
        return self._request("GET", "/antevil/v1/models")["models"]

    def model(self, name: str) -> dict:
        return self._request("GET", f"/antevil/v1/models/{name}")["manifest"]

    def node(self) -> dict:
        return self._request("GET", "/antevil/v1/node")

    def audit(self, limit: int = 50) -> dict:
        return self._request("GET", f"/antevil/v1/audit?limit={limit}")

    # -- native chat ----------------------------------------------------------
    def chat(self, model: str, messages: list, think=None, stream=True,
             options=None, hum=None):
        """Stream=True yields events: thinking / content / done.
        Stream=False returns one message dict."""
        payload = {"model": model, "messages": messages, "stream": stream,
                   "think": think, "options": options or {},
                   "hum": hum or {}}
        envelope = _envelope(CHAT_SCHEMA, payload)
        if not stream:
            return self._request("POST", "/antevil/v1/chat", envelope)
        resp = self._request("POST", "/antevil/v1/chat", envelope,
                             stream=True)

        def events():
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    yield json.loads(line)
        return events()

    # -- governed tools ---------------------------------------------------------
    def tool(self, tool: str, args: dict | None = None) -> dict:
        return self._request("POST", "/antevil/v1/tool",
                             _envelope(TOOL_SCHEMA,
                                       {"tool": tool, "args": args or {}}))

    def load(self, model: str, ctx: int | None = None) -> dict:
        args = {"model": model}
        if ctx:
            args["ctx"] = ctx
        return self.tool("model.load", args)

    def unload(self, model: str) -> dict:
        return self.tool("model.unload", {"model": model})

    def ps(self) -> dict:
        return self.tool("node.ps", {})
