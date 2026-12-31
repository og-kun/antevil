#!/usr/bin/env python3
"""Stub llama-server for tests: /health + /v1/chat/completions.

Streams reasoning_content then content, like llama-server with
--reasoning-format deepseek. No real model involved.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n) or b"{}")
        think = (payload.get("chat_template_kwargs") or {}).get(
            "enable_thinking", True)
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunks = []
            if think:
                chunks.append({"choices": [{"delta": {
                    "reasoning_content": "17*24 = 408. "}}]})
            chunks.append({"choices": [{"delta": {"content": "408"}}]})
            chunks.append({"choices": [{"delta": {},
                                         "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 9,
                                     "completion_tokens": 5}})
            for c in chunks:
                line = f"data: {json.dumps(c)}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            end = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(end), end))
        else:
            msg = {"role": "assistant", "content": "408"}
            if think:
                msg["reasoning_content"] = "17*24 = 408. "
            body = json.dumps({
                "choices": [{"message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 5},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    args, _unknown = ap.parse_known_args()
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
