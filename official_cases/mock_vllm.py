#!/usr/bin/env python3
"""Mock vLLM / SGLang OpenAI-compatible server — 跑 official_cases 脚本端到端验证用。

零依赖（只用标准库）。支持:
  GET  /v1/models
  POST /v1/chat/completions  返回 {content:"pong", reasoning_content:"..."}
  POST /v1/rerank            返回 {results:[...]}
  POST /v1/embeddings        返回 {data:[{embedding:[...]}]}

用法:
  python mock_vllm.py [--port 18000]
"""
from __future__ import annotations
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def make_chat_response(model: str, body: dict) -> dict:
    msg = (body.get("messages") or [{}])[-1]
    user_text = ""
    c = msg.get("content", "")
    if isinstance(c, list):
        user_text = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    else:
        user_text = c or ""
    reply = f"pong({user_text[:40]})"
    return {
        "id": "mock-resp",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": reply,
                "reasoning_content": f"thinking about {user_text[:30]}",
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }

def make_rerank_response() -> dict:
    return {
        "id": "mock-rerank",
        "object": "rerank",
        "results": [
            {"index": 0, "relevance_score": 0.95},
            {"index": 1, "relevance_score": 0.30},
        ],
    }

def make_embeddings_response(input_count: int) -> dict:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": [0.1] * 8}
            for i in range(input_count)
        ],
    }

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass  # 安静

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, {
                "object": "list",
                "data": [{"id": "mock-model", "object": "model", "owned_by": "mock"}],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b"{}"
        try: body = json.loads(raw or b"{}")
        except json.JSONDecodeError: body = {}
        p = self.path
        if p.startswith("/v1/chat/completions"):
            # 忠实模拟 SGLang 两个已文档化的拒绝行为（负向用例依赖）
            ctk = body.get("chat_template_kwargs") or {}
            # ① Hy3 不支持 reasoning_effort=max
            if body.get("reasoning_effort") == "max":
                self._send(400, {"error": "reasoning_effort=max is not supported by Hy3"})
                return
            # ② enable_thinking=false 与 reasoning_effort 同时出现 → 矛盾，拒绝
            if ctk.get("enable_thinking") is False and ctk.get("reasoning_effort"):
                self._send(400, {"error": "enable_thinking=false conflicts with reasoning_effort"})
                return
            self._send(200, make_chat_response(body.get("model", "mock"), body))
        elif p.startswith("/v1/rerank"):
            self._send(200, make_rerank_response())
        elif p.startswith("/v1/embeddings"):
            n_in = len(body.get("input", [])) if isinstance(body.get("input"), list) else 1
            self._send(200, make_embeddings_response(n_in))
        elif p.startswith("/v1/audio/transcriptions"):
            self._send(200, {"text": "mock transcription result"})
        else:
            self._send(404, {"error": f"unsupported path {p}"})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[mock_vllm] listening on http://127.0.0.1:{args.port}/v1")
    srv.serve_forever()

if __name__ == "__main__":
    main()
