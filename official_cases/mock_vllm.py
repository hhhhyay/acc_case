#!/usr/bin/env python3
"""Mock vLLM / SGLang OpenAI-compatible server — 供 selftest 端到端验证。

零依赖（只用标准库）。按请求内容返回符合官方契约的响应：
  GET  /v1/models                含 id / root / max_model_len
  POST /v1/chat/completions      支持 tools / response_format / stream(SSE) / max_tokens 边界
  POST /v1/rerank /v1/embeddings /v1/audio/transcriptions

用法:
  python mock_vllm.py [--port 18000]
"""
from __future__ import annotations
import argparse, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_ARGS = '{"location":"Beijing","unit":"celsius"}'
WEATHER_JSON = '{"city":"Beijing","temperature":22,"unit":"celsius"}'
IMG_DATA_URL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="


def _user_text(msg: dict) -> str:
    c = msg.get("content", "")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def _is_image_request(body: dict) -> bool:
    for m in body.get("messages") or []:
        if any(k in _user_text(m) for k in ("画", "水彩", "风格")):
            return True
    return False


def make_chat_response(model: str, body: dict) -> dict:
    msgs = body.get("messages") or [{}]
    last = msgs[-1]
    user_text = _user_text(last)

    content: object = f"pong({user_text[:40]})"
    reasoning = f"thinking about {user_text[:30]}"
    tool_calls = None
    finish = "stop"

    rf = body.get("response_format") or {}
    schema = None
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        schema = js.get("schema") if isinstance(js, dict) else None

    if body.get("ebnf"):
        content = "Paris is the capital of France"
    elif body.get("regex"):
        content = "Paris"
    elif schema:
        if schema.get("enum"):
            content = schema["enum"][0]
        elif schema.get("type") == "object":
            content = WEATHER_JSON
    elif body.get("tools") and last.get("role") != "tool":
        tool_calls = [{
            "id": "call_mock_0",
            "type": "function",
            "function": {"name": "get_weather", "arguments": TOOL_ARGS},
        }]
        finish = "tool_calls"
        content = ""
    elif _is_image_request(body):
        content = [{"type": "image_url", "image_url": {"url": IMG_DATA_URL}}]

    mt = body.get("max_tokens")
    if isinstance(mt, int) and mt <= 8:
        content = ""
        finish = "length"

    msg = {"role": "assistant", "content": content}
    # vLLM-Omni：modalities 含 audio 时返回语音输出
    mods = body.get("modalities") or []
    if isinstance(mods, list) and "audio" in mods:
        msg["audio"] = {"data": "UklGRiQAAABXQVZF", "format": "wav", "transcript": content}
    # 关闭思考或无 reasoning parser 时不返回 reasoning
    ctk = body.get("chat_template_kwargs") or {}
    thinking_off = ctk.get("enable_thinking") is False
    if not thinking_off:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls

    return {
        "id": "mock-resp",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }


def make_sse_chunks(body: dict) -> list[str]:
    """构造 SSE 分片：reasoning 先于 content；工具调用按 index 增量下发。"""
    ctk = body.get("chat_template_kwargs") or {}
    thinking_off = ctk.get("enable_thinking") is False or body.get("stream_reasoning") is False
    chunks: list[str] = []

    def ev(delta: dict, finish=None):
        chunks.append("data: " + json.dumps(
            {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
            ensure_ascii=False,
        ))

    if not thinking_off:
        ev({"role": "assistant", "reasoning_content": "先判断 "})
        ev({"reasoning_content": "再推理。"})

    if body.get("tools"):
        ev({"tool_calls": [{"index": 0, "id": "call_mock_0", "type": "function",
                            "function": {"name": "get_weather", "arguments": ""}}]})
        ev({"tool_calls": [{"index": 0, "function": {"arguments": '{"location":'}}]})
        ev({"tool_calls": [{"index": 0, "function": {"arguments": '"Beijing"}'}}]})
        ev({}, finish="tool_calls")
    else:
        ev({"content": "答案"})
        ev({"content": "是 9.9 更大。"})
        ev({}, finish="stop")

    chunks.append("data: [DONE]")
    return chunks


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, chunks: list[str]):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for c in chunks:
            self.wfile.write((c + "\n\n").encode())
            self.wfile.flush()

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, {
                "object": "list",
                "data": [{
                    "id": "mock-model",
                    "object": "model",
                    "owned_by": "mock",
                    "root": "/models/mock-model",
                    "max_model_len": 32768,
                }],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {}
        p = self.path

        if p.startswith("/v1/chat/completions"):
            ctk = body.get("chat_template_kwargs") or {}
            # ① Hy3 不支持 reasoning_effort=max
            if body.get("reasoning_effort") == "max":
                self._send(400, {"error": "reasoning_effort=max is not supported by Hy3"})
                return
            # ② enable_thinking=false 与 reasoning_effort 同时出现 → 矛盾
            if ctk.get("enable_thinking") is False and ctk.get("reasoning_effort"):
                self._send(400, {"error": "enable_thinking=false conflicts with reasoning_effort"})
                return
            # ③ 模拟服务未启用 guided decoding
            if body.get("_mock_no_guided") and body.get("response_format"):
                self._send(400, {"error": "guided decoding backend is not configured"})
                return

            if body.get("stream"):
                self._send_sse(make_sse_chunks(body))
            else:
                self._send(200, make_chat_response(body.get("model", "mock"), body))

        elif p.startswith("/v1/rerank"):
            self._send(200, {
                "id": "mock-rerank", "object": "rerank",
                "results": [{"index": 0, "relevance_score": 0.95},
                            {"index": 1, "relevance_score": 0.30}],
            })
        elif p.startswith("/v1/embeddings"):
            n_in = len(body.get("input", [])) if isinstance(body.get("input"), list) else 1
            self._send(200, {
                "object": "list",
                "data": [{"object": "embedding", "index": i, "embedding": [0.1] * 8}
                         for i in range(n_in)],
            })
        elif p.startswith("/v1/audio/transcriptions"):
            self._send(200, {"text": "mock transcription result"})
        elif p.startswith("/v1/audio/speech"):
            # TTS：返回二进制 wav（RIFF 头 + 静音），模拟真实端点
            wav = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVEfmt " + b"\x00" * 2000
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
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
