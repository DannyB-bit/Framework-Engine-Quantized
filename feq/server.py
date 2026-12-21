"""Zero-dependency OpenAI-compatible HTTP server for FEQ v3.0 (`/v1/chat/completions`, `/v1/models`, `/health`)."""
from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Model


def _make_handler(model: "Model", model_name: str):
    class FEQHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "mode": model.mode})
            elif self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "created": int(time.time()), "owned_by": "TheAiCollective.art"}],
                    },
                )
            else:
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            messages = req.get("messages") or []
            max_tokens = int(req.get("max_tokens") or 512)
            stream = bool(req.get("stream", False))
            think = True
            if isinstance(req.get("chat_template_kwargs"), dict) and "enable_thinking" in req["chat_template_kwargs"]:
                think = bool(req["chat_template_kwargs"]["enable_thinking"])
            elif isinstance(req.get("extra_body"), dict) and "think" in req["extra_body"]:
                think = bool(req["extra_body"]["think"])
            elif "think" in req:
                think = bool(req["think"])
            mode_ovr = req.get("mode") if req.get("mode") in ("exact", "turbo", "canp") else None

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            try:
                if not stream:
                    res = model.chat(messages, think=think, max_tokens=max_tokens, mode=mode_ovr)
                    msg: dict = {"role": "assistant", "content": res["content"]}
                    if res["reasoning"]:
                        msg["reasoning_content"] = res["reasoning"]
                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": req.get("model") or model_name,
                            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": res["usage"],
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for delta in model.stream(messages=messages, think=think, max_tokens=max_tokens, mode=mode_ovr):
                    evt = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.get("model") or model_name,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                done = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.get("model") or model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception as exc:
                if not stream:
                    self._send_json(500, {"error": {"message": str(exc)}})

    return FEQHandler


def create_server(model: "Model", host: str = "127.0.0.1", port: int = 8080, model_name: str = "qwen4-35b-a3b") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(model, model_name))


def serve(model: "Model", host: str = "127.0.0.1", port: int = 8080, model_name: str = "qwen4-35b-a3b") -> None:
    srv = create_server(model, host=host, port=port, model_name=model_name)
    actual_host, actual_port = srv.server_address[:2]
    print(f"FEQ v3.0 OpenAI-compatible server listening on http://{actual_host}:{actual_port}/v1 (model={model_name}, mode={model.mode})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
