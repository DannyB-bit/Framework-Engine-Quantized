"""Zero-dependency OpenAI-compatible HTTP server for FEQ v3.0.

Endpoints:
  GET  /health               Health check + active mode
  GET  /v1/models            OpenAI-compatible model list
  GET  /v1/feq/status        Live hardware config, routing mode, tier & last turn telemetry
  POST /v1/feq/mode          Switch routing mode live: {"mode": "auto" | "exact" | "turbo" | "canp"}
  POST /v1/chat/completions  Text + multimodal base64 image_url (stream=false & SSE stream=true)
"""
from __future__ import annotations

import base64
import json
import re
import sys
import tempfile
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

from .loop_guard import StreamingLoopGuard, detect_repetition_loop, sanitize_loop_tail

if TYPE_CHECKING:
    from .model import Model

_DATA_IMG_RE = re.compile(r"^data:image/([a-zA-Z0-9.+-]+);base64,(.+)$", re.S)
_EXT_MAP = {"jpeg": "jpg", "jpg": "jpg", "png": "png", "webp": "webp", "gif": "gif", "heic": "heic"}


def _extract_latest_image(messages: list) -> tuple[bytes, str] | None:
    """Return (raw_bytes, ext) for the latest data:image/*;base64,... URL found in messages."""
    found: tuple[bytes, str] | None = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            iu = part.get("image_url")
            url = iu.get("url", "") if isinstance(iu, dict) else (iu if isinstance(iu, str) else "")
            m = _DATA_IMG_RE.match(url.strip())
            if not m:
                continue
            raw_ext = m.group(1).lower().split("+")[0]
            ext = _EXT_MAP.get(raw_ext, "png")
            try:
                found = (base64.b64decode(m.group(2)), ext)
            except Exception:
                continue
    return found


def _make_handler(model: "Model", model_name: str):
    class FEQHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0].rstrip("/")
            if route == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "mode": model.mode})
            elif route == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "created": int(time.time()), "owned_by": "TheAiCollective.art"}],
                    },
                )
            elif route == "/v1/feq/status":
                self._send_json(200, {"ok": True, **model.info()})
            else:
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0].rstrip("/")
            if route == "/v1/feq/mode":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    mode = str(req.get("mode", "")).strip().lower()
                    model.set_mode(mode)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": {"message": str(exc)}})
                    return
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": {"message": f"Invalid JSON: {exc}"}})
                    return
                self._send_json(200, {"ok": True, **model.info()})
                return

            if route == "/v1/feq/warm":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    messages = req.get("messages") or []
                    think = bool(req.get("think", False))
                    mode_ovr = req.get("mode") if req.get("mode") in ("auto", "exact", "turbo", "canp") else None
                    res = model.warm(messages, think=think, mode=mode_ovr)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": {"message": f"Warm failed: {exc}"}})
                return

            if route != "/v1/chat/completions":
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
            mode_ovr = req.get("mode") if req.get("mode") in ("auto", "exact", "turbo", "canp") else None
            temperature = float(req["temperature"]) if req.get("temperature") is not None else 0.2
            top_p = float(req["top_p"]) if req.get("top_p") is not None else 0.95
            default_top_k = 64 if getattr(model, "is_muse", False) else 20
            top_k = int(req["top_k"]) if req.get("top_k") is not None else default_top_k
            repeat_penalty = float(req["repeat_penalty"]) if req.get("repeat_penalty") is not None else (1.02 if temperature > 0.0 else 1.0)
            seed = int(req["seed"]) if req.get("seed") is not None else 0
            loop_guard = bool(req.get("loop_guard", True))

            img_payload = _extract_latest_image(messages)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            tf_ctx = None
            img_path = None
            try:
                if img_payload is not None:
                    raw_bytes, ext = img_payload
                    tf_ctx = tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=True)
                    tf_ctx.write(raw_bytes)
                    tf_ctx.flush()
                    img_path = tf_ctx.name

                if not stream:
                    res = model.chat(
                        messages, think=think, max_tokens=max_tokens, image=img_path, mode=mode_ovr,
                        temperature=temperature, top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty, seed=seed,
                    )
                    msg: dict = {"role": "assistant", "content": res["content"]}
                    finish_reason = "stop"
                    lg_meta = None
                    if loop_guard:
                        trip = detect_repetition_loop(res["content"]) or detect_repetition_loop(res.get("reasoning") or "")
                        if trip is not None:
                            msg["content"] = sanitize_loop_tail(res["content"], trip)
                            finish_reason = "loop_guard"
                            lg_meta = trip.to_dict()
                    if res["reasoning"]:
                        msg["reasoning_content"] = res["reasoning"]
                    payload_out = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": req.get("model") or model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": res["usage"],
                        "feq_stats": res["stats"],
                    }
                    if lg_meta is not None:
                        payload_out["loop_guard"] = lg_meta
                    self._send_json(200, payload_out)
                    return

                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                guard = StreamingLoopGuard() if loop_guard else None
                acc_text = ""
                trip = None
                for delta in model.stream(
                    messages=messages, think=think, max_tokens=max_tokens, image=img_path, mode=mode_ovr,
                    temperature=temperature, top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty, seed=seed,
                ):
                    acc_text += delta
                    if guard is not None:
                        trip = guard.push(delta)
                    evt = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.get("model") or model_name,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    if model.last_stats:
                        evt["feq_stats"] = dict(model.last_stats)
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if trip is not None:
                        close_tag = "</think>" if ("<think>" in acc_text and "</think>" not in acc_text) else ""
                        notice = close_tag + "\n\n*[Stopped a repetition loop — toggle Think OFF or rephrase.]*"
                        nevt = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.get("model") or model_name,
                            "choices": [{"index": 0, "delta": {"content": notice}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(nevt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        break
                done = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.get("model") or model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "loop_guard" if trip is not None else "stop"}],
                }
                if trip is not None:
                    done["loop_guard"] = trip.to_dict()
                if model.last_stats:
                    done["feq_stats"] = dict(model.last_stats)
                self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception as exc:
                if not stream:
                    self._send_json(500, {"error": {"message": str(exc)}})
                else:
                    print(f"[feq.server] stream error: {exc}", file=sys.stderr, flush=True)
            finally:
                if tf_ctx is not None:
                    tf_ctx.close()

    return FEQHandler


def create_server(model: "Model", host: str = "127.0.0.1", port: int = 8080, model_name: str = "qwen4-35b-a3b") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(model, model_name))


def serve(model: "Model", host: str = "127.0.0.1", port: int = 8080, model_name: str = "qwen4-35b-a3b") -> None:
    from . import __version__
    srv = create_server(model, host=host, port=port, model_name=model_name)
    actual_host, actual_port = srv.server_address[:2]
    print(f"FEQ v{__version__} OpenAI-compatible server listening on http://{actual_host}:{actual_port}/v1 (model={model_name}, arch={model.arch}, mode={model.mode})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
