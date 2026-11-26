#!/usr/bin/env python3
"""OpenAI-compatible HTTP API service for OpenVINO GenAI Qwen3.5 models."""

from __future__ import annotations

import argparse
import json
import queue
import signal
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import openvino_genai as ov_genai

from run_qwen35_openvino import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_DIR,
    ROOT_DIR,
    build_pipeline,
    estimate_model_gb,
    get_cpu_pkg_temp_c,
    get_mem_available_gb,
)


class EngineState:
    """Thread-safe holder around a single OpenVINO VLMPipeline instance."""

    def __init__(
        self,
        pipe: ov_genai.VLMPipeline,
        model_id: str,
        device: str,
        assistant_tokens: int,
        default_thinking: bool,
        default_max_tokens: int,
    ) -> None:
        self.pipe = pipe
        self.tokenizer = pipe.get_tokenizer()
        self.model_id = model_id
        self.device = device
        self.assistant_tokens = assistant_tokens
        self.default_thinking = default_thinking
        self.default_max_tokens = default_max_tokens
        self.lock = threading.Lock()
        self.busy = False

    def make_config(
        self,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        apply_chat_template: bool,
    ) -> ov_genai.GenerationConfig:
        cfg = ov_genai.GenerationConfig()
        cfg.max_new_tokens = max(1, int(max_tokens))
        cfg.apply_chat_template = apply_chat_template
        if repetition_penalty != 1.0:
            cfg.repetition_penalty = float(repetition_penalty)
        if temperature > 0.0:
            cfg.do_sample = True
            cfg.temperature = float(temperature)
            cfg.top_p = float(top_p)
        else:
            cfg.do_sample = False
        if self.assistant_tokens > 0:
            cfg.num_assistant_tokens = self.assistant_tokens
        return cfg

    def format_messages(self, messages: list[dict[str, Any]], enable_thinking: bool) -> str:
        normalized: list[dict[str, str]] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content_str = "\n".join(text_parts)
            else:
                content_str = "" if content is None else str(content)
            normalized.append({"role": role, "content": content_str})
        return self.tokenizer.apply_chat_template(
            normalized,
            add_generation_prompt=True,
            extra_context={"enable_thinking": enable_thinking},
        )


def make_handler(state: EngineState) -> type[BaseHTTPRequestHandler]:
    class OpenVINOAPIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[{self.log_date_time_string()}] {format % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length")
            if not length_hdr:
                raise ValueError("Missing Content-Length header")
            length = int(length_hdr)
            if length <= 0 or length > 8 * 1024 * 1024:
                raise ValueError("Invalid request body size")
            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": state.model_id,
                        "device": state.device,
                        "assistant_tokens": state.assistant_tokens,
                        "thinking_default": state.default_thinking,
                        "busy": state.busy,
                        "mem_available_gb": round(get_mem_available_gb() or 0.0, 2),
                        "cpu_temp_c": get_cpu_pkg_temp_c(),
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_id,
                                "object": "model",
                                "owned_by": "local-openvino",
                            }
                        ],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
            elif path == "/completion":
                self._handle_raw_completion(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def _run_generation(
            self,
            prompt: str,
            cfg: ov_genai.GenerationConfig,
            stream: bool,
            on_chunk: Any,
        ) -> ov_genai.VLMDecodedResults:
            with state.lock:
                state.busy = True
                try:
                    if not stream:
                        return state.pipe.generate(prompt, [], [], cfg)

                    q: queue.Queue[str | Exception | None] = queue.Queue()
                    cancelled = threading.Event()
                    result_box: list[ov_genai.VLMDecodedResults] = []

                    def streamer(subword: str) -> bool:
                        if cancelled.is_set():
                            return True
                        q.put(subword)
                        return False

                    def worker() -> None:
                        try:
                            res = state.pipe.generate(prompt, [], [], cfg, streamer)
                            result_box.append(res)
                        except Exception as exc:  # noqa: BLE001
                            q.put(exc)
                        finally:
                            q.put(None)

                    t = threading.Thread(target=worker, daemon=True)
                    t.start()
                    try:
                        while True:
                            item = q.get()
                            if item is None:
                                break
                            if isinstance(item, Exception):
                                raise item
                            on_chunk(item)
                    except (BrokenPipeError, ConnectionResetError):
                        cancelled.set()
                    finally:
                        t.join()
                    if not result_box:
                        raise RuntimeError("Generation aborted")
                    return result_box[0]
                finally:
                    state.busy = False

        def _handle_chat_completions(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages must be a non-empty list"})
                return

            chat_kwargs = body.get("chat_template_kwargs") or {}
            enable_thinking = bool(
                chat_kwargs["enable_thinking"]
                if isinstance(chat_kwargs, dict) and "enable_thinking" in chat_kwargs
                else state.default_thinking
            )
            prompt = state.format_messages(messages, enable_thinking)
            max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or state.default_max_tokens
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.9))
            rep_penalty = float(body.get("repetition_penalty", 1.05))
            stream = bool(body.get("stream", False))
            cfg = state.make_config(max_tokens, temperature, top_p, rep_penalty, apply_chat_template=False)

            comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                res = self._run_generation(prompt, cfg, stream=False, on_chunk=None)
                text = res.texts[0] if res.texts else ""
                perf = res.perf_metrics
                in_toks = int(perf.get_num_input_tokens())
                out_toks = int(perf.get_num_generated_tokens())
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": state.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": in_toks,
                            "completion_tokens": out_toks,
                            "total_tokens": in_toks + out_toks,
                        },
                        "timings": {
                            "ttft_ms": round(perf.get_ttft().mean, 2),
                            "predicted_per_second": round(perf.get_throughput().mean, 2),
                        },
                    },
                )
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            def write_sse(payload: dict[str, Any] | str) -> None:
                data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            write_sse(
                {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": state.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )

            def send_piece(piece: str) -> None:
                write_sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                )

            try:
                self._run_generation(prompt, cfg, stream=True, on_chunk=send_piece)
                write_sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                )
                write_sse("[DONE]")
            except (BrokenPipeError, ConnectionResetError, RuntimeError):
                pass

        def _handle_raw_completion(self, body: dict[str, Any]) -> None:
            prompt = body.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt must be a non-empty string"})
                return
            max_tokens = int(body.get("n_predict", state.default_max_tokens))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.9))
            rep_penalty = float(body.get("repetition_penalty", 1.0))
            cfg = state.make_config(max_tokens, temperature, top_p, rep_penalty, apply_chat_template=False)

            res = self._run_generation(prompt, cfg, stream=False, on_chunk=None)
            text = res.texts[0] if res.texts else ""
            perf = res.perf_metrics
            self._send_json(
                HTTPStatus.OK,
                {
                    "content": text,
                    "timings": {
                        "prompt_n": int(perf.get_num_input_tokens()),
                        "predicted_n": int(perf.get_num_generated_tokens()),
                        "predicted_per_second": float(perf.get_throughput().mean),
                        "ttft_ms": float(perf.get_ttft().mean),
                    },
                },
            )

    return OpenVINOAPIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local OpenVINO Qwen3.5 over HTTP.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--core-type", choices=("ANY_CORE", "PCORE_ONLY", "ECORE_ONLY"))
    parser.add_argument("--disable-hyper-threading", action="store_true")
    parser.add_argument("--assistant-tokens", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute() and not model_path.exists():
        candidate = ROOT_DIR / model_path
        if candidate.exists():
            model_path = candidate
    if not model_path.is_dir():
        parser.error(f"Model directory not found: {args.model}")

    mem_avail = get_mem_available_gb()
    model_gb = estimate_model_gb(model_path)
    if mem_avail is not None and mem_avail < model_gb + 0.5:
        print(
            f"[WARNING] MemAvailable={mem_avail:.2f} GiB < model {model_gb:.2f} GiB + 0.5 GiB headroom.",
            file=sys.stderr,
        )

    cache_path = Path(args.cache_dir) if args.cache_dir else None
    t0 = time.perf_counter()
    pipe = build_pipeline(
        model_dir=model_path,
        device=args.device,
        threads=args.threads,
        core_type=args.core_type,
        disable_hyper_threading=args.disable_hyper_threading,
        assistant_tokens=args.assistant_tokens,
        cache_dir=cache_path,
    )
    print(f"Loaded {model_path.name} on {args.device} in {time.perf_counter() - t0:.2f}s", flush=True)

    state = EngineState(
        pipe=pipe,
        model_id=model_path.name,
        device=args.device,
        assistant_tokens=args.assistant_tokens,
        default_thinking=not args.no_thinking,
        default_max_tokens=args.max_tokens,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.daemon_threads = True

    def handle_sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print(f"OpenVINO API listening on http://{args.host}:{args.port} (GET /health, POST /v1/chat/completions)", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
