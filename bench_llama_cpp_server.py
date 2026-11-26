#!/usr/bin/env python3
"""Measure raw completion throughput with llama-server and optional draft MTP."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_completion(url: str, prompt: str, tokens: int) -> dict:
    body = json.dumps({
        "prompt": prompt,
        "n_predict": tokens,
        "temperature": 0,
        "cache_prompt": False,
    }).encode()
    request = urllib.request.Request(
        f"{url}/completion", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def wait_ready(url: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--spec-mtp", action="store_true", help="use the model's built-in MTP tensors")
    parser.add_argument("--server-binary", type=Path, default=Path("llama.cpp/build/bin/llama-server"))
    parser.add_argument("--run-label", default="", help="suffix for log/JSON filenames")
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--draft-tokens", type=int, default=2)
    parser.add_argument("--draft-threads", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--port", type=int, default=8098)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    model = args.model.resolve()
    model_tag = args.model.name.removesuffix(".gguf")
    prompt_path = args.prompt.resolve()
    prompt = prompt_path.read_text()
    if args.spec_mtp and args.draft_model:
        parser.error("--spec-mtp cannot be combined with --draft-model")
    if args.spec_mtp:
        variant = f"mtp{args.draft_tokens}"
    elif args.draft_model:
        variant = f"draft{args.draft_tokens}_t{args.draft_threads}"
    else:
        variant = "baseline"
    if args.run_label:
        variant = f"{variant}_{args.run_label}"
    log_path = root / "benchmark-logs" / f"llama_server_{model_tag}_{variant}.log"
    log_path.parent.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    command = [
        str((root / args.server_binary).resolve() if not args.server_binary.is_absolute() else args.server_binary),
        "-m", str(model), "-t", str(args.threads), "-tb", str(args.threads),
        "-c", str(args.context), "-np", "1", "--no-webui",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.spec_mtp:
        command.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(args.draft_tokens),
        ])
    elif args.draft_model:
        command.extend([
            "--model-draft", str(args.draft_model.resolve()),
            "--spec-type", "draft-simple",
            "--spec-draft-n-max", str(args.draft_tokens),
            "--spec-draft-threads", str(args.draft_threads),
            "--spec-draft-threads-batch", str(args.draft_threads),
        ])

    with log_path.open("w") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            wait_ready(url, process)
            results = []
            for repetition in range(1, args.repetitions + 1):
                data = request_completion(url, prompt, args.tokens)
                timings = data["timings"]
                result = {
                    "variant": variant,
                    "repetition": repetition,
                    "model": str(model),
                    "draft_model": str(args.draft_model.resolve()) if args.draft_model else None,
                    "prompt_tokens": timings["prompt_n"],
                    "generated_tokens": timings["predicted_n"],
                    "tokens_per_second": timings["predicted_per_second"],
                    "draft_tokens": timings.get("draft_n"),
                    "accepted_draft_tokens": timings.get("draft_n_accepted"),
                }
                results.append(result)
                print(json.dumps(result), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    summary_path = root / "benchmark-logs" / f"llama_server_{model_tag}_{variant}.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"summary={summary_path}")
    print(f"server_log={log_path}")


if __name__ == "__main__":
    main()
