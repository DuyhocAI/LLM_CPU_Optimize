#!/usr/bin/env python3
"""Compare llama.cpp lookup decoders on a deliberately repeating completion."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_completion(url: str, prompt: str, n_predict: int) -> dict:
    body = json.dumps(
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0,
            "cache_prompt": False,
        }
    ).encode()
    request = urllib.request.Request(
        f"{url}/completion", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def wait_ready(url: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 600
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
    parser.add_argument("--prompt", type=Path, default=Path("benchmark_repeat_code_prompt.txt"))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("baseline", "ngram_mod", "ngram_map_k4v"),
        help="variants to run (default: all)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    model = args.model.resolve()
    prompt_path = args.prompt if args.prompt.is_absolute() or args.prompt.exists() else (root / args.prompt)
    prompt = prompt_path.read_text()
    log_dir = root / "benchmark-logs"
    log_dir.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    variants = [
        ("baseline", []),
        (
            "ngram_mod",
            [
                "--spec-type", "ngram-mod",
                "--spec-ngram-mod-n-match", "12",
                "--spec-ngram-mod-n-min", "8",
                "--spec-ngram-mod-n-max", "128",
            ],
        ),
        (
            "ngram_map_k4v",
            [
                "--spec-type", "ngram-map-k4v",
                "--spec-ngram-map-k4v-size-n", "12",
                "--spec-ngram-map-k4v-size-m", "128",
                "--spec-ngram-map-k4v-min-hits", "1",
            ],
        ),
    ]
    if args.variants:
        selected = set(args.variants)
        variants = [(name, options) for name, options in variants if name in selected]

    all_results = []
    for name, speculative_args in variants:
        log_path = log_dir / f"repeated_code_{name}.server.log"
        with log_path.open("w") as log_file:
            command = [
                str(root / "llama.cpp/build/bin/llama-server"),
                "-m", str(model),
                "-t", str(args.threads),
                "-tb", str(args.threads),
                "-c", "4096",
                "-np", "1",
                "--no-webui",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                *speculative_args,
            ]
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
            try:
                wait_ready(url, process)
                for repetition in range(1, args.repetitions + 1):
                    data = post_completion(url, prompt, args.tokens)
                    timings = data["timings"]
                    result = {
                        "variant": name,
                        "repetition": repetition,
                        "prompt_tokens": timings["prompt_n"],
                        "generated_tokens": timings["predicted_n"],
                        "tokens_per_second": timings["predicted_per_second"],
                        "draft_tokens": timings.get("draft_n"),
                        "accepted_draft_tokens": timings.get("draft_n_accepted"),
                    }
                    all_results.append(result)
                    print(json.dumps(result))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    variant_tag = "-".join(name for name, _ in variants)
    summary_path = log_dir / f"repeated_code_lookup_{args.tokens}tok_{variant_tag}.json"
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
