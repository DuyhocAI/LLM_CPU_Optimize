#!/usr/bin/env python3
"""CPU decode benchmark for Intel's Qwen3.5 AutoRound checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.generation.streamers import BaseStreamer


class TokenTimer(BaseStreamer):
    def __init__(self) -> None:
        self.prompt_seen = False
        self.count = 0
        self.times: list[float] = []

    def put(self, value) -> None:
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        count = int(value.numel())
        self.count += count
        self.times.extend([time.perf_counter()] * count)

    def end(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/autoround-qwen35-9b-int4")
    parser.add_argument("--prompt-file", default="benchmark_prompt.txt")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    model_path = Path(args.model)
    if not model_path.is_absolute() and not model_path.exists():
        model_path = root / model_path
    prompt_path = Path(args.prompt_file)
    if not prompt_path.is_absolute() and not prompt_path.exists():
        prompt_path = root / prompt_path

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype="auto",
        device_map="cpu",
        trust_remote_code=True,
    )
    prompt = prompt_path.read_text(encoding="utf-8")
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt")
    streamer = TokenTimer()
    start = time.perf_counter()
    output = model.generate(
        **inputs,
        max_new_tokens=args.tokens,
        do_sample=False,
        streamer=streamer,
    )
    elapsed = time.perf_counter() - start
    decode_seconds = (
        streamer.times[-1] - streamer.times[0]
        if len(streamer.times) > 1
        else elapsed
    )
    decode_tps = (streamer.count - 1) / decode_seconds if streamer.count > 1 else 0
    print(f"prompt_tokens={inputs.input_ids.shape[-1]}")
    print(f"generated_tokens={streamer.count}")
    print(f"load_and_decode_wall_s={elapsed:.2f}")
    print(f"decode_stream_tok_s={decode_tps:.2f}")
    print(tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
