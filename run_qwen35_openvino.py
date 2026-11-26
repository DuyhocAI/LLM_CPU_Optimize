#!/usr/bin/env python3
"""Interactive local Qwen3.5 runner using OpenVINO GenAI with streaming & MTP."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import openvino_genai as ov_genai

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "openvino-qwen35-9b-int4"
DEFAULT_CACHE_DIR = ROOT_DIR / ".ov_cache"
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def get_mem_available_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
    except OSError:
        return None
    return None


def get_cpu_pkg_temp_c() -> float | None:
    try:
        for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
            type_file = zone / "type"
            temp_file = zone / "temp"
            if type_file.exists() and temp_file.exists():
                if type_file.read_text(encoding="utf-8").strip() == "x86_pkg_temp":
                    return int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
    except OSError:
        return None
    return None


def estimate_model_gb(model_dir: Path) -> float:
    total = sum(p.stat().st_size for p in model_dir.glob("*.bin"))
    return total / (1024**3)


def strip_thinking_for_history(text: str) -> str:
    """Keep history compact and prevent unclosed <think> blocks from polluting context."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    if cleaned.startswith("<think>") or cleaned.startswith("Thinking Process:"):
        return "[Response truncated during reasoning]"
    return cleaned


def trim_history(history: list[dict[str, str]], max_turns: int) -> list[dict[str, str]]:
    if max_turns <= 0:
        return history
    has_system = bool(history and history[0].get("role") == "system")
    prefix = history[:1] if has_system else []
    turns = history[1:] if has_system else history
    max_messages = max_turns * 2
    if len(turns) > max_messages:
        turns = turns[-max_messages:]
    return prefix + turns


def build_pipeline(
    model_dir: Path,
    device: str,
    threads: int,
    core_type: str | None,
    disable_hyper_threading: bool,
    assistant_tokens: int,
    cache_dir: Path | None,
) -> ov_genai.VLMPipeline:
    scheduler = ov_genai.SchedulerConfig()
    scheduler.enable_prefix_caching = False

    properties: dict[str, object] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        properties["CACHE_DIR"] = str(cache_dir)

    if device == "CPU":
        properties["INFERENCE_NUM_THREADS"] = threads
        properties["NUM_STREAMS"] = 1
        if core_type:
            properties["SCHEDULING_CORE_TYPE"] = core_type
        if disable_hyper_threading:
            properties["ENABLE_HYPER_THREADING"] = False

    if assistant_tokens > 0:
        draft = ov_genai.draft_model(str(model_dir), device, **properties)
        return ov_genai.VLMPipeline(
            str(model_dir),
            device,
            draft_model=draft,
            scheduler_config=scheduler,
            **properties,
        )
    return ov_genai.VLMPipeline(
        str(model_dir),
        device,
        scheduler_config=scheduler,
        **properties,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Qwen3.5 OpenVINO chat with streaming.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--core-type", choices=("ANY_CORE", "PCORE_ONLY", "ECORE_ONLY"))
    parser.add_argument("--disable-hyper-threading", action="store_true")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--assistant-tokens", type=int, default=2)
    parser.add_argument("--max-history-turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--no-thinking", action="store_true", help="Disable <think> reasoning block for faster replies")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument(
        "--system",
        default="You are a helpful assistant. Answer clearly and accurately.",
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.tokens < 1:
        parser.error("--tokens must be >= 1")
    if args.assistant_tokens < 0:
        parser.error("--assistant-tokens must be >= 0")
    if args.device == "GPU" and (args.core_type or args.disable_hyper_threading):
        parser.error("--core-type and --disable-hyper-threading apply only to --device CPU")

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
            f"[Cảnh báo RAM] MemAvailable={mem_avail:.2f} GiB, model={model_gb:.2f} GiB -> "
            "có thể bị swap làm chậm tốc độ. Nên đóng bớt ứng dụng hoặc dùng bản 4B.",
            file=sys.stderr,
        )

    temp_c = get_cpu_pkg_temp_c()
    if temp_c is not None and temp_c >= 90.0:
        print(f"[Cảnh báo nhiệt] CPU package đang ở {temp_c:.1f}°C, có thể thermal throttle.", file=sys.stderr)

    cache_path = Path(args.cache_dir) if args.cache_dir else None
    t_load = time.perf_counter()
    pipe = build_pipeline(
        model_dir=model_path,
        device=args.device,
        threads=args.threads,
        core_type=args.core_type,
        disable_hyper_threading=args.disable_hyper_threading,
        assistant_tokens=args.assistant_tokens,
        cache_dir=cache_path,
    )
    load_s = time.perf_counter() - t_load

    config = ov_genai.GenerationConfig()
    config.max_new_tokens = args.tokens
    config.apply_chat_template = False
    if args.repetition_penalty != 1.0:
        config.repetition_penalty = args.repetition_penalty
    if args.temperature > 0.0:
        config.do_sample = True
        config.temperature = args.temperature
        config.top_p = args.top_p
    else:
        config.do_sample = False
    if args.assistant_tokens > 0:
        config.num_assistant_tokens = args.assistant_tokens

    tokenizer = pipe.get_tokenizer()
    enable_thinking = not args.no_thinking
    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    mtp_label = f"MTP{args.assistant_tokens}" if args.assistant_tokens > 0 else "no-MTP"
    think_label = "thinking=ON" if enable_thinking else "thinking=OFF"
    print(
        f"{model_path.name} (OpenVINO {args.device}, {mtp_label}, {think_label}, loaded in {load_s:.1f}s). "
        "Lệnh: /exit, /clear, /think"
    )

    while True:
        try:
            user_text = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text == "/exit":
            break
        if user_text == "/clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("Đã xóa hội thoại.")
            continue
        if user_text == "/think":
            enable_thinking = not enable_thinking
            print(f"Chế độ thinking: {'ON' if enable_thinking else 'OFF'}")
            continue

        history.append({"role": "user", "content": user_text})
        prompt_history = trim_history(history, args.max_history_turns)
        prompt = tokenizer.apply_chat_template(
            prompt_history,
            add_generation_prompt=True,
            extra_context={"enable_thinking": enable_thinking},
        )

        print("Trợ lý: ", end="", flush=True)
        chunks: list[str] = []

        def on_token(subword: str) -> bool:
            chunks.append(subword)
            print(subword, end="", flush=True)
            return False

        try:
            result = pipe.generate(prompt, [], [], config, on_token)
        except KeyboardInterrupt:
            print("\n[Đã dừng sinh]")
            history.pop()
            continue

        print()
        raw_answer = result.texts[0] if result.texts else "".join(chunks)
        clean_answer = strip_thinking_for_history(raw_answer)
        history.append({"role": "assistant", "content": clean_answer})
        history = trim_history(history, args.max_history_turns)

        perf = result.perf_metrics
        temp_now = get_cpu_pkg_temp_c()
        temp_str = f" | CPU {temp_now:.0f}°C" if temp_now is not None else ""
        print(
            f"[TTFT: {perf.get_ttft().mean:.0f} ms | "
            f"Speed: {perf.get_throughput().mean:.2f} tok/s | "
            f"Tokens: {perf.get_num_generated_tokens()}{temp_str}]"
        )


if __name__ == "__main__":
    main()
