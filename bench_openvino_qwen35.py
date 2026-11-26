#!/usr/bin/env python3
"""Small reproducible CPU/GPU benchmark for OpenVINO Qwen3.5 INT4 exports."""

from __future__ import annotations

import argparse
from pathlib import Path

import openvino_genai as ov_genai


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/openvino-qwen35-9b-int4")
    parser.add_argument("--draft-model", help="optional separate OpenVINO draft model")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--core-type", choices=("ANY_CORE", "PCORE_ONLY", "ECORE_ONLY"))
    parser.add_argument("--disable-hyper-threading", action="store_true")
    parser.add_argument("--gpu-loop-unrolling", choices=("on", "off"))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--assistant-tokens", type=int, default=0)
    parser.add_argument("--assistant-sweep", type=int, nargs="+", help="run the same prompt for each MTP depth")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--quiet-output", action="store_true")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    args = parser.parse_args()

    prompt = (
        args.prompt_file.read_text()
        if args.prompt_file
        else "Explain why memory bandwidth affects local LLM token generation."
    )
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = args.tokens
    config.do_sample = False
    if args.assistant_tokens:
        config.num_assistant_tokens = args.assistant_tokens

    properties = {}
    if args.device == "CPU":
        properties["NUM_STREAMS"] = 1
        properties["INFERENCE_NUM_THREADS"] = args.threads
    if args.core_type and args.device != "CPU":
        parser.error("--core-type is only supported with --device CPU")
    if args.disable_hyper_threading and args.device != "CPU":
        parser.error("--disable-hyper-threading is only supported with --device CPU")
    if args.gpu_loop_unrolling and args.device != "GPU":
        parser.error("--gpu-loop-unrolling is only supported with --device GPU")
    if args.core_type:
        properties["SCHEDULING_CORE_TYPE"] = args.core_type
    if args.disable_hyper_threading:
        properties["ENABLE_HYPER_THREADING"] = False
    if args.gpu_loop_unrolling:
        properties["GPU_ENABLE_LOOP_UNROLLING"] = args.gpu_loop_unrolling == "on"
    if args.assistant_tokens or args.assistant_sweep:
        scheduler = ov_genai.SchedulerConfig()
        scheduler.enable_prefix_caching = False
        draft_model_path = args.draft_model or args.model
        if args.draft_model and not Path(args.draft_model).is_dir():
            parser.error(f"Draft model directory not found: {args.draft_model}")
        draft = ov_genai.draft_model(draft_model_path, args.device, **properties)
        pipe = ov_genai.VLMPipeline(
            args.model,
            args.device,
            draft_model=draft,
            scheduler_config=scheduler,
            **properties,
        )
    else:
        pipe = ov_genai.VLMPipeline(args.model, args.device, **properties)

    # VLM input API also accepts text-only prompts. Empty image/video lists keep
    # the tested workload identical across repetitions.
    if args.warmup_tokens:
        warmup_config = ov_genai.GenerationConfig()
        warmup_config.max_new_tokens = args.warmup_tokens
        warmup_config.do_sample = False
        warmup_depth = args.assistant_tokens or (args.assistant_sweep[0] if args.assistant_sweep else 0)
        if warmup_depth:
            warmup_config.num_assistant_tokens = warmup_depth
        pipe.generate(prompt, [], [], warmup_config)

    depths = args.assistant_sweep or [args.assistant_tokens]
    for depth in depths:
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = args.tokens
        config.do_sample = False
        if depth:
            config.num_assistant_tokens = depth
        for i in range(args.repetitions):
            result = pipe.generate(prompt, [], [], config)
            perf = result.perf_metrics
            print(f"assistant_tokens={depth}")
            print(f"run={i + 1}")
            print(f"generated_tokens={perf.get_num_generated_tokens()}")
            print(f"prompt_tokens={perf.get_num_input_tokens()}")
            print(f"ttft_ms={perf.get_ttft().mean:.2f}")
            print(f"tpot_ms={perf.get_tpot().mean:.2f}")
            print(f"throughput_tok_s={perf.get_throughput().mean:.2f}")
            if not args.quiet_output:
                print(f"output={result.texts[0] if result.texts else result}")
            if depth and result.extended_perf_metrics:
                sd = result.extended_perf_metrics
                print(f"draft_candidates={sd.get_num_draft_tokens()}")
                print(f"accepted_draft_tokens={sd.get_num_accepted_tokens()}")
                print(f"draft_acceptance_rate={sd.get_draft_acceptance_rate():.4f}")


if __name__ == "__main__":
    main()
