#!/usr/bin/env python3
"""Standardized local quality + throughput benchmark across OpenVINO and GGUF models."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent
LLAMA_SERVER_BIN = ROOT_DIR / "llama.cpp" / "build" / "bin" / "llama-server"
OV_PYTHON_BIN = ROOT_DIR / ".venv-openvino" / "bin" / "python"
OV_SERVER_SCRIPT = ROOT_DIR / "serve_qwen35_openvino.py"
LOG_DIR = ROOT_DIR / "benchmark-logs"


def get_mem_available_gb() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def get_cpu_pkg_temp_c() -> float | None:
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        t_file = zone / "type"
        v_file = zone / "temp"
        if t_file.exists() and v_file.exists() and t_file.read_text().strip() == "x86_pkg_temp":
            return int(v_file.read_text().strip()) / 1000.0
    return None


def wait_cooldown(max_temp_c: float = 90.0, max_wait_s: float = 25.0) -> None:
    start = time.monotonic()
    while time.monotonic() - start < max_wait_s:
        temp = get_cpu_pkg_temp_c()
        if temp is None or temp <= max_temp_c:
            return
        time.sleep(2.0)


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def extract_code_block(text: str) -> str:
    cleaned = strip_thinking(text)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else cleaned


def extract_json_obj(text: str) -> dict[str, Any]:
    cleaned = strip_thinking(text)
    m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


def grade_code_intervals(text: str) -> tuple[bool, str]:
    code = extract_code_block(text)
    test_harness = f"""{code}

assert merge_intervals([]) == []
assert merge_intervals([[1, 3]]) == [[1, 3]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]
assert merge_intervals([[1, 3], [8, 10], [2, 6], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
print("OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test_harness)
        tf_path = Path(tf.name)
    try:
        res = subprocess.run([sys.executable, str(tf_path)], capture_output=True, text=True, timeout=5)
        return res.returncode == 0 and "OK" in res.stdout, res.stderr.strip() or res.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    finally:
        tf_path.unlink(missing_ok=True)


def grade_code_lru(text: str) -> tuple[bool, str]:
    code = extract_code_block(text)
    test_harness = f"""{code}

c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1
assert c.get(3) == 30
assert c.get(4) == 40
c.put(3, 300)
c.put(5, 50)
assert c.get(4) == -1
assert c.get(3) == 300
print("OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test_harness)
        tf_path = Path(tf.name)
    try:
        res = subprocess.run([sys.executable, str(tf_path)], capture_output=True, text=True, timeout=5)
        return res.returncode == 0 and "OK" in res.stdout, res.stderr.strip() or res.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    finally:
        tf_path.unlink(missing_ok=True)


def grade_math_number(expected: int) -> Callable[[str], tuple[bool, str]]:
    def _grader(text: str) -> tuple[bool, str]:
        cleaned = strip_thinking(text)
        m = re.search(r"ANSWER\s*:\s*(-?\d+)", cleaned, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            return val == expected, f"got={val}"
        nums = re.findall(r"-?\d+", cleaned)
        if nums and int(nums[-1]) == expected:
            return True, f"fallback_last={nums[-1]}"
        return False, f"raw={cleaned[-120:]}"

    return _grader


def grade_json_invoice(text: str) -> tuple[bool, str]:
    try:
        obj = extract_json_obj(text)
        ok = (
            "Minh" in str(obj.get("customer", ""))
            and int(obj.get("total_vnd", -1)) == 490000
            and bool(obj.get("urgent")) is True
            and isinstance(obj.get("items"), list)
            and len(obj["items"]) == 2
        )
        return ok, json.dumps(obj, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def grade_json_logs(text: str) -> tuple[bool, str]:
    try:
        obj = extract_json_obj(text)
        codes = obj.get("unique_codes")
        ok = (
            obj.get("service") == "auth-gateway"
            and int(obj.get("error_count", -1)) == 3
            and str(obj.get("highest_severity", "")).upper() == "CRITICAL"
            and codes == ["E429", "E503"]
        )
        return ok, json.dumps(obj, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def grade_vi_logic(text: str) -> tuple[bool, str]:
    cleaned = strip_thinking(text)
    m = re.search(r"ANSWER\s*:\s*([A-Za-zÀ-ỹ]+)", cleaned, re.IGNORECASE)
    if m:
        ans = m.group(1).strip().lower()
        return ans == "chi", f"got={ans}"
    return "chi" in cleaned.lower().splitlines()[-1], f"raw={cleaned[-100:]}"


def grade_vi_rag(text: str) -> tuple[bool, str]:
    cleaned = strip_thinking(text)
    ok = ("138" in cleaned or "137.5" in cleaned or "137,5" in cleaned) and (
        "không đủ" in cleaned.lower() or "khong du" in cleaned.lower() or "không đạt" in cleaned.lower()
    )
    return ok, cleaned[-120:]


@dataclass
class EvalTask:
    task_id: str
    category: str
    prompt: str
    max_tokens: int
    grader: Callable[[str], tuple[bool, str]]


TASKS: list[EvalTask] = [
    EvalTask(
        "code_intervals",
        "code",
        (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping or touching intervals (e.g. [1,4] and [4,5] become [1,5]) "
            "and returns them sorted by start. Return ONLY Python code inside ```python```."
        ),
        256,
        grade_code_intervals,
    ),
    EvalTask(
        "code_lru",
        "code",
        (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (return -1 if missing), and `put(self, key: int, value: int) -> None` "
            "in O(1) time. Return ONLY Python code inside ```python```."
        ),
        320,
        grade_code_lru,
    ),
    EvalTask(
        "math_pipes",
        "math",
        (
            "Vòi A chảy một mình đầy bể trong 6 giờ. Vòi B chảy một mình đầy bể trong 4 giờ. "
            "Mở cả hai vòi cùng lúc trong 1,5 giờ rồi khóa vòi A. Hỏi vòi B phải chảy thêm bao nhiêu phút nữa mới đầy bể? "
            "Trả lời súc tích và kết thúc bằng đúng dòng `ANSWER: <số nguyên>`."
        ),
        512,
        grade_math_number(90),
    ),
    EvalTask(
        "math_combinatorics",
        "math",
        (
            "How many integers from 100 to 999 (inclusive) are divisible by 3 or 5, "
            "but NOT divisible by 15? Be concise and end with exact line `ANSWER: <integer>`."
        ),
        512,
        grade_math_number(360),
    ),
    EvalTask(
        "json_invoice",
        "json",
        (
            "Trích xuất thông tin đơn hàng thành JSON hợp lệ với đúng các key: "
            '`customer` (string), `items` (list các object có `name`, `qty`, `unit_price`), '
            "`total_vnd` (int, tổng tiền sau giảm giá), `urgent` (bool). Chỉ trả về JSON.\n"
            'Tin nhắn: "Anh Minh đặt gấp giao hôm nay: 2 cái bàn phím giá 150000đ/cái và 1 con chuột 220000đ, trừ voucher giảm 30000đ nhé."'
        ),
        256,
        grade_json_invoice,
    ),
    EvalTask(
        "json_logs",
        "json",
        (
            "Parse these 3 log lines into a single JSON object with keys `service` (string), "
            "`error_count` (int), `highest_severity` (one of INFO/WARN/ERROR/CRITICAL), "
            "and `unique_codes` (sorted list of strings). Return JSON only.\n"
            "Logs:\n"
            "2026-11-26T08:01Z ERROR service=auth-gateway code=E503 upstream timeout\n"
            "2026-11-26T08:02Z WARN service=auth-gateway code=E429 rate limited\n"
            "2026-11-26T08:03Z CRITICAL service=auth-gateway code=E503 pool exhausted"
        ),
        220,
        grade_json_logs,
    ),
    EvalTask(
        "vi_logic_order",
        "vietnamese",
        (
            "Năm người An, Bình, Chi, Dũng, Hà xếp thành một hàng dọc từ vị trí 1 (đầu) đến vị trí 5 (cuối). "
            "Biết: (1) Hà đứng ở vị trí 1; (2) An đứng ngay trước Bình; "
            "(3) Chi đứng sau Bình nhưng không đứng cuối hàng; (4) Dũng đứng sau Hà. "
            "Hỏi ai đứng ở vị trí thứ 4? Trả lời ngắn gọn và kết thúc bằng `ANSWER: <Tên>`."
        ),
        220,
        grade_vi_logic,
    ),
    EvalTask(
        "vi_rag_constraint",
        "vietnamese",
        (
            "Đọc đoạn thông tin sau: 'Một mô hình Q4 nặng 5,5 GB cần đọc toàn bộ trọng số cho mỗi token. "
            "Ở tốc độ 25 token/giây, băng thông tối thiểu cần là 5,5 x 25 = 137,5 GB/s (làm tròn 138 GB/s). "
            "Tuy nhiên RAM một thanh trên máy thử nghiệm chỉ đạt tối đa 42 GB/s.'\n"
            "Câu hỏi: Băng thông lý thuyết cần cho 25 tok/s là bao nhiêu và cấu hình RAM này có đủ hay không đủ? "
            "Trả lời đúng 1 dòng theo mẫu: `KQ: <số> GB/s | <đủ hoặc không đủ>`."
        ),
        128,
        grade_vi_rag,
    ),
]


@dataclass
class ModelSpec:
    name: str
    backend: str  # "openvino" or "llama"
    path: Path
    est_ram_gb: float
    extra_args: list[str]
    enable_thinking: bool = False


def build_candidates() -> list[ModelSpec]:
    hf = Path.home() / ".cache" / "huggingface" / "hub"
    specs = [
        ModelSpec(
            "Qwen3.5-4B-OV-INT4-MTP1-NoThink",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-4b-int4",
            3.5,
            ["--assistant-tokens", "1", "--no-thinking"],
            enable_thinking=False,
        ),
        ModelSpec(
            "Qwen3.5-4B-OV-INT4-MTP1-Think",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-4b-int4",
            3.5,
            ["--assistant-tokens", "1"],
            enable_thinking=True,
        ),
        ModelSpec(
            "Phi-4-mini-Q4_K_M",
            "llama",
            hf / "models--bartowski--microsoft_Phi-4-mini-instruct-GGUF/snapshots/7ff82c2aaa4dde30121698a973765f39be5288c0/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            2.6,
            [],
        ),
        ModelSpec(
            "MiniCPM3-4B-Q4_K_M",
            "llama",
            hf / "models--openbmb--MiniCPM3-4B-GGUF/snapshots/816dc79b35f92827e0d2d87aacea3567e49661a8/minicpm3-4b-q4_k_m.gguf",
            2.6,
            [],
        ),
        ModelSpec(
            "Qwen3.5-4B-GGUF-Q2_K-MTP1",
            "llama",
            ROOT_DIR / "models" / "qwen35-4b-mtp-gguf" / "Qwen3.5-4B.Q2_K.gguf",
            2.2,
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
            enable_thinking=False,
        ),
        ModelSpec(
            "Qwen2.5-7B-Q4_K_M",
            "llama",
            hf / "models--bartowski--Qwen2.5-7B-Instruct-GGUF/snapshots/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            4.7,
            [],
        ),
        ModelSpec(
            "Qwen3.5-9B-OV-INT4-MTP2-NoThink",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-9b-int4",
            6.1,
            ["--assistant-tokens", "2", "--no-thinking"],
            enable_thinking=False,
        ),
        ModelSpec(
            "Qwen3.5-9B-OV-INT4-MTP2-Think",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-9b-int4",
            6.1,
            ["--assistant-tokens", "2"],
            enable_thinking=True,
        ),
        ModelSpec(
            "Qwen3.5-4B-U4Head-MTP2",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-4b-u4head",
            3.1,
            ["--assistant-tokens", "2", "--no-thinking"],
            enable_thinking=False,
        ),
        ModelSpec(
            "Qwen3.5-4B-CompactVN-MTP2",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-4b-compact-vn-en",
            2.8,
            ["--assistant-tokens", "2", "--no-thinking"],
            enable_thinking=False,
        ),
        ModelSpec(
            "Qwen3.5-9B-CompactVN-MTP2",
            "openvino",
            ROOT_DIR / "models" / "openvino-qwen35-9b-compact-vn-en",
            4.8,
            ["--assistant-tokens", "2", "--no-thinking"],
            enable_thinking=False,
        ),
    ]
    return specs


def wait_ready(url: str, proc: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise TimeoutError("Server did not become ready in time")


def chat_request(url: str, spec: ModelSpec, task: EvalTask) -> dict[str, Any]:
    max_tok = task.max_tokens * 3 if spec.enable_thinking else task.max_tokens
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": task.prompt}],
        "max_tokens": max_tok,
        "temperature": 0,
        "stream": False,
    }
    if spec.backend == "openvino":
        payload["chat_template_kwargs"] = {"enable_thinking": spec.enable_thinking}
    elif "Qwen3.5" in spec.name and not spec.enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    wall_s = time.perf_counter() - t0
    content = data["choices"][0]["message"]["content"]
    timings = data.get("timings") or {}
    tps = timings.get("predicted_per_second")
    usage = data.get("usage") or {}
    return {
        "content": content,
        "wall_s": wall_s,
        "tps": tps,
        "completion_tokens": usage.get("completion_tokens"),
    }


def evaluate_model(spec: ModelSpec, port: int) -> dict[str, Any]:
    mem_avail = get_mem_available_gb()
    if mem_avail < spec.est_ram_gb + 0.4:
        return {
            "name": spec.name,
            "skipped": True,
            "reason": f"MemAvailable={mem_avail:.2f}GB < est={spec.est_ram_gb + 0.4:.2f}GB",
        }
    if not spec.path.exists():
        return {"name": spec.name, "skipped": True, "reason": f"Missing path {spec.path}"}

    wait_cooldown(max_temp_c=89.0, max_wait_s=20.0)
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"quality_eval_{spec.name}.server.log"
    url = f"http://127.0.0.1:{port}"

    if spec.backend == "openvino":
        cmd = [
            str(OV_PYTHON_BIN),
            str(OV_SERVER_SCRIPT),
            "--model", str(spec.path),
            "--device", "CPU",
            "--threads", "6",
            "--host", "127.0.0.1",
            "--port", str(port),
            *spec.extra_args,
        ]
    else:
        cmd = [
            str(LLAMA_SERVER_BIN),
            "-m", str(spec.path),
            "-t", "6", "-tb", "6",
            "-c", "2048", "-np", "1", "--no-webui", "--jinja",
            "--host", "127.0.0.1", "--port", str(port),
            *spec.extra_args,
        ]

    with log_path.open("w") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            wait_ready(url, proc)
            task_results = []
            for task in TASKS:
                resp = chat_request(url, spec, task)
                passed, detail = task.grader(resp["content"])
                temp_now = get_cpu_pkg_temp_c()
                row = {
                    "task_id": task.task_id,
                    "category": task.category,
                    "passed": passed,
                    "wall_s": round(resp["wall_s"], 2),
                    "tps": round(resp["tps"], 2) if resp["tps"] else None,
                    "tokens": resp["completion_tokens"],
                    "temp_c": temp_now,
                    "detail": detail[:160],
                }
                task_results.append(row)
                print(
                    f"  [{spec.name}] {task.task_id}: {'PASS' if passed else 'FAIL'} "
                    f"({row['tps']} tok/s, {row['wall_s']}s, {temp_now}°C)",
                    flush=True,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    passed_count = sum(1 for r in task_results if r["passed"])
    tps_vals = [r["tps"] for r in task_results if r["tps"] is not None]
    avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0
    avg_wall = sum(r["wall_s"] for r in task_results) / len(task_results)
    return {
        "name": spec.name,
        "skipped": False,
        "passed": passed_count,
        "total": len(TASKS),
        "avg_tps": round(avg_tps, 2),
        "avg_wall_s": round(avg_wall, 2),
        "tasks": task_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="Filter model names by substring")
    parser.add_argument("--port", type=int, default=18099)
    parser.add_argument("--out", type=Path, default=LOG_DIR / "quality_eval_results.json")
    args = parser.parse_args()

    candidates = build_candidates()
    if args.only:
        candidates = [c for c in candidates if any(k.lower() in c.name.lower() for k in args.only)]

    results = []
    for spec in candidates:
        print(f"\n=== Evaluating {spec.name} (est {spec.est_ram_gb} GB) ===", flush=True)
        res = evaluate_model(spec, args.port)
        results.append(res)
        if res.get("skipped"):
            print(f"  SKIPPED: {res['reason']}", flush=True)
        else:
            print(
                f"  SUMMARY {spec.name}: {res['passed']}/{res['total']} passed | "
                f"avg {res['avg_tps']} tok/s | avg {res['avg_wall_s']}s/task",
                flush=True,
            )

    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
