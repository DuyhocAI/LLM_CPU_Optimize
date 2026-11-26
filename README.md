# LLM CPU Optimize (`Qwen3.5` trên Intel Core i5-13500 & 16GB Single-Channel RAM)

Dự án khảo sát, tối ưu hóa và triển khai **LLM local inference service** đạt hiệu năng tối đa trên cấu hình phần cứng giới hạn băng thông bộ nhớ (**CPU Intel Core i5-13500, 16 GB RAM đơn kênh, không GPU rời**).

---

## 1. Bối cảnh & Giới hạn phần cứng

- **CPU:** Intel Core i5-13500 (6 P-core + 8 E-core, 20 luồng, có AVX2 + AVX-VNNI, không AVX-512, L3 Cache 24 MB)
- **RAM:** 16 GB một thanh (Single-Channel) — đo thực tế bằng STREAM 5.10 đạt tối đa **42,1 GB/s** (Copy) và **40,34 GB/s** (Triad) ở 6 luồng
- **iGPU:** Intel UHD Graphics 770 (32 EUs, dùng chung băng thông RAM hệ thống — benchmark thực tế cho thấy **chạy thuần CPU nhanh hơn iGPU**)
- **Hệ điều hành:** Ubuntu 24.04

> Vì decode LLM batch=1 bị ràng buộc trực tiếp bởi băng thông đọc trọng số từ RAM (`Speed ≈ Bandwidth / Active_Bytes * Speculative_Gain`), các tối ưu trong repo tập trung vào **OpenVINO W4A8 AVX-VNNI**, **MTP Speculative Decoding**, **nén tầng đầu/cuối `lm_head` + cắt tỉa từ vựng BPE khép kín**, và **sửa lỗi pipeline hội thoại**.

---

## 2. Các kỹ thuật tối ưu chính đã triển khai

1. **OpenVINO GenAI (`2026.4.1`) + W4A8 AVX-VNNI + MTP (`run_qwen35_openvino.py`):**
   - Nhanh hơn `llama.cpp` khoảng **25–30%** cho kiến trúc hybrid linear-attention của Qwen3.5.
   - Chạy tối ưu ở **6 luồng CPU** (tránh nghẽn đồng bộ E-core và tranh chấp bus RAM ở 14/20 luồng).
2. **Sửa lỗi Double Chat-Template & hỗ trợ `--no-thinking`:**
   - `ov_genai.GenerationConfig` mặc định bật `apply_chat_template=True`, dẫn tới bọc chat-template 2 lần nếu gọi `tokenizer.apply_chat_template(...)` trước. Đặt `config.apply_chat_template = False` cùng `extra_context={"enable_thinking": False}` giúp cắt bỏ chuỗi `<think>` rườm rà khi chat thường, giảm thời gian phản hồi thực tế **hơn 4 lần** (`13,2s` thay vì `58,3s` trên 4B).
3. **BPE Ancestor-Closed Vocabulary Pruning + `U4` `lm_head` (`build_compact_vocab_ov.py`, `optimize_openvino_lm_head.py`):**
   - Phát hiện tầng `lm_head` (`[248320, H]`) lưu ở `U8` chiếm tới **606 MiB** trên 4B (~25,5% toàn model) và **970 MiB** trên 9B.
   - Nén `lm_head` và `mtp_model.down_proj` từ `U8` xuống `U4` (group-128), đồng thời cắt gọn từ vựng về **140.000 token** giữ trọn **100% toàn bộ token tiếng Việt + ASCII + Code + ký tự điều khiển** (đầy đủ BPE merge cha), giữ nguyên `MatMul` là node cuối `logits` để **`MTP` chạy gốc 100%**:
     - `Qwen3.5-4B-CompactVN`: `language_model.bin` giảm từ `2377,3 MiB` $\to$ **`1947,9 MiB`**; `text_embeddings.bin` giảm từ `606,7 MiB` $\to$ **`342,1 MiB`**; `mtp_model.bin` giảm từ `70,6 MiB` $\to$ **`59,8 MiB`**.
     - `Qwen3.5-9B-CompactVN`: `language_model.bin` giảm từ `4401 MiB` $\to$ **`3714,3 MiB`**; `text_embeddings.bin` giảm từ `970 MiB` $\to$ **`547,1 MiB`**.
4. **OpenAI-Compatible HTTP Service (`serve_qwen35_openvino.py`):**
   - Dùng Python stdlib `ThreadingHTTPServer` (không thêm dependency), hỗ trợ `/v1/chat/completions` (SSE `stream: true` & JSON thường), `/v1/models`, `/health` (telemetry RAM trống & nhiệt CPU `x86_pkg_temp`), `/completion`, có `threading.Lock` bảo vệ pipeline và tự hủy khi client ngắt kết nối.

---

## 3. Kết quả Benchmark (Chất lượng + Tốc độ thực tế)

### Bộ đánh giá chuẩn hóa 8 tác vụ (`eval_local_quality.py`)
Gồm: 2 bài Python Coding (chạy unit test), 2 bài Toán lập luận, 2 bài trích xuất JSON chuẩn schema, 2 bài Logic & RAG tiếng Việt.

| Mô hình / Cấu hình (`6 luồng CPU`, `--no-thinking`) | Điểm (8 bài) | Tốc độ decode TB | Đỉnh | Thời gian/bài TB |
|---|---:|---:|---:|---:|
| **Qwen3.5-4B-CompactVN (`MTP2`)** | **6/8** | **20,41 tok/s** | **23,45 tok/s** | **11,93s** |
| Qwen3.5-4B OpenVINO INT4 gốc (`MTP1`) | 5/8 | 16,82 tok/s | 18,05 tok/s | 13,23s |
| Qwen3.5-4B OpenVINO INT4 (`Thinking ON`) | 3/8 | 15,67 tok/s | 16,41 tok/s | 58,31s |
| **Qwen3.5-9B OpenVINO INT4 gốc (`MTP2`)** | **7/8** | 10,81 tok/s | 13,23 tok/s | 23,96s |
| **Qwen3.5-9B-CompactVN (`MTP2`)** | 5/8 | **12,75 tok/s** | **15,73 tok/s** | 21,20s |
| `Qwen2.5-7B-Instruct` Q4_K_M (`llama.cpp`) | 4/8 | 8,61 tok/s | 8,71 tok/s | 18,13s |
| `Phi-4-mini-instruct` Q4_K_M (`llama.cpp`) | 3/8 | 14,61 tok/s | 15,55 tok/s | 11,55s |
| `MiniCPM3-4B` Q4_K_M (`llama.cpp`) | 2/8 | 11,39 tok/s | 12,35 tok/s | 19,97s |

*Lưu ý khi sinh văn bản tiếng Việt mở dài 256 token trong điều kiện CPU bị thermal throttle (100°C): `4B-CompactVN-MTP2` đo được **14,53 tok/s** so với `4B` gốc **14,09 tok/s**, và `9B-CompactVN-MTP2` đạt **11,96 tok/s**. Xem chi tiết toàn bộ các thử nghiệm (`llama.cpp`, `ik_llama.cpp`, `Vulkan`, `UHD 770`, `BitForge`, `AutoRound`, `n-gram lookup`, `35B-A3B`) tại [BENCHMARK.md](BENCHMARK.md) và [BAO_CAO_TOI_UU_LLM_LOCAL.md](BAO_CAO_TOI_UU_LLM_LOCAL.md).*

---

## 4. Cấu trúc các tệp chính

- `run_qwen35_openvino.py` — CLI chat tương tác OpenVINO (streaming, `--no-thinking`, `/think`, `CACHE_DIR`, cảnh báo RAM/nhiệt).
- `serve_qwen35_openvino.py` — HTTP API server chuẩn OpenAI (`/v1/chat/completions`, `/v1/models`, `/health`, `/completion`).
- `run_qwen35_fast20.sh` — Script chạy nhanh `Qwen3.5-4B-CompactVN-MTP2` (**~20,4 tok/s TB**).
- `run_qwen35_openvino_cpu.sh` / `run_qwen35_openvino_gpu.sh` — Script chạy `Qwen3.5-9B` trên CPU / UHD 770.
- `run_qwen35_service.sh` & `qwen35-local.service` — Launcher và systemd user unit cho HTTP service.
- `build_compact_vocab_ov.py` & `optimize_openvino_lm_head.py` — Công cụ nén `lm_head` `U4` và cắt gọn từ vựng BPE khép kín giữ 100% tiếng Việt/Anh/Code.
- `eval_local_quality.py` — Bộ benchmark tự chấm điểm chất lượng + tốc độ trên 8 tác vụ thực tế.
- `bench_*.py` / `bench_*.sh` & `benchmark-logs/` — Các script và log benchmark đối chứng.

---

## 5. Hướng dẫn sử dụng nhanh

### Chuẩn bị môi trường OpenVINO
```bash
python3 -m venv .venv-openvino
.venv-openvino/bin/pip install openvino==2026.4.1 openvino-genai==2026.4.1.0 openvino-tokenizers==2026.4.1.0 huggingface_hub numpy
```

Tải model OpenVINO INT4 vào `models/`:
```bash
.venv-openvino/bin/hf download OpenVINO/Qwen3.5-9B-int4-ov --local-dir models/openvino-qwen35-9b-int4
.venv-openvino/bin/hf download OpenVINO/Qwen3.5-4B-int4-ov --local-dir models/openvino-qwen35-4b-int4
```

(Tùy chọn) Tạo bản tối ưu tốc độ `CompactVN` (giữ 100% tiếng Việt + Anh + Code, nén `lm_head` sang `U4`):
```bash
.venv-openvino/bin/python build_compact_vocab_ov.py \
  --src models/openvino-qwen35-4b-int4 \
  --dst models/openvino-qwen35-4b-compact-vn-en \
  --max-vocab 140000
```

### Chạy Chat CLI
- **Bản nhanh (`4B-CompactVN-MTP2`, ~20,4 tok/s TB):**
  ```bash
  ./run_qwen35_fast20.sh
  ```
- **Bản chất lượng cao (`9B` gốc `MTP2`, 7/8 điểm, ~10,8 tok/s):**
  ```bash
  ./run_qwen35_openvino_cpu.sh --no-thinking
  ```

### Chạy HTTP OpenAI-Compatible Service (Port `8080`)
```bash
./run_qwen35_service.sh --model models/openvino-qwen35-4b-compact-vn-en --no-thinking
```

Kiểm tra nhanh API:
```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Giải thích ngắn gọn memory-bound trong LLM."}],"stream":false}'
```

Cài làm `systemd --user` service chạy nền:
```bash
mkdir -p ~/.config/systemd/user
cp qwen35-local.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now qwen35-local.service
```

### Chạy lại bộ Benchmark Chất lượng + Tốc độ
```bash
.venv-openvino/bin/python eval_local_quality.py --only Qwen3.5-4B-CompactVN-MTP2 Qwen3.5-9B-OV-INT4-MTP2-NoThink
```
