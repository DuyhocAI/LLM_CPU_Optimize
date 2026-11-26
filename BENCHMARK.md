# Báo cáo tối ưu và benchmark LLM local

**Máy thử:** Intel Core i5-13500, RAM 16 GB một thanh, Intel UHD 770.  
**Mục tiêu:** chạy model local có chất lượng gần Qwen3.5-9B, hướng tới 25 token/giây. Không tính phương án nâng RAM.  
**Kết luận ngắn:** đã thử nhiều runtime, lượng tử hóa và speculative decoding. Tốc độ tốt nhất cho câu hỏi tổng quát là **Qwen3.5-4B INT4 + MTP1, 16,63 tok/s**; Qwen3.5-9B tốt nhất đạt khoảng **10,2 tok/s**. Mức 25 tok/s chỉ đạt trong bài hoàn thành chuỗi code lặp chính xác, không phải chat tự do. Vì vậy hiện chưa đạt đồng thời hai yêu cầu tốc độ và chất lượng gần 9B.

## 1. Môi trường và cách đo

- Ubuntu 24.04; CPU có 14 lõi (6 P-core + 8 E-core), 20 luồng; RAM 16 GB một thanh theo thông tin người dùng.
- Build `llama.cpp` Release, bật `GGML_NATIVE`, AVX-VNNI và CPU repacking. Đã build thêm `ik_llama.cpp` để đối chiếu.
- Runtime thứ hai là OpenVINO GenAI 2026.4.1, chạy các model INT4 chuyển đổi sẵn.
- Bổ sung Intel GPU Compute Runtime 26.35.39758.10 và IGC 2.41.5, giải nén trong `.localdeps` và xác minh SHA-256 theo release Intel; không cài gói hệ thống.
- Các tốc độ dưới đây là tốc độ decode, đơn vị token/giây. Kết quả phụ thuộc prompt, độ dài context, số luồng và runtime. Chỉ so sánh các dòng có cùng điều kiện.
- Các benchmark tốc độ không tự chứng minh chất lượng đầu ra. Chưa chạy bộ đánh giá chất lượng local thống nhất cho tất cả lượng tử hóa/model.

## 2. Tóm tắt kết quả chính

| Cấu hình | Bài đo | Tốc độ | Đánh giá |
|---|---|---:|---|
| Qwen3.5-9B INT4 + MTP2, OpenVINO CPU, 6 luồng | Prompt tiếng Việt tổng quát, warm-up, 3 lượt | **10,19** | Tốt nhất đã đo cho 9B trên hỏi đáp tổng quát |
| Qwen3.5-9B INT4 + MTP2, OpenVINO UHD 770 | Cùng prompt, 3 lượt | **9,07** | iGPU hoạt động nhưng chậm hơn CPU |
| Qwen3.5-4B INT4 + MTP1, OpenVINO CPU, 6 luồng | Prompt tổng quát, 4 lượt cân bằng | **16,63** | Nhanh nhất cho hỏi đáp tổng quát; model nhỏ hơn 9B |
| Qwen3.5-9B Q4_0 + MTP2, llama.cpp CPU, 6 luồng | Prompt benchmark 486 token, context 4096 | **8,2** | Tăng so với baseline cùng prompt, 7,3 |
| Qwen3.5-35B-A3B IQ2_XS, llama.cpp CPU, 6 luồng | Prompt 512 token / sinh 128 | **12,65 ± 0,35** | MoE không đạt 25 tok/s; chất lượng lượng tử chưa chấm |
| Qwen3.5-4B INT4 + MTP2, OpenVINO UHD 770 | Prompt tổng quát, warm-up, 3 lượt | **14,13** | GPU được nhận, nhưng chậm hơn CPU 4B (16,52) |
| Qwen3.5-9B Q4_0 + `ngram-map-k4v` | Sinh tiếp 80 dòng code giống hệt nhau | **26,98 trung bình** | Vượt 25 chỉ ở tác vụ lặp chính xác |

**Diễn giải:** nếu ưu tiên giữ chất lượng gần 9B, cấu hình thực tế nhất hiện tại là Qwen3.5-9B OpenVINO INT4 + MTP2, khoảng 10 tok/s. Nếu chấp nhận giảm kích thước model, Qwen3.5-4B đạt khoảng 16,5 tok/s nhưng chưa gần mục tiêu 25 và không ngang 9B theo các điểm model card.

## 3. Những phương án đã triển khai và thử

### Runtime và cấu hình CPU

- Build và benchmark `llama.cpp`; build thêm `ik_llama.cpp` để so sánh. Trong các phép đo hiện có, `ik_llama.cpp` đạt 6,02 ± 0,11 tok/s với Qwen3.5-9B Q4_K_M, thấp hơn upstream `llama.cpp`.
- Build thêm một `llama.cpp` riêng với GCC 13 và `GGML_LTO=ON`, giữ nguyên native/AVX-VNNI/repacking/OpenMP. So với build thường cùng model/prompt/số luồng, decode 7,58 ± 0,03 so với 7,48 ± 0,04 tok/s; LTO không cải thiện tốc độ, nên build thường vẫn là lựa chọn.
- Build thêm biến thể `GGML_OPENMP=OFF`, giữ các cờ CPU khác. Với Qwen3.5-9B Q4_0, `llama-bench` đo 7,96 ± 0,05 và 7,98 ± 0,18 tok/s qua hai đợt, so với 7,58 ± 0,03 và 7,61 ± 0,07 của build OpenMP. Tuy nhiên với llama-server + MTP2 trên prompt cố định, OpenMP đạt trung bình 6,78 tok/s và OpenMP-off 6,77; không có lợi ích trên cấu hình speculative đang dùng.
- Quét số luồng CPU, Flash Attention, polling, KV cache và affinity. Sáu luồng thường nhanh nhất; tăng lên 8–20 luồng không giúp decode ổn định.
- Thử ghim tiến trình vào P-core bằng `taskset`, đồng thời chọn `PCORE_ONLY`/tắt SMT trong OpenVINO. Không thấy mức tăng ổn định.
- Đo RAM bằng STREAM 5.10: Triad đạt 40,34 GB/s với 6 luồng, 31,54 với 14 luồng và 31,07 với 20 luồng. Đây là phép đo băng thông tổng hợp, không phải thông lượng đọc model thực tế.
- Bổ sung Intel OpenCL/Level Zero userspace runtime vào workspace, xác minh checksum, giải nén không dùng quyền quản trị. OpenCL và OpenVINO nhận Intel UHD Graphics 770.
- OpenVINO báo UHD 770 có 32 execution units; thiết lập hiện tại là `PERFORMANCE_HINT=LATENCY`, một stream, FP16 inference precision, loop unrolling bật mặc định.
- Không thay đổi governor/THP cấp hệ thống do thao tác quản trị không được cấp quyền. Trạng thái quan sát: governor `powersave`, THP `madvise`; CPU có lúc lên khoảng 4,5 GHz.
- Khi chạy benchmark CPU kéo dài, cảm biến package đọc 89–92°C; các lượt sau giảm dần từ khoảng 7,0 xuống 6,5 tok/s ở cả hai build MTP. Đây là lý do không kết luận từ một lượt đơn lẻ; governor/frequency không bị thay đổi.

### Lượng tử hóa và model thay thế

- Qwen3.5-9B `Q4_K_M`, `Q4_0`, `Q2_K`, `IQ2_XS`, `IQ3_S` đã được đo bằng `llama-bench`.
- Qwen3.5-4B Q4_K_M và OpenVINO INT4 đã chạy; ngoài ra đã thử Phi-4-mini, MiniCPM3-4B, Qwen2.5-7B và Qwen3.5-35B-A3B MoE IQ2_XS.
- Các model nhỏ/compact không tự động nhanh hơn đáng kể trên cấu hình này. Chưa có bài đánh giá chất lượng local đồng nhất để kết luận model nào thay thế 9B được.
- Qwen3.5-4B nhanh nhất trong nhóm model hỏi đáp đã đo, nhưng model card Qwen công bố điểm thấp hơn Qwen3.5-9B trên MMLU-Pro (79,1 so với 82,5), GPQA Diamond (76,2 so với 81,7) và LiveCodeBench v6 (55,8 so với 65,6).

### Speculative decoding

- Thử MTP tích hợp với OpenVINO và `llama.cpp`. MTP2 có lợi trên prompt tổng quát; tăng depth lên 3/4 không giúp.
- Tải thêm bản cộng đồng [Qwen3.5-4B-MTP-GGUF](https://huggingface.co/prithivMLmods/Qwen3.5-4B-MTP-GGUF) để đo speculative decoding bằng `llama.cpp` trên đúng target 4B. Với prompt 151 token, sinh 128 token, 6 luồng, baseline Q4_K_M trung bình 12,58 tok/s; MTP1 đạt 14,58 (tăng 15,9%, chấp nhận 55/71 draft); MTP2 đạt 12,55 (chấp nhận 70/114). Đây là phép so sánh cân bằng 3 lượt/depth, nhưng không đạt 25 tok/s. Chưa đánh giá chất lượng riêng của bản MTP cộng đồng.
- Tải thêm biến thể Q2_K MTP cùng repo (xấp xỉ 1,96 GB). Một smoke test với cùng prompt, llama.cpp, 6 luồng và MTP depth 1 đo được 14,75 tok/s trong 100 token đầu; lượt chạy bị ngắt khi CPU package chạm 100°C, trước khi hoàn tất 128 token và các lần lặp. Ghi nhận này không phải benchmark ổn định và không đủ để kết luận Q2_K nhanh hơn Q4_K_M. Log: [Q2_K MTP smoke bị ngắt](benchmark-logs/llama_server_Qwen3.5-4B.Q2_K_mtp1_q2k_mtp1_t6.log). Model tải tại `models/qwen35-4b-mtp-gguf/Qwen3.5-4B.Q2_K.gguf`.
- Thử draft rời Qwen3.5-0.8B Q4_K_M với target 4B, target 6 luồng/draft 2 luồng. Depth 1 đạt 9,03 ± 0,46 tok/s qua 3 lượt, tỷ lệ chấp nhận 44/63 (~69,8%); chậm hơn baseline. Một lượt depth 4 / 64 token đạt 10,24 tok/s và chấp nhận 38/63; chưa đủ để coi là cải thiện.
- Quét OpenVINO 9B MTP depth 1–4. Bài cân bằng 4 lượt cho depth 1 trung bình 10,15 tok/s, depth 2 đạt 10,29; chênh lệch nhỏ, giữ MTP2 làm mặc định. Depth 4 giảm rõ.
- Đo MTP1 trên OpenVINO 4B rồi chạy sweep cân bằng MTP1/2 cùng phiên, 4 lượt mỗi depth. MTP1 đạt trung bình 16,63 tok/s; MTP2 đạt 16,29. MTP1 nhỉnh hơn khoảng 2% trong lượt đối chứng, vẫn còn xa 25 tok/s.
- Thử draft model rời, EAGLE3 và DFlash. Có cấu hình nhanh hơn trên prompt lặp, nhưng không có cấu hình nào cải thiện ổn định câu hỏi tổng quát. Build đang dùng không có EAGLE-2; đã thử EAGLE-3 tương thích thay thế.
- Thử MTP rời cho Qwen3.5-35B-A3B. Depth 1/2 lần lượt đạt 8,74/8,61 tok/s so với baseline 12,10 trên cùng prompt; draft làm chậm.
- Thử n-gram lookup. `ngram-mod` đạt tối đa 19,18 tok/s trên chuỗi lặp; `ngram-map-k4v` đạt trung bình 26,98 tok/s trên 80 dòng `print("hello")` lặp chính xác. Đây là đặc tính của bài lookup, không thể suy rộng sang chat/code thông thường.

### UHD 770 và các runtime khác

- Đã build backend Vulkan và thử offload UHD 770. Qwen3.5-4B partial/full offload trong phép đo có được đạt 6,20 tok/s; thử Qwen3.5-9B full offload gặp lỗi `device lost`. Một phép partial offload 9B đạt 5,32 tok/s, thấp hơn CPU.
- Trước khi bổ sung runtime Intel, OpenVINO GPU plugin chỉ liệt kê CPU. Sau khi giải nén Intel Compute Runtime/IGC trong workspace, OpenCL và OpenVINO nhận UHD 770; đã đo OpenVINO GPU thực tế. GPU không vượt tốc độ CPU trong các phép đo này.
- Kiểm tra cấu hình OpenVINO: chế độ mặc định là latency với một stream. Nhiều stream phù hợp nhiều request đồng thời; với một chuỗi sinh tuần tự không có bằng chứng nó tăng tok/s. Đã thử tắt `GPU_ENABLE_LOOP_UNROLLING`; tốc độ gần như không đổi.
- Đo bổ sung MTP1/2 cho model 4B trong cùng phiên: MTP1 trung bình 16,63 tok/s, MTP2 16,29 tok/s. Chênh lệch nhỏ, nhưng MTP1 là cấu hình 4B nhanh nhất đã đo.
- Thử dùng [Qwen3.5-0.8B INT4 OpenVINO](https://huggingface.co/OpenVINO/Qwen3.5-0.8B-int4-ov) làm draft rời cho Qwen3.5-4B. OpenVINO nhận artifact MTP của 0.8B và báo hidden size 1024 không khớp target 2560. Bỏ artifact MTP trong bản sao draft thì target `VLMPipeline` vẫn từ chối speculative decoding vì model có embeddings. Ghép text embedding IR với language-model IR thành text-only IR nhưng `LLMPipeline` không chấp nhận shape `position_ids` của Qwen3.5. Không thu được tốc độ từ draft rời; log giữ các lỗi cụ thể.
- Đã thử Intel AutoRound INT4 trên CPU: 0,92 tok/s do các phần linear-attention rơi về PyTorch fallback, không có fast path phù hợp.
- Khảo sát và build thêm [BitForge / Project Zero](https://github.com/sherwin-casem/BitForge), một engine C tối ưu BitNet/ternary GGUF. Build Release thành công trên i5-13500, commit `0817f965`. Repo công bố 35,79 tok/s với BitNet 2B trên i5-11300H có AVX-512 VNNI; máy đang thử không có AVX-512, chỉ có AVX2/AVX-VNNI.
- Thử nạp Qwen3.5-9B Q4_K_S bằng BitForge: model bị từ chối vì loader yêu cầu tensor `blk.0.ffn_gate.weight` ở Q2_0 nhưng file là Q4_K. Do đó repo này không thay được runtime Qwen3.5-9B Q4_K thông thường.
- Chuyển BitNet b1.58-2B-4T chính chủ sang định dạng native của BitForge và chuyển tokenizer. Smoke test tiếng Anh sinh đúng “Paris”, sau đó lặp nội dung. Đo một lượt với head BF16: 14,49 tok/s (6 luồng, 81 token). Đo một lượt với head INT4 trên prompt tổng quát tiếng Việt: 13,59 tok/s (6 luồng, 129 token), đầu ra lặp “Câu/Cua” và nhiệt package lên 100°C; không dùng lượt này làm kết quả chất lượng hay tốc độ ổn định. BitNet 2B cũng nhỏ hơn đáng kể và không đại diện cho chất lượng gần 9B.

## 4. Bảng benchmark chi tiết

### Qwen3.5-9B và 4B

| Model / runtime | Điều kiện | Tốc độ decode |
|---|---|---:|
| 9B Q4_K_M, llama.cpp CPU | p512/tg128, 6 luồng, Flash Attention off | 6,95 ± 0,07 |
| 9B Q4_K_M, llama.cpp CPU | cùng bài, 14 luồng | 6,46 ± 0,13 |
| 9B Q4_K_M, llama.cpp CPU | cùng bài, 20 luồng | 5,80 ± 0,25 |
| 9B Q4_K_M, ghim P-core | p512/tg128, 6 luồng | 6,36 ± 0,10 |
| 9B Q4_0, llama.cpp CPU | p512/tg128, 6 luồng | 7,31 ± 0,05 |
| 9B Q4_0, llama.cpp GCC/OpenMP và GCC/OpenMP-off | p512/tg128, 6 luồng, hai đợt xác nhận | 7,58 / 7,61 và 7,96 / 7,98 |
| 9B Q4_0, llama.cpp GCC thường / GCC LTO | Cùng lệnh p512/tg128, 6 luồng, 3 lượt | 7,58 ± 0,03 / 7,48 ± 0,04 |
| Cùng phép đo, prefill prompt 512 token | GCC thường / GCC LTO | 32,43 ± 1,21 / 29,56 ± 0,40 |
| 9B Q2_K, llama.cpp CPU | p512/tg128, 6 luồng | 8,40 ± 0,31 |
| 9B IQ2_XS / IQ3_S, llama.cpp CPU | p512/tg128, 6 luồng | 5,74 ± 0,36 / 4,03 ± 0,31 |
| 9B INT4, OpenVINO CPU | Prompt tổng quát 160 token, 6 luồng, 3 lượt sau warm-up | 7,56 / 7,57 / 7,45 |
| 9B INT4 + MTP2, OpenVINO CPU | Cùng prompt và điều kiện | 10,18 / 10,53 / 9,86 |
| 9B INT4, OpenVINO UHD 770 | Cùng prompt 160 token, warm-up 16, sinh 128 | 8,00 / 7,95 |
| 9B INT4 + MTP2, OpenVINO UHD 770 | Cùng prompt/điều kiện, 3 lượt | 9,09 / 8,91 / 9,22 |
| 9B INT4 + MTP2, OpenVINO UHD 770, loop unrolling tắt | Cùng prompt/điều kiện, 3 lượt | 9,05 / 9,15 / 9,21 |
| 9B Q4_0, llama.cpp CLI | Prompt 486 token, context 4096, 6 luồng | 7,3 |
| 9B Q4_0 + MTP2, llama.cpp CLI | Cùng prompt và điều kiện | 8,2 |
| 9B Q4_0 + MTP2, llama-server GCC/OpenMP | Prompt 476 token, sinh 128, context 4096, 6 luồng; 3 lượt | 7,02 / 6,83 / 6,48 (TB 6,78) |
| 9B Q4_0 + MTP2, llama-server GCC/OpenMP-off | Cùng prompt và điều kiện, 3 lượt | 6,87 / 6,90 / 6,52 (TB 6,77) |
| 4B INT4, OpenVINO CPU | Prompt tổng quát, 6 luồng, 3 lượt | 12,69 / 12,66 / 12,55 |
| 4B INT4 + MTP2, OpenVINO CPU | Cùng prompt và điều kiện | 16,47 / 16,51 / 16,58 |
| 4B INT4 + MTP1, OpenVINO CPU | Cùng prompt; MTP1/2 cùng phiên, 4 lượt | 17,38 / 16,21 / 16,65 / 16,26 (TB 16,63) |
| 4B INT4 + MTP2, OpenVINO CPU | Cùng phiên đối chứng, 4 lượt | 16,30 / 16,61 / 16,05 / 16,20 (TB 16,29) |
| 4B INT4 + MTP2, OpenVINO UHD 770 | Cùng prompt 160 token, warm-up 16, sinh 128, 3 lượt | 14,14 / 14,07 / 14,17 |
| 4B INT4 + MTP3 / MTP4, OpenVINO CPU | Cùng bài; trung bình mỗi depth | 15,52 / 13,62 |
| 4B Q4_K_M, llama.cpp, bản có MTP head | Prompt 151 token, sinh 128, 6 luồng, 3 lượt | 12,58 ± 0,39 |
| Cùng model, llama.cpp MTP1 | Cùng điều kiện; chấp nhận 55/71 draft | 14,58 ± 0,73 |
| Cùng model, llama.cpp MTP2 | Cùng điều kiện; chấp nhận 70/114 draft | 12,55 ± 0,14 |
| 4B Q2_K MTP1, llama.cpp | Smoke test 100 token đầu, sau đó ngắt do package 100°C; một lượt | 14,75* |
| Cùng target, draft Qwen3.5-0.8B Q4_K_M, depth 1 | Target 6 luồng, draft 2 luồng, prompt 151 / sinh 128, 3 lượt; chấp nhận 44/63 | 9,03 ± 0,46 |

`p512/tg128` nghĩa là prompt 512 token, sinh tối đa 128 token. Các phép CLI/OpenVINO không phải lúc nào cũng dùng cùng prompt với `llama-bench`, nên không gộp thành một so sánh trực tiếp.

`*` Smoke test bị ngắt trước khi đủ 128 token và không có lần lặp; chỉ ghi nhận, không dùng để xếp hạng hiệu năng.

### Các model/runtime đối chứng

| Model / runtime | Điều kiện | Tốc độ decode |
|---|---|---:|
| BitNet b1.58-2B-4T, BitForge native, BF16 head | i5-13500, 6 luồng, smoke 81 token tiếng Anh, 1 lượt | 14,49 |
| BitNet b1.58-2B-4T, BitForge native, INT4 head | i5-13500, 6 luồng, prompt tiếng Việt, 129 token, 1 lượt; đầu ra lặp và package chạm 100°C | 13,59* |
| Phi-4-mini Q4_K_M, llama.cpp CPU | p512/tg128, 6 luồng | 11,93 ± 0,14 |
| MiniCPM3-4B Q4_K_M, llama.cpp CPU | p512/tg128, 6 luồng | 11,00 ± 0,48 |
| Qwen2.5-7B Q4_K_M, llama.cpp CPU | p512/tg128, 6 luồng | 7,77 ± 0,35 |
| Qwen3.5-35B-A3B IQ2_XS, llama.cpp CPU | p512/tg128, 6 luồng | 12,65 ± 0,35 |
| 35B-A3B IQ2_XS + MTP rời, depth 1/2 | Prompt tổng quát cố định, 3 lượt/depth | 8,74 / 8,61 (baseline 12,10) |
| 9B AutoRound INT4, Transformers CPU | Prompt 486 token, sinh 128 | 0,92 |
| 4B Q4_K_M, Vulkan UHD 770 | Một phép đo, prompt 512/sinh 128 | 6,20 |
| 9B Q4_0, ik_llama.cpp CPU | 6 luồng, prompt ngắn/sinh 128 | 6,02 ± 0,11 |

`*` Lượt INT4 chỉ ghi nhận số do runner in ra; không coi là tốc độ ổn định vì máy nóng đến 100°C và nội dung sinh bị lặp. Hai phép BitNet dùng prompt khác nhau, không so trực tiếp để kết luận INT4 chậm hơn BF16.

### RAM và cache

| Phép đo | Kết quả |
|---|---:|
| STREAM Triad, 6 / 14 / 20 luồng | 40,34 / 31,54 / 31,07 GB/s |
| Qwen3.5-9B Q4_0, KV f16/f16 | 7,39 ± 0,20 tok/s |
| Cùng model, KV q8_0/q8_0 | 7,07 ± 0,14 tok/s |
| Cùng model, KV q4_0/q4_0 | 6,88 ± 0,16 tok/s |

KV lượng tử hóa không tăng tốc ở prompt ngắn trong phép đo này; hữu ích hơn khi cần giảm dung lượng cache/tăng context.

## 5. Repo và hướng đã khảo sát

- [`llama.cpp`](https://github.com/ggml-org/llama.cpp): speculative decoding, MTP, n-gram lookup, Vulkan. Đã build và chạy benchmark các tính năng tương thích.
- [OpenVINO Qwen3.5-9B INT4](https://huggingface.co/OpenVINO/Qwen3.5-9B-int4-ov) và [Qwen3.5-4B INT4](https://huggingface.co/OpenVINO/Qwen3.5-4B-int4-ov): đã tải/chạy CPU; là kết quả nhanh nhất đã đo cho các model 9B và 4B tương ứng.
- [Qwen3.5-9B imatrix GGUF](https://huggingface.co/mradermacher/Qwen3.5-9B-i1-GGUF): đã đo IQ2_XS/IQ3_S; chậm hơn Q4_0 trên máy này.
- [Intel AutoRound](https://github.com/intel/auto-round): đã thử; fallback linear-attention làm tốc độ thấp.
- [Intel Compute Runtime](https://github.com/intel/compute-runtime/releases): dùng runtime 26.35.39758.10 và IGC 2.41.5 trong workspace. Intel liệt kê Alder Lake/Raptor Lake là platform được hỗ trợ; gói đã được xác minh checksum. UHD 770 xuất hiện ở OpenCL và OpenVINO. Không cài đặt hay thay đổi package hệ thống.
- [BitForge / Project Zero](https://github.com/sherwin-casem/BitForge): đã build ở `external-bitforge` và thử loader với Qwen3.5-9B Q4_K_S cùng BitNet b1.58-2B-4T. Qwen3.5 Q4_K không tương thích với loader Qwen35 ternary của repo; BitNet 2B chạy được nhưng không đạt tốc độ mục tiêu trong phép đo local và đầu ra tiếng Việt kém. Repo tự báo 35,79 tok/s trên i5-11300H với AVX-512 VNNI; không thể suy ra số đó cho i5-13500 không có AVX-512.
- [Microsoft BitNet chính chủ](https://github.com/microsoft/BitNet): repo hiện hỗ trợ BitNet-b1.58-2B-4T (2,4B) với kernel I2_S trên x86 AVX2; mô tả thêm các kernel CPU song song/tiling. Đã clone vào `external-bitnet` (commit `0b341e5`, llama.cpp submodule `390c30775`) và cấu hình build GCC 13. Build chưa hoàn tất: build 2 job đạt 99°C; build 1 job pin E-core với duty cycle khoảng 40% chạm 99°C ở khoảng 32%; thử duty cycle 25% kích hoạt ngưỡng dừng ở 92°C. Chưa tạo binary hay có phép đo local; log ở `external-bitnet/build-gcc/bitnet_build.log`. Cần nhiệt độ vận hành thấp hơn trước khi có thể tiếp tục build/benchmark.
- [Thuộc tính hiệu năng GPU của OpenVINO](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html): đã đọc danh sách properties từ runtime; tắt loop unrolling cho kết quả gần như mặc định.
- [DFlash Qwen3.5-9B](https://huggingface.co/BelleBall123/Qwen3.5-9B-DFlash-GGUF), [DFlash Qwen3.5-35B-A3B](https://huggingface.co/Anbeeld/Qwen3.5-35B-A3B-DFlash-GGUF), và [EAGLE3 Qwen3.5-9B](https://huggingface.co/dobriak/Eagle3-Qwen3.5-9B): đã thử draft tương thích; không có lợi ích ổn định cho câu hỏi tổng quát trên CPU.
- [Qwen3.5-0.8B INT4 OpenVINO](https://huggingface.co/OpenVINO/Qwen3.5-0.8B-int4-ov): đã thử làm draft độc lập cho Qwen3.5-4B; vướng giới hạn hiện tại của pipeline VLM/OpenVINO và không tạo được phép đo throughput.
- [Phi-4-mini](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF), [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B-GGUF), [Qwen2.5-7B](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF), [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B): đã tải/đo các bản GGUF có sẵn; benchmark chất lượng lượng tử chưa chạy.

## 6. Tệp cấu hình và bằng chứng

- [Chạy Qwen3.5-9B CPU bằng llama.cpp](run_qwen35_cpu.sh)
- [Runner hội thoại OpenVINO](run_qwen35_openvino.py)
- [Runner hội thoại OpenVINO GPU](run_qwen35_openvino_gpu.sh) (dùng Intel runtime đã giải nén trong `.localdeps`)
- [Benchmark runner OpenVINO](bench_openvino_qwen35.py)
- Bản runner OpenVINO có tùy chọn `--draft-model` để thử speculative draft rời.
- [Benchmark llama-server, có tùy chọn MTP](bench_llama_cpp_server.py)
- [Prompt lặp code dùng cho benchmark n-gram](benchmark_repeat_code_prompt.txt)
- Log và JSON từng phép đo nằm trong [benchmark-logs](benchmark-logs/), bao gồm log OpenVINO, llama.cpp, DFlash, MTP, affinity và STREAM.
- Log OpenVINO iGPU: [9B không MTP](benchmark-logs/openvino_9b_gpu_baseline.log), [9B MTP2](benchmark-logs/openvino_9b_gpu_mtp2.log), [4B MTP2](benchmark-logs/openvino_4b_gpu_mtp2.log).
- [Đối chứng loop unrolling tắt](benchmark-logs/openvino_9b_gpu_mtp2_no_loop_unroll.log).
- [Sweep cân bằng OpenVINO 4B MTP1/2](benchmark-logs/openvino_4b_cpu_mtp12_balanced.log), [MTP1 bốn lượt](benchmark-logs/openvino_4b_cpu_mtp1.log).
- [llama-bench GCC thường](benchmark-logs/llama_9b_q4_0_gcc_baseline_lto_compare.log) và [GCC LTO](benchmark-logs/llama_9b_q4_0_gcc_lto.log); build riêng ở `llama.cpp/build-lto`.
- [llama-bench OpenMP thường](benchmark-logs/llama_9b_q4_0_gcc_baseline_lto_compare.log), [baseline xác nhận](benchmark-logs/llama_9b_q4_0_gcc_baseline_confirm.log), [OpenMP-off](benchmark-logs/llama_9b_q4_0_noomp.log), [OpenMP-off xác nhận](benchmark-logs/llama_9b_q4_0_noomp_confirm.log).
- [llama-server MTP2/OpenMP](benchmark-logs/llama_server_Qwen_Qwen3.5-9B-Q4_0_mtp2_omp.json) và [OpenMP-off](benchmark-logs/llama_server_Qwen_Qwen3.5-9B-Q4_0_mtp2_noomp.json); biến thể build nằm ở `llama.cpp/build-noomp`.
- Benchmark speculative Qwen3.5-4B GGUF: [baseline 3 lượt](benchmark-logs/llama_server_Qwen3.5-4B.Q4_K_M_baseline_mtp-gguf-baseline.json), [MTP1](benchmark-logs/llama_server_Qwen3.5-4B.Q4_K_M_mtp1_mtp-gguf.json), [MTP2](benchmark-logs/llama_server_Qwen3.5-4B.Q4_K_M_mtp2_mtp-gguf.json), [draft 0.8B depth1](benchmark-logs/llama_server_Qwen3.5-4B.Q4_K_M_draft1_t2_draft0.8b.json), [draft depth4 smoke](benchmark-logs/llama_server_Qwen3.5-4B.Q4_K_M_draft4_t2_draft-smoke.json). Model files ở `models/qwen35-4b-mtp-gguf/` và `models/qwen35-0.8b-gguf/`.
- Qwen3.5-4B Q2_K MTP smoke test bị ngắt: [log](benchmark-logs/llama_server_Qwen3.5-4B.Q2_K_mtp1_q2k_mtp1_t6.log), model ở `models/qwen35-4b-mtp-gguf/Qwen3.5-4B.Q2_K.gguf`.
- Log BitForge/Project Zero: [Qwen3.5-9B Q4_K_S loader failure](benchmark-logs/projectzero_qwen35_9b_q4ks_smoke.log), [BitNet 2B BF16 head](benchmark-logs/projectzero_bitnet2b_smoke.log), [BitNet 2B INT4 head](benchmark-logs/projectzero_bitnet2b_int4_t6.log), [model conversion](benchmark-logs/projectzero_bitnet2b_convert.log). Source/build và model thử nằm trong `external-bitforge/`.
- [OpenVINO external draft failures](benchmark-logs/openvino_4b_external_draft_failures.log) ghi các lần thử Qwen3.5-0.8B draft và giới hạn tương thích.

Chạy hội thoại OpenVINO 9B CPU: `.venv-openvino/bin/python run_qwen35_openvino.py --assistant-tokens 2`. Cấu hình 4B nhanh nhất đã đo: `.venv-openvino/bin/python run_qwen35_openvino.py --model models/openvino-qwen35-4b-int4 --assistant-tokens 1`. Chạy 9B qua UHD 770: `./run_qwen35_openvino_gpu.sh --assistant-tokens 2`.

## 7. Giới hạn và kết luận

- Chưa đạt 25 tok/s cho chat/câu hỏi mở bằng model có chất lượng gần Qwen3.5-9B. Kết quả tốt nhất hiện tại là khoảng 10,2 tok/s với 9B OpenVINO INT4 + MTP2.
- 4B OpenVINO INT4 + MTP1 đạt 16,63 tok/s, nhưng model nhỏ hơn và điểm model card thấp hơn 9B; chưa có đánh giá local đủ để gọi là tương đương chất lượng.
- 25 tok/s đã đạt trong tác vụ hoàn thành code lặp chính xác bằng n-gram lookup. Đây là trường hợp rất thuận lợi cho speculative matching, không đại diện cho sinh nội dung mới.
- UHD 770 giờ đã được OpenVINO nhận nhờ runtime user-local, nhưng GPU chậm hơn CPU: 9B MTP2 đạt 9,07 tok/s so với CPU khoảng 10,2; 4B MTP2 đạt 14,13 so với CPU 16,5. Backend Vulkan cũng không nhanh hơn CPU trong các phép đo có được. Vì vậy dùng CPU OpenVINO làm cấu hình đề xuất.
- Chưa đánh giá có hệ thống chất lượng tiếng Việt/lập trình/toán cho các lượng tử hóa và model thay thế. Vì thế báo cáo kết luận về tốc độ, không khẳng định các bản IQ2/Q2 hay model nhỏ giữ chất lượng 9B.

Các kết quả chi tiết và log được lưu tại workspace để có thể kiểm tra hoặc chạy lại. Không có nâng RAM hay thay đổi cấu hình hệ thống trong các thử nghiệm này.
