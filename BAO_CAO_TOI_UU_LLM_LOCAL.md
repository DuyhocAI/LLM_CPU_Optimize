# Báo cáo tối ưu LLM chạy local

**Ngày lập:** 23/11/2026  
**Máy thử:** Intel Core i5-13500, RAM 16 GB một thanh, Intel UHD 770  
**Mục tiêu:** chạy model local có chất lượng gần Qwen3.5-9B và hướng tới tốc độ sinh 25 token/giây; không tính nâng RAM.

## Tóm tắt kết quả

Đã build và thử nhiều runtime, lượng tử hóa, cấu hình CPU/iGPU và speculative decoding. Kết quả tốt nhất cho hỏi đáp tổng quát là **Qwen3.5-9B INT4 + MTP2 trên OpenVINO CPU, khoảng 10,2 tok/s**. Nếu dùng model nhỏ hơn, **Qwen3.5-4B INT4 + MTP1 đạt 16,63 tok/s**. Chưa có cấu hình nào vừa cho chất lượng gần 9B vừa đạt 25 tok/s.

Mức trên 25 tok/s chỉ xuất hiện khi sinh tiếp một chuỗi code lặp chính xác bằng n-gram lookup (26,98 tok/s). Phép đo này tận dụng nội dung đã lặp, nên không đại diện cho chat hoặc sinh nội dung mới.

## Benchmark chính

| Cấu hình | Tác vụ và điều kiện | Tốc độ decode | Kết quả |
|---|---|---:|---|
| Qwen3.5-9B INT4 + MTP2, OpenVINO CPU, 6 luồng | Prompt hỏi đáp tổng quát, warm-up, 3 lượt | **10,19 tok/s** | Nhanh nhất trong các cấu hình 9B đã thử |
| Qwen3.5-9B INT4 + MTP2, OpenVINO UHD 770 | Cùng nhóm prompt, 3 lượt | **9,07 tok/s** | iGPU chạy được nhưng chậm hơn CPU |
| Qwen3.5-4B INT4 + MTP1, OpenVINO CPU, 6 luồng | Prompt hỏi đáp tổng quát, 4 lượt | **16,63 tok/s** | Tốc độ tốt nhất trên model chat đã thử; model nhỏ hơn 9B |
| Qwen3.5-4B INT4 + MTP2, OpenVINO CPU, 6 luồng | Cùng đợt đối chứng, 4 lượt | **16,29 tok/s** | MTP1 nhỉnh hơn khoảng 2% |
| Qwen3.5-4B Q4_K_M có MTP head, llama.cpp CPU, 6 luồng | Prompt 151 token, sinh 128 token, 3 lượt | **12,58 tok/s baseline; 14,58 với MTP1; 12,55 với MTP2** | MTP1 tăng khoảng 15,9% so với baseline trong bài này |
| Qwen3.5-4B Q2_K có MTP head, llama.cpp CPU, 6 luồng | Cùng prompt, lượt thử bị ngắt ở 100 token khi package đạt 100°C | **14,75 tok/s (một lượt chưa hoàn tất)** | Chỉ là số thăm dò, không đủ để kết luận Q2_K nhanh hơn hay ổn định |
| Qwen3.5-9B Q4_0, llama.cpp CPU, 6 luồng | Prompt 512 token, sinh 128 token | **7,31 tok/s** | Baseline llama.cpp |
| Qwen3.5-9B Q4_0 + MTP2, llama.cpp CPU, 6 luồng | Prompt 486 token, sinh 128 token | **8,2 tok/s** | Có cải thiện so với baseline cùng bài |
| Qwen3.5-35B-A3B IQ2_XS, llama.cpp CPU, 6 luồng | Prompt 512 token, sinh 128 token | **12,65 ± 0,35 tok/s** | MoE không đạt mục tiêu; chất lượng bản lượng tử chưa được chấm |
| Qwen3.5-9B Q4_0 + ngram-map-k4v | Sinh 80 dòng code lặp giống hệt nhau | **26,98 tok/s** | Vượt 25 chỉ trong tác vụ lặp chính xác |

Các hàng dùng prompt, runtime và độ dài khác nhau không phải phép so sánh trực tiếp. Bảng đầy đủ có từng lượt đo, benchmark model thay thế, RAM/KV cache và link log trong [BENCHMARK.md](BENCHMARK.md).

## Những gì đã triển khai và thử

### Runtime và tối ưu CPU

- Build `llama.cpp` với tối ưu native cho CPU, AVX-VNNI và repacking; build thêm `ik_llama.cpp` để đối chiếu. Với Qwen3.5-9B Q4_K_M, `ik_llama.cpp` đạt 6,02 ± 0,11 tok/s, thấp hơn `llama.cpp` trong bài đã đo.
- Build bản `llama.cpp` có LTO. Decode 9B Q4_0 đạt 7,48 ± 0,04 tok/s so với 7,58 ± 0,03 ở bản thường; LTO không giúp tăng tốc.
- Build bản tắt OpenMP. `llama-bench` có lúc đo được khoảng 7,97 tok/s so với 7,6 ở bản OpenMP, nhưng phép chạy server + MTP2 gần như bằng nhau (6,77 và 6,78 tok/s). Không có lợi ích ổn định trên cấu hình chat.
- Quét số luồng, Flash Attention, polling, KV cache, affinity và ghim tiến trình vào P-core. Sáu luồng thường phù hợp nhất; tăng thêm luồng hoặc ghim P-core không tạo mức tăng ổn định.
- Đo STREAM Triad đạt 40,34 GB/s với 6 luồng, thấp hơn khi tăng lên 14/20 luồng (31,54/31,07 GB/s). Đây là băng thông tổng hợp của bộ nhớ, không phải thông lượng model thực tế.
- Đo KV cache f16, q8_0 và q4_0 cho Qwen3.5-9B. KV lượng tử hóa không tăng tốc ở prompt ngắn trong phép thử; lợi ích chính là giảm dung lượng cache khi cần context dài hơn.

### Lượng tử hóa và model thay thế

- Đo Qwen3.5-9B các bản Q4_K_M, Q4_0, Q2_K, IQ2_XS và IQ3_S. Bản nhỏ hơn không mặc nhiên nhanh hơn; ví dụ IQ2_XS/IQ3_S chậm hơn Q4_0 trong bài `llama-bench` đã chạy.
- Chạy Qwen3.5-4B và các model đối chứng gồm Phi-4-mini, MiniCPM3-4B, Qwen2.5-7B và Qwen3.5-35B-A3B IQ2_XS. Không model thay thế nào được đánh giá chất lượng local đồng nhất, nên chưa thể kết luận model nhỏ hơn giữ được chất lượng gần 9B.
- Thử Intel AutoRound INT4 trên CPU. Tốc độ chỉ 0,92 tok/s vì các phần linear-attention đi qua PyTorch fallback.

### Speculative decoding

- Thử OpenVINO MTP trên Qwen3.5-9B: depth 1 và 2 đạt lần lượt 10,15 và 10,29 tok/s trong bài cân bằng; depth 3/4 không đem lại lợi ích ổn định.
- Thử OpenVINO MTP trên 4B: MTP1 đạt 16,63 tok/s, MTP2 đạt 16,29, còn MTP3/4 giảm lần lượt còn khoảng 15,52/13,62 tok/s.
- Thử Qwen3.5-4B MTP GGUF bằng `llama.cpp`: MTP1 đạt 14,58 ± 0,73 tok/s, MTP2 đạt 12,55 ± 0,14, baseline đạt 12,58 ± 0,39. Chưa đánh giá chất lượng riêng của bản MTP do cộng đồng lượng tử hóa.
- Tìm thấy và tải bản Qwen3.5-4B MTP Q2_K dựng sẵn (kích thước khoảng 1,96 GB). Smoke test với llama.cpp MTP1 sinh 100 token ở 14,75 tok/s, sau đó bị ngắt khi CPU lên 100°C. Chưa hoàn tất 128 token/3 lượt, nên chưa có benchmark Q2_K đáng tin cậy; mức giảm dung lượng chưa tạo ra tốc độ cao hơn rõ rệt trong phần đo được.
- Thử Qwen3.5-0.8B Q4_K_M làm draft rời cho 4B: depth 1 đạt 9,03 ± 0,46 tok/s, thấp hơn baseline. Một lượt depth 4 đạt 10,24 tok/s nhưng chỉ là smoke test, chưa đủ lượt để kết luận.
- Thử draft rời, EAGLE3 và DFlash cho các model khác. Không có cấu hình tăng tốc ổn định trên prompt tổng quát; MTP rời cho 35B-A3B còn làm giảm tốc độ từ 12,10 xuống 8,74/8,61 tok/s ở depth 1/2.
- Thử n-gram lookup: `ngram-mod` đạt tối đa 19,18 tok/s trên chuỗi lặp; `ngram-map-k4v` đạt 26,98 tok/s trong bài code lặp chính xác. Kết quả không khái quát sang câu hỏi mở.

### iGPU và repo bên ngoài

- Bổ sung Intel Compute Runtime và IGC dạng user-local, xác minh checksum; OpenCL và OpenVINO nhận UHD 770. Không cài package hệ thống. OpenVINO GPU đạt 9,07 tok/s trên 9B MTP2 và 14,13 trên 4B MTP2, đều thấp hơn CPU tương ứng.
- Thử offload Vulkan trên UHD 770. Qwen3.5-4B đạt 6,20 tok/s; 9B có lần lỗi `device lost` và lần partial offload đạt 5,32 tok/s. Không nhanh hơn CPU.
- Khảo sát và build [BitForge / Project Zero](https://github.com/sherwin-casem/BitForge), commit `0817f965`. Repo công bố 35,79 tok/s cho BitNet 2B trên i5-11300H với AVX-512 VNNI; i5-13500 đang thử không có AVX-512. Loader từ chối Qwen3.5-9B Q4_K_S vì tensor format không tương thích.
- Khảo sát thêm repo chính chủ [Microsoft BitNet](https://github.com/microsoft/BitNet), hỗ trợ kernel I2_S trên x86 AVX2 và model BitNet-b1.58-2B-4T 2,4B. Clone ở `external-bitnet` (commit `0b341e5`, llama.cpp submodule `390c30775`); cấu hình GCC 13 thành công. Build 2 job chạm 99°C. Build 1 job pin E-core, giới hạn tải khoảng 40%, đi đến khoảng 32% rồi chạm 99°C. Thử lại với duty cycle 25% vẫn kích hoạt ngưỡng dừng ở 92°C trước khi tiến triển; chưa tạo được binary. Log lưu tại `external-bitnet/build-gcc/bitnet_build.log`. **Chưa benchmark repo này.** Model 2,4B không phải model đã chứng minh chất lượng gần Qwen3.5-9B.
- Chuyển BitNet b1.58-2B-4T sang định dạng BitForge. Một lượt smoke test head BF16 đạt 14,49 tok/s; một lượt head INT4 đạt 13,59 tok/s nhưng đầu ra tiếng Việt lặp và CPU chạm 100°C. Đây là model nhỏ hơn nhiều, một lượt đo, không chứng minh chất lượng gần 9B hay tốc độ ổn định.
- Thử Qwen3.5-0.8B OpenVINO làm draft rời cho 4B. Pipeline từ chối do khác hidden size; các cách chuyển artifact tiếp theo gặp giới hạn hỗ trợ VLM/speculative decoding và shape `position_ids`. Không có kết quả tốc độ.

## Cấu hình được đề xuất từ các phép đo

- **Ưu tiên chất lượng gần Qwen3.5-9B:** chạy Qwen3.5-9B OpenVINO INT4 + MTP2 trên CPU, kỳ vọng khoảng 10 tok/s theo benchmark hiện có.
- **Ưu tiên phản hồi nhanh, chấp nhận model nhỏ hơn:** chạy Qwen3.5-4B OpenVINO INT4 + MTP1 trên CPU, khoảng 16,6 tok/s.
- **Khi dùng llama.cpp với Qwen3.5-4B MTP GGUF:** chọn MTP1; trong phép thử cùng prompt nó nhanh hơn baseline và MTP2.
- Không chọn iGPU, BitForge, AutoRound hay draft model 0.8B làm cấu hình chính theo kết quả hiện có.

## Giới hạn và kết luận

Mục tiêu **25 tok/s cho chat tổng quát với chất lượng gần Qwen3.5-9B chưa đạt được**. Cấu hình gần yêu cầu chất lượng nhất đạt khoảng 10,2 tok/s; model 4B nhanh nhất đạt 16,63 tok/s nhưng nhỏ hơn và chưa có đánh giá local xác nhận chất lượng tương đương. Mức 26,98 tok/s thuộc bài code lặp chính xác, không phải tốc độ sinh tổng quát.

Chưa chạy bộ đánh giá chất lượng thống nhất cho tiếng Việt, code và toán trên các model/lượng tử hóa. Các lượt CPU kéo dài từng làm nhiệt package lên khoảng 89–92°C; một phép BitForge chạm 100°C và đầu ra lặp. Vì vậy các lượt đơn đó chỉ được ghi nhận, không dùng làm kết luận về chất lượng hay hiệu năng ổn định.

Log, JSON, lệnh chạy và bảng benchmark chi tiết được giữ trong [BENCHMARK.md](BENCHMARK.md) và thư mục [benchmark-logs](benchmark-logs/).
