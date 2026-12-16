# Phát hiện Tin tức Sai lệch Đa phương thức dựa trên Mô hình Ngôn ngữ Thị giác Nhỏ (Light-MFND)

Kho lưu trữ mã nguồn thực nghiệm và demo cho tiểu luận học phần **Lập trình Trí tuệ nhân tạo** (Học kỳ 1, Năm học 2026–2027) — **Khoa Công nghệ Thông tin, Trường Đại học Quy Nhơn**.

* **Giảng viên hướng dẫn:** ThS. Lê Thị Xinh
* **Nhóm thực hiện:**
  * Nguyễn Ngọc Đạt — MSV: `4651050054`
  * Nguyễn Đức Nhật — MSV: `4651050184`
  * Trần Anh Vũ — MSV: `4651050326`

---

## 1. Tổng quan & Kiến trúc đề xuất

Thay vì tinh chỉnh toàn bộ các mô hình ngôn ngữ thị giác lớn (tốn nhiều VRAM và thời gian huấn luyện), nhóm đề xuất kiến trúc **Light-MFND** kết hợp chiến lược **Học chuyển giao (Transfer Learning)** trên mô hình nhỏ **CLIP ViT-B/32**:

1. **Frozen Backbone:** Đóng băng hoàn toàn hai nhánh Text Encoder và Image Encoder của `openai/clip-vit-base-patch32` ($d = 512$).
2. **Trainable Fusion & Alignment:** Chỉ huấn luyện ~1,58 triệu tham số (**1,03%** tổng số 152,9 triệu tham số) gồm:
   * **Multi-Head Cross-Attention** (8 heads) đối chiếu đặc trưng văn bản và hình ảnh.
   * **Gated Modality Fusion** điều phối tín hiệu tương tác đa phương thức.
   * **Cosine Alignment Loss** ($\lambda = 0.1, \delta = 0.5$) kéo gần các cặp tin thật và đẩy xa các cặp tin sai lệch.
3. **Classification Head:** Dropout ($p = 0.1$) + Linear phân loại nhị phân (`0 = Real`, `1 = Fake`).

---

## 2. Bộ dữ liệu

| Bộ dữ liệu | Nguồn (Hugging Face) | Train | Validation | Test | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **MiRAGeNews** | `anson-huang/mirage-news` | 10.000 | 2.500 | 500* | Tin giả tạo sinh bởi AI (Midjourney, DALL-E 3, SDXL & GPT-4); *đánh giá trên `test1_nyt_mj` |
| **IFND** | `Nhat243/IFND-multimodal` | 8.138 | 1.019 | 1.018 | Đã lọc ảnh lỗi từ 8.416 / 1.052 / 1.053 mẫu gốc; đồng bộ nhãn `0 = Real, 1 = Fake` và áp dụng `class_weights` cho lớp mất cân bằng ~3:1 |

---

## 3. Cấu trúc Kho lưu trữ (6 Bộ Thực nghiệm)

| STT | File Notebook | Bộ dữ liệu | Backbone | Chiến lược huấn luyện |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `TT_TTNT_IFND_Tranfer_Learning_ErrorSample.ipynb` | IFND | `CLIP-ViT-B/32` | Transfer Learning / LP (Đóng băng CLIP — **Đề xuất**) |
| 2 | `IFND_LightMFND_CLIP_ViT_B_32_FFT.ipynb` | IFND | `CLIP-ViT-B/32` | Full Fine-Tuning (Baseline 2) |
| 3 | `IFND_LightMFND-CLIP-ViT-L14-LP.ipynb` | IFND | `CLIP-ViT-L/14` | Transfer Learning / LP (Baseline 1) |
| 4 | `TT_TTNT_MirageNews_Tranfer_Learning.ipynb` | MiRAGeNews | `CLIP-ViT-B/32` | Transfer Learning / LP (Đóng băng CLIP — **Đề xuất**) |
| 5 | `MiRAGeNews_LightMFND_CLIP_ViT_B_32_FFT.ipynb` | MiRAGeNews | `CLIP-ViT-B/32` | Full Fine-Tuning (Baseline 2) |
| 6 | `MiRAGeNews_LightMFND-CLIP-ViT-L14-LP.ipynb` | MiRAGeNews | `CLIP-ViT-L/14` | Transfer Learning / LP (Baseline 1) |

---

## 4. Kết quả Thực nghiệm

### Hiệu năng phân loại (%)

| Mô hình / Cấu hình | IFND Acc | IFND Pre | IFND Rec | IFND F1 | MiRAGe Acc | MiRAGe Pre | MiRAGe Rec | MiRAGe F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP ViT-L/14 (TL — Baseline 1) | 98,33 | **99,75** | 98,14 | 98,94 | 98,40 | 99,19 | 97,60 | 98,39 |
| CLIP ViT-B/32 (FFT — Baseline 2) | **99,31** | 99,50 | **99,63** | **99,57** | **99,60** | **99,60** | **99,60** | **99,60** |
| **CLIP ViT-B/32 (TL — Đề xuất)** | 98,72 | 98,53 | 95,26 | 96,87 | 97,00 | 97,96 | 96,00 | 96,97 |

### Chi phí tính toán & Hiệu suất hệ thống

| Tập dữ liệu | Mô hình | Tổng tham số | Tham số HL | Peak VRAM (MB) | Độ trễ (ms/mẫu) | Thông lượng (mẫu/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MiRAGeNews** (500 mẫu) | CLIP ViT-L/14 (TL) | 431,2M | 3,54M | 1.969 | 72,6 | 13,8 |
| **MiRAGeNews** (500 mẫu) | CLIP ViT-B/32 (FFT) | 152,9M | 152,9M | 3.732 | 64,0 | 15,6 |
| **MiRAGeNews** (500 mẫu) | **CLIP ViT-B/32 (TL)** | 152,9M | **1,58M** | **719** | **62,3** | **16,0** |
| **IFND** (1.018 mẫu) | CLIP ViT-L/14 (TL) | 431,2M | 3,54M | 1.969 | 119,2 | 8,4 |
| **IFND** (1.018 mẫu) | CLIP ViT-B/32 (FFT) | 152,9M | 152,9M | 3.732 | 82,6 | 12,1 |
| **IFND** (1.018 mẫu) | **CLIP ViT-B/32 (TL)** | 152,9M | **1,58M** | **669** | **52,9** | **18,9** |

> **Nhận xét:** Chiến lược đề xuất giảm hơn **80% Peak VRAM** (còn 669–719 MB so với 3.732 MB của FFT) và đạt thông lượng suy luận nhanh nhất trong khi vẫn giữ độ chính xác 97,00%–98,72%.

---

## 5. Hướng dẫn chạy nhanh trên Google Colab

1. Mở bất kỳ file `.ipynb` nào trong repo bằng **Google Colab**.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt các cell để tự động tải dataset từ Hugging Face, huấn luyện và đánh giá mô hình.
