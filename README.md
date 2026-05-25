# 🗑️ Trash Classification Project (Phân Loại Rác Thải)

Dự án phân loại rác thải tự động sử dụng học máy truyền thống và học sâu. Dự án này so sánh hiệu năng giữa mô hình **K-NN (HOG + PCA)** truyền thống và mạng nơ-ron chập học sâu **CNN (EfficientNetB3 Transfer Learning)** trên tập dữ liệu ảnh rác thải đa lớp.

---

## 📂 Cấu trúc Thư mục Dự án (Project Structure)

Dự án được cấu trúc lại chuyên nghiệp, trực quan và dễ quản lý:

```text
trash_classification_project/
├── data/
│   ├── raw/                 # Dữ liệu ảnh thô được chia theo các thư mục nhãn
│   │   ├── cardboard/
│   │   ├── e-waste/
│   │   ├── glass/
│   │   ├── metal/
│   │   ├── organic/
│   │   ├── paper/
│   │   ├── plastic/
│   │   ├── textile/
│   │   └── trash/
│   └── processed/           # Tập dữ liệu đã tiền xử lý dưới dạng file .npy
├── saved_models/            # Thư mục lưu trữ các mô hình đã huấn luyện thành công
│   ├── knn_pipeline.pkl     # Bộ tiền xử lý + PCA + K-NN model
│   └── cnn_trash_model.keras # Mô hình học sâu CNN tốt nhất
├── reports/                 # Biểu đồ đánh giá chất lượng phân lớp và lịch sử huấn luyện
│   ├── knn_confusion_matrix.png
│   ├── cnn_confusion_matrix.png
│   └── model_comparison.png
├── src/                     # Toàn bộ mã nguồn cốt lõi của dự án
│   ├── __init__.py
│   ├── config.py            # Cấu hình tập trung đường dẫn tuyệt đối động & tham số
│   ├── create_dataset.py    # Đọc ảnh thô, chuẩn hóa Min-Max, phân chia Train/Val/Test
│   ├── train_knn.py         # Huấn luyện K-NN với HOG Features & giảm chiều PCA
│   ├── train_cnn.py         # Fine-tuning mạng CNN EfficientNetB3 nâng cao
│   └── evaluate_model.py    # Đánh giá chi tiết, vẽ biểu đồ so sánh & Confusion Matrix
├── main.py                  # Entrypoint điều hướng toàn bộ pipeline tự động (Interactive CLI)
└── requirements.txt         # Khai báo các thư viện phụ thuộc
```

---

## 🛠️ Hướng dẫn Cài đặt & Chuẩn bị (Installation)

### 1. Tạo môi trường ảo & Cài đặt thư viện

Mở PowerShell tại thư mục dự án và chạy:

```powershell
# Kích hoạt môi trường ảo (nếu có sẵn)
.venv\Scripts\Activate.ps1

# Cài đặt toàn bộ thư viện cần thiết
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu thô

Đảm bảo ảnh thô được đặt đúng trong thư mục `data/raw/` theo các nhãn tương ứng (ví dụ: `data/raw/cardboard/`, `data/raw/glass/`, v.v.).

---

## 🚀 Cách Vận hành Dự án (Usage)

Chạy tệp điều hướng pipeline cốt lõi ở cấp gốc:

```powershell
python main.py
```

Khi chạy, chương trình sẽ hiển thị một menu tương tác cực kỳ chuyên nghiệp:

```text
==================== PIPELINE PHÂN LOẠI RÁC THẢI CỐT LÕI ====================
1. Tiền xử lý dữ liệu ảnh (Đọc, Resize 160x160, Chuẩn hóa Min-Max)
2. Huấn luyện mô hình truyền thống K-NN (HOG + PCA + Tính khoảng cách Euclidean)
3. Huấn luyện mô hình học sâu CNN (EfficientNetB3 Transfer Learning)
4. Đánh giá chi tiết & Xuất biểu đồ so sánh, Confusion Matrix
5. Chạy TOÀN BỘ luồng dự án tự động (Từ bước 1 đến bước 4)
0. Thoát chương trình
===========================================================================
Nhập lựa chọn của bạn (0-5):
```

### Chi tiết các lựa chọn:

- **Lựa chọn 1**: Đọc ảnh từ `data/raw/`, chuyển đổi không gian màu RGB, chuẩn hóa điểm ảnh về dải `[0, 1]`, thực hiện xáo trộn ngẫu nhiên và phân chia tập dữ liệu theo tỷ lệ **70% Train / 15% Val / 15% Test** (có chiến lược phân lớp stratify). Lưu các tệp dữ liệu dạng `.npy` vào thư mục `data/processed/`.
- **Lựa chọn 2**: Trích xuất đặc trưng biên dạng **HOG (Histogram of Oriented Gradients)** từ ảnh, chuẩn hóa chuẩn Z-score, áp dụng **PCA** để giữ lại 95% phương sai (giảm chiều dữ liệu tối ưu), thực hiện tìm kiếm siêu tham số tốt nhất $K$ thông qua tập Test, và huấn luyện mô hình K-NN chính thức. Lưu kết quả pipeline vào `saved_models/knn_pipeline.pkl`.
- **Lựa chọn 3**: Huấn luyện bộ phân loại học sâu sử dụng mạng **EfficientNetB3** đã được huấn luyện sẵn trên ImageNet. Áp dụng kỹ thuật tăng cường dữ liệu ảnh trực tiếp trên GPU (Flip, Rotation, Zoom, Brightness, Contrast), kỹ thuật trộn ảnh **MixUp**, cân bằng trọng số các lớp (Class Weights). Huấn luyện qua 2 pha: **Pha 1 Warm-up** (Adam 1e-3) và **Pha 2 Fine-tuning** (Adam 5e-5 cho 40 layer cuối cùng). Mô hình tốt nhất lưu tại `saved_models/cnn_trash_model.keras`.
- **Lựa chọn 4**: Nạp cả hai mô hình đã huấn luyện, thực hiện dự đoán trên tập Test độc lập, in báo cáo chỉ số Precision, Recall, F1-Score chi tiết và vẽ biểu đồ so sánh trực quan hiệu năng cùng Ma trận nhầm lẫn (Confusion Matrix) vào thư mục `reports/`.
- **Lựa chọn 5**: Chạy toàn bộ luồng pipeline từ Bước 1 đến Bước 4 hoàn toàn tự động.

---

## 📈 Kết quả và Đánh giá (Reports)

Các báo cáo và biểu đồ sau khi huấn luyện sẽ tự động xuất ra thư mục `reports/`:
- `knn_confusion_matrix.png`: Ma trận nhầm lẫn của mô hình K-NN.
- `cnn_confusion_matrix.png`: Ma trận nhầm lẫn của mô hình CNN.
- `knn_k_search.png`: Biểu đồ khảo sát tham số K tối ưu.
- `cnn_training_history.png`: Biểu đồ lịch sử Loss & Accuracy qua các Epoch.
- `model_comparison.png`: Biểu đồ so sánh trực quan hiệu năng chính xác (Accuracy) giữa K-NN và CNN.
