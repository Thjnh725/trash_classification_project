# 🗑️ Trash Classification Project (Phân Loại Rác Thải)

Dự án phân loại rác thải tự động kết hợp các phương pháp trích xuất đặc trưng truyền thống và học sâu. Dự án này tập trung so sánh hiệu năng giữa mô hình **K-NN Cơ Bản (HOG + PCA)** và **K-NN Nâng Cao (MobileNetV3 + PCA + K-NN)** trên tập dữ liệu ảnh rác thải đa lớp. 

Ngoài ra, dự án còn tích hợp một ứng dụng Web thân thiện (xây dựng bằng **Flask**), cho phép người dùng tải ảnh lên để phân loại rác trực tiếp trên giao diện trình duyệt và nhận được các hướng dẫn tái chế thân thiện với môi trường.

---

## 📂 Cấu trúc Thư mục Dự án (Project Structure)

Dự án được cấu trúc như sau:

```text
trash_classification_project/
├── data/
│   ├── raw/                 # Dữ liệu ảnh thô được chia theo các thư mục nhãn (cardboard, glass, metal, v.v.)
│   └── processed/           # Tập dữ liệu đã tiền xử lý dưới dạng file .npy
├── saved_models/            # Thư mục lưu trữ các mô hình đã huấn luyện thành công
│   ├── knn_basic_pipeline.pkl    # Pipeline: HOG + Scaler + PCA + K-NN
│   └── knn_advanced_pipeline.pkl # Pipeline: MobileNetV3 Features + Scaler + PCA + K-NN
├── reports/                 # Biểu đồ đánh giá và lịch sử huấn luyện
├── src/                     # Toàn bộ mã nguồn cốt lõi huấn luyện mô hình
│   ├── __init__.py
│   ├── config.py            # Cấu hình đường dẫn và các tham số (BATCH_SIZE, CATEGORIES...)
│   ├── create_dataset.py    # Chuẩn hóa Min-Max, phân chia Train/Val/Test
│   ├── train_knn_basic.py   # Huấn luyện K-NN với HOG Features & giảm chiều PCA
│   ├── train_knn_advanced.py# Huấn luyện K-NN với Deep Features từ MobileNetV3 & PCA
│   └── evaluate_model.py    # Đánh giá chi tiết, vẽ biểu đồ so sánh & Confusion Matrix
├── static/                  # Thư mục chứa CSS, JavaScript cho Web App
├── templates/               # Thư mục chứa giao diện HTML (index.html)
├── app.py                   # Ứng dụng Web Backend (Flask) để chạy giao diện người dùng
├── main.py                  # Entrypoint điều hướng luồng huấn luyện (CLI)
└── requirements.txt         # Khai báo các thư viện phụ thuộc
```

---

## 🛠️ Hướng dẫn Cài đặt & Chuẩn bị (Installation)

### 1. Tạo môi trường ảo & Cài đặt thư viện

Mở terminal (PowerShell/Command Prompt) tại thư mục dự án và chạy:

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

### 1. Chạy Ứng dụng Web (Khuyến nghị)

Để trải nghiệm giao diện phân loại rác trực quan trên trình duyệt:

```powershell
python app.py
```
Sau đó truy cập vào địa chỉ: `http://localhost:5000/` trên trình duyệt của bạn. 
*Lưu ý: Bạn cần đảm bảo đã huấn luyện và có sẵn các file mô hình `.pkl` trong thư mục `saved_models/`.*

### 2. Chạy Pipeline Huấn luyện (CLI)

Nếu bạn muốn huấn luyện lại các mô hình từ đầu, bạn có thể chạy các kịch bản trong thư mục `src/` hoặc cấu hình lại `main.py`. Các bước huấn luyện độc lập bao gồm:

- **Tiền xử lý dữ liệu**:
  ```powershell
  python -m src.create_dataset
  ```
- **Huấn luyện KNN Cơ Bản (HOG)**:
  ```powershell
  python -m src.train_knn_basic
  ```
- **Huấn luyện KNN Nâng Cao (MobileNetV3)**:
  ```powershell
  python -m src.train_knn_advanced
  ```
- **Đánh giá mô hình**:
  ```powershell
  python -m src.evaluate_model
  ```

---

## 🧠 Chi tiết các Mô hình 

- **Mô hình KNN Cơ Bản (Basic)**: Sử dụng phương pháp trích xuất đặc trưng truyền thống **HOG (Histogram of Oriented Gradients)** kết hợp với chuẩn hóa Z-score và giảm chiều dữ liệu **PCA** (giữ lại 95% phương sai). Sau đó huấn luyện thuật toán K-Nearest Neighbors.
- **Mô hình KNN Nâng Cao (Advanced)**: Thay vì dùng HOG, mô hình này sử dụng mạng học sâu **MobileNetV3 (Large)** (đã pre-trained trên ImageNet) như một bộ trích xuất đặc trưng mạnh mẽ (1280 chiều). Các đặc trưng này tiếp tục được giảm chiều qua PCA và phân loại bằng K-NN.

Hai phương pháp này cho phép so sánh trực tiếp sức mạnh của trích xuất đặc trưng thủ công (Manual Feature Engineering) và trích xuất đặc trưng học sâu (Deep Feature Extraction) khi kết hợp cùng một bộ phân lớp (K-NN).

---

## 🌍 Thông điệp Môi trường

Bên cạnh việc nhận diện, ứng dụng Web còn cung cấp các thông tin hữu ích về khả năng tái chế, cách xử lý trước khi vứt bỏ (như súc rửa chai lọ, bóp mép lon nhôm) và lý do vì sao chúng ta cần phân loại rác để bảo vệ môi trường chung.
