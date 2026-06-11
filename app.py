import os
import sys
import time
import joblib
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from skimage.feature import hog

# Đảm bảo đường dẫn hệ thống trỏ đến src để import config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import MODELS_DIR, PROCESSED_DIR, CATEGORIES, BATCH_SIZE

app = Flask(__name__)

# ================================================================
# KHỞI TẠO VÀ NẠP CÁC MÔ HÌNH (LOAD MODELS AT STARTUP)
# ================================================================
print("\n" + "="*50)
print("KHỞI CHẠY BACKEND PHÂN LOẠI RÁC THẢI")
print("="*50)

# 1. Nạp bộ trích xuất đặc trưng sâu (dùng cho K-NN Nâng Cao)
print("1. Đang nạp bộ trích xuất đặc trưng MobileNetV3Large...")
feature_extractor = tf.keras.applications.MobileNetV3Large(
    weights='imagenet', include_top=False, pooling='avg',
    input_shape=(160, 160, 3)
)

# 2. Nạp mô hình KNN Cơ Bản (HOG + PCA + KNN)
knn_basic_pipeline_path = os.path.join(MODELS_DIR, "knn_basic_pipeline.pkl")
if os.path.exists(knn_basic_pipeline_path):
    print(f"2. Đang nạp mô hình KNN Cơ Bản từ: {knn_basic_pipeline_path}")
    knn_basic_pipeline = joblib.load(knn_basic_pipeline_path)
else:
    print(f"[CẢNH BÁO] Không tìm thấy KNN Cơ Bản tại {knn_basic_pipeline_path}. Vui lòng huấn luyện mô hình KNN Cơ Bản trước!")
    knn_basic_pipeline = None

# 3. Nạp mô hình KNN Nâng Cao (MobileNetV3 + PCA + KNN)
knn_advanced_pipeline_path = os.path.join(MODELS_DIR, "knn_advanced_pipeline.pkl")
if os.path.exists(knn_advanced_pipeline_path):
    print(f"3. Đang nạp mô hình KNN Nâng Cao từ: {knn_advanced_pipeline_path}")
    knn_advanced_pipeline = joblib.load(knn_advanced_pipeline_path)
else:
    print(f"[CẢNH BÁO] Không tìm thấy KNN Nâng Cao tại {knn_advanced_pipeline_path}. Vui lòng huấn luyện mô hình KNN Nâng Cao trước!")
    knn_advanced_pipeline = None

print("="*50)
print("[OK] Toàn bộ mô hình đã được nạp thành công!")
print("="*50 + "\n")

# ================================================================
# THÔNG TIN BẢO VỆ MÔI TRƯỜNG & HƯỚNG DẪN TÁI CHẾ
# ================================================================
TRASH_METADATA = {
    "cardboard": {
        "vn_name": "Bìa các-tông",
        "recyclable": True,
        "advice": "Gấp gọn hộp giấy, giữ khô ráo. Tránh trộn lẫn với hộp bìa dính nhiều dầu mỡ (như hộp pizza).",
        "description": "Bìa các-tông là vật liệu xenlulô dày, dễ phân hủy và có khả năng tái chế cao để sản xuất giấy đóng gói mới."
    },
    "e-waste": {
        "vn_name": "Rác thải điện tử",
        "recyclable": True,
        "advice": "TUYỆT ĐỐI không vứt chung với rác sinh hoạt. Thu gom pin, sạc, cáp hỏng và mang tới điểm tập kết rác công nghệ chuyên biệt để tránh rò rỉ hóa chất độc hại ra đất và nguồn nước.",
        "description": "Rác thải điện tử gồm pin, bo mạch hỏng chứa kim loại nặng có độc tính cao nhưng có thể tách lọc và tái chế được trong các lò chuyên dụng."
    },
    "glass": {
        "vn_name": "Chai lọ thủy tinh",
        "recyclable": True,
        "advice": "Rửa sạch cặn bẩn bên trong lọ thủy tinh, tháo nắp đậy (kim loại/nhựa) và phân loại riêng. Hạn chế đập vỡ vì mảnh vỡ thủy tinh gây nguy hiểm cho công nhân vệ sinh môi trường.",
        "description": "Thủy tinh có khả năng tái chế vô hạn 100% mà không bị suy giảm chất lượng, giúp tiết kiệm đáng kể năng lượng khai thác cát thạch anh."
    },
    "metal": {
        "vn_name": "Kim loại (Lon, Sắt)",
        "recyclable": True,
        "advice": "Súc rửa sạch cặn đồ uống hoặc thực phẩm bên trong lon nhôm/sắt vỏ đồ hộp. Nén bẹp vỏ lon nhôm để giảm thể tích trước khi bỏ vào thùng rác tái chế.",
        "description": "Lon nhôm và hộp thiếc đồ ăn có giá trị tái chế cực kỳ lớn, giúp tiết kiệm đến 95% năng lượng so với việc sản xuất nhôm mới từ quặng bauxit."
    },
    "organic": {
        "vn_name": "Rác hữu cơ",
        "recyclable": True,
        "advice": "Rác thải hữu cơ (thức ăn thừa, rau củ quả, bã trà/cà phê) có thể dùng để ủ làm phân bón compost giàu dinh dưỡng cho cây trồng tại nhà.",
        "description": "Rác hữu cơ chiếm tỷ trọng lớn nhất trong rác sinh hoạt gia đình, có thể phân hủy nhanh sinh học và chuyển hóa thành mùn hữu cơ hữu ích."
    },
    "paper": {
        "vn_name": "Giấy viết, báo cũ",
        "recyclable": True,
        "advice": "Phân loại giấy viết, tạp chí báo cũ khô ráo. Không tái chế giấy ăn đã qua sử dụng, giấy dán phủ plastic hoặc giấy có dính tạp chất hữu cơ.",
        "description": "Giấy có thể tái chế từ 5-7 lần trước khi các sợi xơ xenlulô bị đứt gãy quá ngắn để tiếp tục ép giấy."
    },
    "plastic": {
        "vn_name": "Nhựa tái chế",
        "recyclable": True,
        "advice": "Trút bỏ hết nước/đồ ăn thừa bên trong chai nhựa (chai PET, hộp nhựa PP). Tháo nút chai, bóc nhãn dán nylon và bóp dẹp chai nhựa trước khi phân loại.",
        "description": "Nhựa là thách thức lớn nhất của môi trường thế giới (mất đến hàng trăm năm để phân hủy) nhưng lại rất dễ tái chế thành sợi dệt quần áo, chậu cây, tấm sàn."
    },
    "textile": {
        "vn_name": "Vải vụn, quần áo cũ",
        "recyclable": True,
        "advice": "Quần áo cũ còn sử dụng được hãy quyên góp từ thiện. Vải rách nát thu gom riêng làm giẻ lau công nghiệp hoặc làm bông ép nhồi nệm.",
        "description": "Ngành dệt may xả thải môi trường rất lớn. Việc tái sử dụng và tái chế sợi vải giúp giảm thiểu hàng triệu tấn khí thải cacbon."
    },
    "trash": {
        "vn_name": "Rác thải không tái chế (Rác trơ)",
        "recyclable": False,
        "advice": "Rác trơ không thể tái chế (túi nylon bẩn, tã lót, gốm sứ vỡ, tăm bông). Hãy bọc kín gom riêng đưa đi chôn lấp vệ sinh hoặc đốt phát điện.",
        "description": "Đây là nhóm rác thải không có giá trị tái sử dụng hay chế biến, bắt buộc phải đưa đến các khu liên hợp xử lý rác tập trung để tiêu hủy."
    }
}

# ================================================================
# ROUTES (ĐIỀU HƯỚNG WEB)
# ================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "Không có tệp ảnh nào được gửi lên"}), 400
    
    file = request.files['image']
    model_type = request.form.get('model_type', 'knn_advanced').lower()
    
    if file.filename == '':
        return jsonify({"error": "Tên tệp trống"}), 400

    try:
        # 1. Đọc và giải mã ảnh bằng OpenCV
        in_memory_file = file.read()
        nparr = np.frombuffer(in_memory_file, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_bgr is None:
            return jsonify({"error": "Định dạng tệp ảnh không hợp lệ"}), 400
        
        # 2. Tiền xử lý ảnh gốc
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (160, 160), interpolation=cv2.INTER_AREA)
        img_normalized = img_resized.astype('float32') / 255.0  # Dải [0, 1]
        
        # Tạo batch 1 ảnh
        batch_img = np.expand_dims(img_normalized, axis=0)

        response_data = {}

        # ============================================================
        # CHẠY KNN BASIC PREDICTION (HOG)
        # ============================================================
        if model_type in ['knn_basic', 'compare']:
            if knn_basic_pipeline is None:
                response_data['knn_basic'] = {"error": "Mô hình KNN Cơ Bản chưa được nạp trên máy chủ"}
            else:
                t_start = time.time()
                
                # 1. Trích xuất đặc trưng HOG
                # Lưu ý batch_img đang có shape (1, 160, 160, 3) và giá trị [0, 1]
                hog_feat = hog(batch_img[0], orientations=9, pixels_per_cell=(16, 16),
                               cells_per_block=(2, 2), visualize=False, channel_axis=-1)
                hog_feat = np.expand_dims(hog_feat, axis=0) # shape (1, features)
                
                # 2. Nạp scaler, pca, knn từ pipeline
                scaler = knn_basic_pipeline['scaler']
                pca = knn_basic_pipeline['pca']
                knn = knn_basic_pipeline['knn']
                
                # 3. Chuẩn hóa và giảm chiều PCA
                hog_feat_scaled = scaler.transform(hog_feat)
                hog_feat_pca = pca.transform(hog_feat_scaled)
                
                # 4. Dự đoán nhãn
                pred_label_idx = int(knn.predict(hog_feat_pca)[0])
                pred_label = CATEGORIES[pred_label_idx]
                
                try:
                    probs = knn.predict_proba(hog_feat_pca)[0]
                    confidence = float(probs[pred_label_idx])
                    probabilities = {CATEGORIES[i]: float(probs[i]) for i in range(len(CATEGORIES))}
                except:
                    probabilities = {cat: 0.0 for cat in CATEGORIES}
                    probabilities[pred_label] = 1.0
                    confidence = 1.0

                t_elapsed = (time.time() - t_start) * 1000  # ms
                meta = TRASH_METADATA.get(pred_label, {})

                response_data['knn_basic'] = {
                    "class": pred_label,
                    "vn_name": meta.get("vn_name", pred_label),
                    "confidence": confidence,
                    "time_ms": round(t_elapsed, 1),
                    "probabilities": probabilities,
                    "recyclable": meta.get("recyclable", False),
                    "advice": meta.get("advice", ""),
                    "description": meta.get("description", "")
                }

        # ============================================================
        # CHẠY KNN ADVANCED PREDICTION (DEEP FEATURE EXTRACTION)
        # ============================================================
        if model_type in ['knn_advanced', 'compare']:
            if knn_advanced_pipeline is None:
                response_data['knn_advanced'] = {"error": "Mô hình KNN Nâng Cao chưa được nạp trên máy chủ"}
            else:
                t_start = time.time()
                
                # 1. Trích xuất đặc trưng sâu 1280 chiều từ MobileNetV3Large
                X_uint8 = (batch_img * 255.0).astype(np.float32)
                deep_feat = feature_extractor.predict(X_uint8, verbose=0)
                
                # 2. Nạp scaler, pca, knn từ pipeline
                scaler = knn_advanced_pipeline['scaler']
                pca = knn_advanced_pipeline['pca']
                knn = knn_advanced_pipeline['knn']
                
                # 3. Chuẩn hóa và giảm chiều PCA
                deep_feat_scaled = scaler.transform(deep_feat)
                deep_feat_pca = pca.transform(deep_feat_scaled)
                
                # 4. Dự đoán nhãn
                pred_label_idx = int(knn.predict(deep_feat_pca)[0])
                pred_label = CATEGORIES[pred_label_idx]
                
                try:
                    probs = knn.predict_proba(deep_feat_pca)[0]
                    confidence = float(probs[pred_label_idx])
                    probabilities = {CATEGORIES[i]: float(probs[i]) for i in range(len(CATEGORIES))}
                except:
                    probabilities = {cat: 0.0 for cat in CATEGORIES}
                    probabilities[pred_label] = 1.0
                    confidence = 1.0

                t_elapsed = (time.time() - t_start) * 1000  # ms
                meta = TRASH_METADATA.get(pred_label, {})

                response_data['knn_advanced'] = {
                    "class": pred_label,
                    "vn_name": meta.get("vn_name", pred_label),
                    "confidence": confidence,
                    "time_ms": round(t_elapsed, 1),
                    "probabilities": probabilities,
                    "recyclable": meta.get("recyclable", False),
                    "advice": meta.get("advice", ""),
                    "description": meta.get("description", "")
                }

        return jsonify(response_data)

    except Exception as e:
        print(f"[ERROR PREDICTION] {e}")
        return jsonify({"error": f"Lỗi máy chủ trong quá trình phân loại: {str(e)}"}), 500


if __name__ == '__main__':
    # Chạy trên host 0.0.0.0 để thiết bị cùng mạng (điện thoại) có thể truy cập
    app.run(host='0.0.0.0', port=5000, debug=True)
