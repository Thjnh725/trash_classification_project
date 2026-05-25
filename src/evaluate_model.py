import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.applications.efficientnet import preprocess_input
from skimage.feature import hog

# ================================================================
# CẤU HÌNH — lấy từ src/config.py
# ================================================================
from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CATEGORIES, BATCH_SIZE


def load_test_split():
    """Nạp thẳng tập test đã lưu sẵn — không chia lại."""
    required = ["X_test", "y_test", "meta"]
    missing  = [f for f in required
                if not os.path.exists(os.path.join(PROCESSED_DIR, f"{f}.npy"))]
    if missing:
        print(f"[LOI] Thieu file: {missing}\n  -> Chay create_dataset.py truoc!")
        return None

    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    meta   = np.load(os.path.join(PROCESSED_DIR, "meta.npy"))
    num_classes = int(meta[0])
    print(f"  Test set: {X_test.shape}  |  Classes: {num_classes}")
    return X_test, y_test, num_classes


def plot_confusion_matrix(cm, labels, title, save_path, cmap='Oranges'):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=13)
    plt.ylabel("Nhan thuc te")
    plt.xlabel("Nhan du doan")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  -> Da luu: {save_path}")


def print_report(title, y_true, y_pred, labels):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print(f"  Accuracy: {accuracy_score(y_true, y_pred)*100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=labels))


# ================================================================
# ĐÁNH GIÁ CNN
# ================================================================
def evaluate_cnn(X_test, y_test, categories):
    model_path = os.path.join(MODELS_DIR, "cnn_trash_model.keras")
    if not os.path.exists(model_path):
        print(f"[BO QUA CNN] Khong tim thay '{model_path}'")
        return None, None

    print("\nDANH GIA CNN...")
    model = tf.keras.models.load_model(model_path)

    # Tự động phát hiện kiến trúc mô hình đã lưu
    model_architecture = "CNN"
    for layer in model.layers:
        if "mobilenet" in layer.name.lower():
            model_architecture = "CNN (MobileNetV3)"
            break
        elif "efficientnet" in layer.name.lower():
            model_architecture = "CNN (EfficientNetB3)"
            break

    print(f"  -> Da nap mo hinh: {model_architecture}")

    # Tự động phát hiện input shape mong muốn của mô hình
    expected_shape = model.input_shape
    if isinstance(expected_shape, list):
        expected_shape = expected_shape[0]
    
    expected_h = expected_shape[1] if expected_shape[1] is not None else 160
    expected_w = expected_shape[2] if expected_shape[2] is not None else 160

    # Resize tập Test động nếu kích thước ảnh không tương thích
    if X_test.shape[1] != expected_h or X_test.shape[2] != expected_w:
        print(f"  [CANH BAO] Mo hinh yeu cau anh: {expected_h}x{expected_w}, nhung du lieu test la: {X_test.shape[1]}x{X_test.shape[2]}")
        print(f"  -> Dang tu dong resize anh de phu hop voi model...")
        X_test_resized = tf.image.resize(X_test, (expected_h, expected_w)).numpy()
    else:
        X_test_resized = X_test

    # Tiền xử lý dữ liệu chuẩn hóa
    X_pre = preprocess_input((X_test_resized * 255.0).astype(np.float32))

    y_pred = np.argmax(model.predict(X_pre, batch_size=BATCH_SIZE, verbose=0), axis=1)
    print_report(f"{model_architecture} + Fine-Tuning", y_test, y_pred, categories)

    plot_confusion_matrix(
        confusion_matrix(y_test, y_pred), categories,
        title=f"Confusion Matrix — {model_architecture}",
        save_path=os.path.join(REPORTS_DIR, "cnn_confusion_matrix.png"),
        cmap='Oranges'
    )
    return accuracy_score(y_test, y_pred), model_architecture


# ================================================================
# ĐÁNH GIÁ KNN
# ================================================================
def extract_deep_features(X, cache_path=None):
    """Trích xuất đặc trưng sâu (Deep Features) bằng MobileNetV3Large pre-trained trên ImageNet"""
    if cache_path and os.path.exists(cache_path):
        print(f"  -> Nap dac trung cache: {cache_path}")
        return np.load(cache_path)

    print(f"  Nap MobileNetV3Large pre-trained de trich xuat dac trung...")
    base = tf.keras.applications.MobileNetV3Large(
        weights='imagenet', include_top=False, pooling='avg',
        input_shape=(160, 160, 3)
    )

    print(f"  Trich xuat dac trung sau cho {len(X)} anh...")
    X_uint8 = (X * 255.0).astype(np.float32)
    features = base.predict(X_uint8, batch_size=32, verbose=1)

    if cache_path:
        np.save(cache_path, features)
    return features


def evaluate_knn(X_test, y_test, categories):
    pipeline_path = os.path.join(MODELS_DIR, "knn_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"[BO QUA KNN] Khong tim thay '{pipeline_path}'")
        return None

    print("\nDANH GIA KNN (Deep Features + PCA)")
    pipeline = joblib.load(pipeline_path)
    scaler, pca, knn, best_k = (pipeline['scaler'], pipeline['pca'],
                                 pipeline['knn'],    pipeline['best_k'])

    # Dùng cache deep của test nếu có
    X_deep = extract_deep_features(
        X_test, cache_path=os.path.join(PROCESSED_DIR, "X_test_deep.npy"))
    X_scaled = scaler.transform(X_deep)
    X_pca    = pca.transform(X_scaled)
    y_pred   = knn.predict(X_pca)

    print_report(f"K-NN (K={best_k}, Deep Features + PCA)", y_test, y_pred, categories)
    plot_confusion_matrix(
        confusion_matrix(y_test, y_pred), categories,
        title=f"Confusion Matrix — K-NN (K={best_k})",
        save_path=os.path.join(REPORTS_DIR, "knn_confusion_matrix.png"),
        cmap='Greens'
    )
    return accuracy_score(y_test, y_pred)


# ================================================================
# SO SÁNH
# ================================================================
def plot_comparison(cnn_acc, knn_acc, cnn_name="CNN"):
    display_name = cnn_name.replace(" ", "\n")
    models = ['K-NN\n(Deep Features)', display_name]
    accs   = [knn_acc * 100, cnn_acc * 100]
    colors = ['#4CAF50', '#FF7043']

    plt.figure(figsize=(6, 5))
    bars = plt.bar(models, accs, color=colors, width=0.4, edgecolor='black')
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{acc:.2f}%", ha='center', fontsize=12, fontweight='bold')
    plt.ylim(0, 110)
    plt.title("So sanh Accuracy: KNN vs CNN", fontsize=14)
    plt.ylabel("Accuracy (%)")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> Da luu: {path}")


# ================================================================
# MAIN
# ================================================================
def evaluate_models():
    print("=" * 60)
    print("DANH GIA MO HINH — PHAN LOAI RAC THAI")
    print("=" * 60)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    result = load_test_split()
    if result is None:
        return
    X_test, y_test, num_classes = result
    categories = CATEGORIES[:num_classes]

    cnn_acc, cnn_name = evaluate_cnn(X_test, y_test, categories)
    knn_acc = evaluate_knn(X_test, y_test, categories)

    print("\n" + "=" * 60)
    print("  TONG HOP SO SANH")
    print("=" * 60)
    if cnn_acc: print(f"  {cnn_name:<20}: {cnn_acc*100:.2f}%")
    if knn_acc: print(f"  K-NN (Deep Features): {knn_acc*100:.2f}%")

    if cnn_acc and knn_acc:
        diff   = (cnn_acc - knn_acc) * 100
        better = cnn_name if diff > 0 else "K-NN"
        print(f"\n  => {better} vuot hon {abs(diff):.2f} diem %")
        plot_comparison(cnn_acc, knn_acc, cnn_name)

    print(f"\n[HOAN THANH] Bieu do tai '{REPORTS_DIR}/'")


if __name__ == "__main__":
    evaluate_models()