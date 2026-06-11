import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from skimage.feature import hog

# ================================================================
# CẤU HÌNH — lấy từ src/config.py
# ================================================================
from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CATEGORIES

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
# ĐÁNH GIÁ KNN CƠ BẢN (HOG + PCA)
# ================================================================
def extract_hog_features(X, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    features = []
    for i, img in enumerate(X):
        fd = hog(img, orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), visualize=False, channel_axis=-1)
        features.append(fd)
    features = np.array(features)
    if cache_path:
        np.save(cache_path, features)
    return features

def evaluate_knn_basic(X_test, y_test, categories):
    pipeline_path = os.path.join(MODELS_DIR, "knn_basic_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"[BO QUA] Khong tim thay '{pipeline_path}'")
        return None

    print("\nDANH GIA KNN CO BAN (HOG + PCA)")
    pipeline = joblib.load(pipeline_path)
    scaler, pca, knn, best_k = (pipeline['scaler'], pipeline['pca'], pipeline['knn'], pipeline['best_k'])

    X_hog = extract_hog_features(X_test, cache_path=os.path.join(PROCESSED_DIR, "X_test_hog.npy"))
    X_scaled = scaler.transform(X_hog)
    X_pca    = pca.transform(X_scaled)
    y_pred   = knn.predict(X_pca)

    print_report(f"KNN Basic (K={best_k}, HOG + PCA)", y_test, y_pred, categories)
    plot_confusion_matrix(
        confusion_matrix(y_test, y_pred), categories,
        title=f"Confusion Matrix — KNN Basic (K={best_k})",
        save_path=os.path.join(REPORTS_DIR, "knn_basic_eval_confusion_matrix.png"),
        cmap='Blues'
    )
    return accuracy_score(y_test, y_pred)

# ================================================================
# ĐÁNH GIÁ KNN NÂNG CAO (MobileNetV3 + PCA)
# ================================================================
def extract_deep_features(X, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    base = tf.keras.applications.MobileNetV3Large(
        weights='imagenet', include_top=False, pooling='avg',
        input_shape=(160, 160, 3)
    )
    X_uint8 = (X * 255.0).astype(np.float32)
    features = base.predict(X_uint8, batch_size=32, verbose=0)
    if cache_path:
        np.save(cache_path, features)
    return features

def evaluate_knn_advanced(X_test, y_test, categories):
    pipeline_path = os.path.join(MODELS_DIR, "knn_advanced_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"[BO QUA] Khong tim thay '{pipeline_path}'")
        return None

    print("\nDANH GIA KNN NANG CAO (MobileNetV3 + PCA)")
    pipeline = joblib.load(pipeline_path)
    scaler, pca, knn, best_k = (pipeline['scaler'], pipeline['pca'], pipeline['knn'], pipeline['best_k'])

    X_deep = extract_deep_features(X_test, cache_path=os.path.join(PROCESSED_DIR, "X_test_deep.npy"))
    X_scaled = scaler.transform(X_deep)
    X_pca    = pca.transform(X_scaled)
    y_pred   = knn.predict(X_pca)

    print_report(f"KNN Advanced (K={best_k}, MobileNetV3 + PCA)", y_test, y_pred, categories)
    plot_confusion_matrix(
        confusion_matrix(y_test, y_pred), categories,
        title=f"Confusion Matrix — KNN Advanced (K={best_k})",
        save_path=os.path.join(REPORTS_DIR, "knn_advanced_eval_confusion_matrix.png"),
        cmap='Greens'
    )
    return accuracy_score(y_test, y_pred)

# ================================================================
# SO SÁNH
# ================================================================
def plot_comparison(basic_acc, advanced_acc):
    models = ['KNN Cơ Bản\n(HOG)', 'KNN Nâng Cao\n(MobileNetV3)']
    accs   = [basic_acc * 100, advanced_acc * 100]
    colors = ['#2196F3', '#4CAF50']

    plt.figure(figsize=(6, 5))
    bars = plt.bar(models, accs, color=colors, width=0.4, edgecolor='black')
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{acc:.2f}%", ha='center', fontsize=12, fontweight='bold')
    plt.ylim(0, 110)
    plt.title("So sanh Accuracy: KNN Basic vs KNN Advanced", fontsize=14)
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

    basic_acc = evaluate_knn_basic(X_test, y_test, categories)
    advanced_acc = evaluate_knn_advanced(X_test, y_test, categories)

    print("\n" + "=" * 60)
    print("  TONG HOP SO SANH")
    print("=" * 60)
    if basic_acc: print(f"  KNN Cơ Bản (HOG)       : {basic_acc*100:.2f}%")
    if advanced_acc: print(f"  KNN Nâng Cao (MobileNet): {advanced_acc*100:.2f}%")

    if basic_acc and advanced_acc:
        diff   = (advanced_acc - basic_acc) * 100
        better = "KNN Nâng Cao" if diff > 0 else "KNN Cơ Bản"
        print(f"\n  => {better} vuot hon {abs(diff):.2f} diem %")
        plot_comparison(basic_acc, advanced_acc)

    print(f"\n[HOAN THANH] Bieu do tai '{REPORTS_DIR}/'")

if __name__ == "__main__":
    evaluate_models()