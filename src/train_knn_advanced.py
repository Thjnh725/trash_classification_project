import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog

# ================================================================
# CẤU HÌNH — lấy từ src/config.py
# ================================================================
from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CATEGORIES


def load_splits():
    """Nạp thẳng train/val/test đã lưu sẵn."""
    required = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test", "meta"]
    missing  = [f for f in required
                if not os.path.exists(os.path.join(PROCESSED_DIR, f"{f}.npy"))]
    if missing:
        print(f"[LOI] Thieu file: {missing}\n  -> Chay create_dataset.py truoc!")
        return None

    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    meta    = np.load(os.path.join(PROCESSED_DIR, "meta.npy"))
    num_classes = int(meta[0])

    print(f"  Train: {X_train.shape}  |  Val: {X_val.shape}  |  Test: {X_test.shape}")
    print(f"  Classes: {num_classes}")
    return X_train, X_val, X_test, y_train, y_val, y_test, num_classes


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
        print(f"  -> Da luu dac trung cache: {cache_path}")
    return features


def run_knn():
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ----------------------------------------------------------------
    # 1. NẠP DỮ LIỆU ĐÃ CHIA SẴN
    # ----------------------------------------------------------------
    print("=" * 60)
    print("BUOC 1: NAP DU LIEU DA CHIA SAN")
    print("=" * 60)
    result = load_splits()
    if result is None:
        return
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes = result
    categories_labels = CATEGORIES[:num_classes]

    # ----------------------------------------------------------------
    # 2. TRÍCH XUẤT ĐẶC TRƯNG SÂU DEEP FEATURES (có cache)
    # ----------------------------------------------------------------
    print("\nBUOC 2: TRICH XUAT DAC TRUNG SAU (DEEP FEATURES)")
    X_train_deep = extract_deep_features(
        X_train, cache_path=os.path.join(PROCESSED_DIR, "X_train_deep.npy"))
    X_val_deep = extract_deep_features(
        X_val, cache_path=os.path.join(PROCESSED_DIR, "X_val_deep.npy"))
    X_test_deep  = extract_deep_features(
        X_test,  cache_path=os.path.join(PROCESSED_DIR, "X_test_deep.npy"))
    print(f"  Deep Features vector: {X_train_deep.shape[1]} chieu")

    # ----------------------------------------------------------------
    # 3. CHUẨN HÓA + PCA
    # ----------------------------------------------------------------
    print("\nBUOC 3: CHUAN HOA + PCA")
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_deep)
    X_val_scaled   = scaler.transform(X_val_deep)
    X_test_scaled  = scaler.transform(X_test_deep)

    pca     = PCA(n_components=0.95, svd_solver='full', random_state=42)
    X_tr    = pca.fit_transform(X_train_scaled)
    X_va    = pca.transform(X_val_scaled)
    X_te    = pca.transform(X_test_scaled)
    print(f"  Sau PCA: {X_tr.shape[1]} chieu (giu 95% phuong sai)")

    # ----------------------------------------------------------------
    # 4. KHẢO SÁT K
    # ----------------------------------------------------------------
    print("\nBUOC 4: KHAO SAT K")
    best_k, best_acc, k_results = 5, 0, {}

    for k in [3, 5, 7, 9, 11]:
        knn_tmp = KNeighborsClassifier(
            n_neighbors=k, metric='minkowski', p=2,
            weights='distance', n_jobs=-1)
        knn_tmp.fit(X_tr, y_train)
        acc = knn_tmp.score(X_va, y_val)
        k_results[k] = acc
        print(f"  K={k:2d}  -> Validation Acc: {acc*100:.2f}%")
        if acc > best_acc:
            best_acc, best_k = acc, k

    print(f"\n  => Chon K={best_k}  (Validation Accuracy={best_acc*100:.2f}%)")

    # ----------------------------------------------------------------
    # 5. TRAIN CHÍNH THỨC
    # ----------------------------------------------------------------
    print(f"\nBUOC 5: TRAIN KNN CHINH THUC (K={best_k})")
    knn = KNeighborsClassifier(
        n_neighbors=best_k, metric='minkowski', p=2,
        weights='distance', n_jobs=-1)
    knn.fit(X_tr, y_train)
    y_pred = knn.predict(X_te)

    # ----------------------------------------------------------------
    # 6. BÁO CÁO
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("KET QUA K-NN")
    print("=" * 60)
    print(f"  Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=categories_labels))

    # Biểu đồ K search
    plt.figure(figsize=(7, 4))
    plt.plot(list(k_results.keys()), [v*100 for v in k_results.values()], 'go-', linewidth=2)
    for k, v in k_results.items():
        plt.text(k, v*100+0.3, f"{v*100:.1f}%", ha='center', fontsize=9)
    plt.title(f"Accuracy theo K (Advanced KNN) — tot nhat: K={best_k}")
    plt.xlabel("K"); plt.ylabel("Accuracy (%)"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "knn_advanced_k_search.png"), dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=categories_labels, yticklabels=categories_labels)
    plt.title(f"Confusion Matrix K-NN Advanced (K={best_k}, MobileNetV3+PCA)")
    plt.ylabel("Nhan thuc te"); plt.xlabel("Nhan du doan")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "knn_advanced_confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"  Bieu do da luu tai '{REPORTS_DIR}/'")

    # Lưu pipeline
    pipeline_path = os.path.join(MODELS_DIR, "knn_advanced_pipeline.pkl")
    joblib.dump({'scaler': scaler, 'pca': pca, 'knn': knn, 'best_k': best_k},
                pipeline_path)
    print(f"  Pipeline da luu: {pipeline_path}")
    print("\n[HOAN THANH]")


if __name__ == "__main__":
    run_knn()