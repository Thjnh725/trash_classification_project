import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog

from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CATEGORIES

def load_splits():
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

def extract_hog_features(X, cache_path=None):
    """Trích xuất đặc trưng HOG từ mảng numpy các ảnh RGB"""
    if cache_path and os.path.exists(cache_path):
        print(f"  -> Nap dac trung HOG cache: {cache_path}")
        return np.load(cache_path)

    print(f"  Trich xuat dac trung HOG cho {len(X)} anh...")
    features = []
    for i, img in enumerate(X):
        # HOG hoạt động tốt nhất trên grayscale hoặc bằng cách tính toán cho từng kênh màu.
        # Ở đây ta truyền nguyên ảnh RGB (skimage 0.19+ hỗ trợ channel_axis)
        fd = hog(img, orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), visualize=False, channel_axis=-1)
        features.append(fd)
        if (i+1) % 500 == 0:
            print(f"    Da xu ly {i+1}/{len(X)} anh...")
            
    features = np.array(features)

    if cache_path:
        np.save(cache_path, features)
        print(f"  -> Da luu dac trung HOG cache: {cache_path}")
    return features

def run_knn_basic():
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("=" * 60)
    print("BUOC 1: NAP DU LIEU DA CHIA SAN")
    print("=" * 60)
    result = load_splits()
    if result is None:
        return
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes = result
    categories_labels = CATEGORIES[:num_classes]

    print("\nBUOC 2: TRICH XUAT DAC TRUNG CO BAN (HOG FEATURES)")
    X_train_hog = extract_hog_features(
        X_train, cache_path=os.path.join(PROCESSED_DIR, "X_train_hog.npy"))
    X_val_hog = extract_hog_features(
        X_val, cache_path=os.path.join(PROCESSED_DIR, "X_val_hog.npy"))
    X_test_hog  = extract_hog_features(
        X_test,  cache_path=os.path.join(PROCESSED_DIR, "X_test_hog.npy"))
    print(f"  HOG Features vector: {X_train_hog.shape[1]} chieu")

    print("\nBUOC 3: CHUAN HOA + PCA")
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_hog)
    X_val_scaled   = scaler.transform(X_val_hog)
    X_test_scaled  = scaler.transform(X_test_hog)

    pca     = PCA(n_components=0.95, svd_solver='full', random_state=42)
    X_tr    = pca.fit_transform(X_train_scaled)
    X_va    = pca.transform(X_val_scaled)
    X_te    = pca.transform(X_test_scaled)
    print(f"  Sau PCA: {X_tr.shape[1]} chieu (giu 95% phuong sai)")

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

    print(f"\n  => Chon K={best_k}  (Accuracy={best_acc*100:.2f}%)")

    print(f"\nBUOC 5: TRAIN KNN CHINH THUC (K={best_k})")
    knn = KNeighborsClassifier(
        n_neighbors=best_k, metric='minkowski', p=2,
        weights='distance', n_jobs=-1)
    knn.fit(X_tr, y_train)
    y_pred = knn.predict(X_te)

    print("\n" + "=" * 60)
    print("KET QUA K-NN CO BAN (HOG)")
    print("=" * 60)
    print(f"  Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=categories_labels))

    plt.figure(figsize=(7, 4))
    plt.plot(list(k_results.keys()), [v*100 for v in k_results.values()], 'go-', linewidth=2)
    for k, v in k_results.items():
        plt.text(k, v*100+0.3, f"{v*100:.1f}%", ha='center', fontsize=9)
    plt.title(f"Accuracy theo K (Basic KNN) — tot nhat: K={best_k}")
    plt.xlabel("K"); plt.ylabel("Accuracy (%)"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "knn_basic_k_search.png"), dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categories_labels, yticklabels=categories_labels)
    plt.title(f"Confusion Matrix K-NN Basic (K={best_k}, HOG+PCA)")
    plt.ylabel("Nhan thuc te"); plt.xlabel("Nhan du doan")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "knn_basic_confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"  Bieu do da luu tai '{REPORTS_DIR}/'")

    pipeline_path = os.path.join(MODELS_DIR, "knn_basic_pipeline.pkl")
    joblib.dump({'scaler': scaler, 'pca': pca, 'knn': knn, 'best_k': best_k},
                pipeline_path)
    print(f"  Pipeline da luu: {pipeline_path}")
    print("\n[HOAN THANH]")

if __name__ == "__main__":
    run_knn_basic()
