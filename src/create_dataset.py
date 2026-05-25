import os
import cv2
import gc
import numpy as np
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

# ================================================================
# CẤU HÌNH — lấy từ src/config.py
# ================================================================
from src.config import RAW_DATA_DIR, PROCESSED_DIR, CATEGORIES, IMG_SIZE, MAX_PER_CLASS


def create_dataset():
    if not os.path.exists(RAW_DATA_DIR):
        print(f"[LỖI] Không tìm thấy thư mục: '{RAW_DATA_DIR}'")
        return

    est_gb = MAX_PER_CLASS * len(CATEGORIES) * IMG_SIZE * IMG_SIZE * 3 * 4 / 1e9
    print(f"Ước tính RAM tối đa: ~{est_gb:.1f} GB\n")

    # ----------------------------------------------------------------
    # BƯỚC 1: ĐỌC ẢNH TỪNG CLASS
    # ----------------------------------------------------------------
    all_X, all_y = [], []

    for category in CATEGORIES:
        path = os.path.join(RAW_DATA_DIR, category)
        if not os.path.exists(path):
            print(f"[BỎ QUA] '{category}' — không có thư mục.")
            continue

        class_num = CATEGORIES.index(category)
        img_files = [f for f in os.listdir(path)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]

        batch, count = [], 0
        for img_name in img_files:
            if count >= MAX_PER_CLASS:
                break
            try:
                img = cv2.imread(os.path.join(path, img_name), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                img = img.astype('float32') / 255.0
                batch.append(img)
                count += 1
            except:
                pass

        if batch:
            all_X.append(np.array(batch, dtype=np.float32))
            all_y.append(np.full(len(batch), class_num, dtype=np.int32))
            print(f"  [{category:<10}] {count} anh  (~{all_X[-1].nbytes/1e6:.0f} MB)")

        del batch
        gc.collect()

    if not all_X:
        print("[THAT BAI] Khong doc duoc anh nao.")
        return

    # ----------------------------------------------------------------
    # BƯỚC 2: GHÉP, SHUFFLE, LƯU TOÀN BỘ
    # ----------------------------------------------------------------
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    del all_X, all_y
    gc.collect()

    X, y = shuffle(X, y, random_state=42)
    print(f"\n  Tong: {X.shape}  |  RAM: ~{X.nbytes/1e9:.2f} GB")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, "X_data.npy"), X)
    np.save(os.path.join(PROCESSED_DIR, "y_labels.npy"), y)

    print("\n  Phan bo mau:")
    for i, cat in enumerate(CATEGORIES):
        n = int(np.sum(y == i))
        if n > 0:
            print(f"    {cat:<12}: {n} mau")

    # ----------------------------------------------------------------
    # BƯỚC 3: CHIA VÀ LƯU TRAIN / VAL / TEST (70 / 15 / 15)
    # ----------------------------------------------------------------
    print("\n  Dang chia tap Train / Val / Test (70 / 15 / 15)...")
    num_classes = len(np.unique(y))

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

    del X, y, X_tmp, y_tmp
    gc.collect()

    print(f"    Train : {X_train.shape}")
    print(f"    Val   : {X_val.shape}")
    print(f"    Test  : {X_test.shape}")

    splits = {
        "X_train": X_train, "y_train": y_train,
        "X_val"  : X_val,   "y_val"  : y_val,
        "X_test" : X_test,  "y_test" : y_test,
    }
    for name, arr in splits.items():
        fpath = os.path.join(PROCESSED_DIR, f"{name}.npy")
        np.save(fpath, arr)
        print(f"    Da luu {name}.npy  ({arr.nbytes/1e6:.0f} MB)")

    # Lưu metadata (num_classes, img_size) để các file khác đọc
    np.save(os.path.join(PROCESSED_DIR, "meta.npy"),
            np.array([num_classes, IMG_SIZE], dtype=np.int32))

    del X_train, X_val, X_test, y_train, y_val, y_test
    gc.collect()

    print(f"\n[HOAN THANH] Tat ca da luu tai '{PROCESSED_DIR}/'")
    print("  Files: X_train, X_val, X_test, y_train, y_val, y_test, meta, X_data, y_labels")


if __name__ == "__main__":
    create_dataset()