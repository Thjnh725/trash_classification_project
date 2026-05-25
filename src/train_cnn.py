import os
import gc
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# ================================================================
# CẤU HÌNH — lấy từ src/config.py
# ================================================================
from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CATEGORIES, BATCH_SIZE

# Tự động kiểm tra thiết bị GPU/CPU để tối ưu hóa hiệu năng và thời gian chạy
gpus = tf.config.list_physical_devices('GPU')
HAS_GPU = len(gpus) > 0

if HAS_GPU:
    print("\n[OK] Đã phát hiện thấy GPU! Sử dụng kiến trúc cao cấp EfficientNetB3.")
    from tensorflow.keras.applications import EfficientNetB3 as BaseNetwork
    from tensorflow.keras.applications.efficientnet import preprocess_input
    MODEL_NAME = "CNN (EfficientNetB3)"
    EPOCHS_PHASE1 = 20
    EPOCHS_PHASE2 = 40
    PATIENCE_PHASE1 = 6
    PATIENCE_PHASE2 = 10
else:
    print("\n[CẢNH BÁO] Không phát hiện thấy GPU! Chuyển sang chế độ CPU tối ưu.")
    print("  -> Sử dụng kiến trúc siêu nhẹ MobileNetV3Large và giảm số epoch để hoàn thành nhanh chóng (~5-10 phút).")
    from tensorflow.keras.applications import MobileNetV3Large as BaseNetwork
    from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
    MODEL_NAME = "CNN (MobileNetV3)"
    EPOCHS_PHASE1 = 6
    EPOCHS_PHASE2 = 30   # Tăng số lượng Epoch Fine-tune theo yêu cầu người dùng
    PATIENCE_PHASE1 = 2
    PATIENCE_PHASE2 = 7   # Tăng patience để đảm bảo Train Acc có thể vượt Val Acc và dừng sớm tối ưu


def load_splits():
    """Nạp thẳng train/val/test đã lưu sẵn — không cần chia lại."""
    required = ["X_train","X_val","X_test","y_train","y_val","y_test","meta"]
    missing  = [f for f in required
                if not os.path.exists(os.path.join(PROCESSED_DIR, f"{f}.npy"))]
    if missing:
        print(f"[LOI] Thieu file: {missing}")
        print("  -> Chay create_dataset.py truoc!")
        return None

    print("  Dang nap du lieu da chia san...")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    meta    = np.load(os.path.join(PROCESSED_DIR, "meta.npy"))
    num_classes, img_size = int(meta[0]), int(meta[1])

    print(f"    Train : {X_train.shape}")
    print(f"    Val   : {X_val.shape}")
    print(f"    Test  : {X_test.shape}")
    print(f"    Classes: {num_classes}  |  IMG_SIZE: {img_size}")
    return X_train, X_val, X_test, y_train, y_val, y_test, num_classes, img_size


def mixup_data(X, y, alpha=0.2):
    """MixUp augmentation — trộn cặp ảnh + nhãn mềm."""
    lam   = np.random.beta(alpha, alpha, size=(len(X), 1, 1, 1)).astype(np.float32)
    idx   = np.random.permutation(len(X))
    X_mix = lam * X + (1 - lam) * X[idx]
    lam_y = lam.reshape(-1, 1)
    y_mix = lam_y * y + (1 - lam_y) * y[idx]
    return X_mix.astype(np.float32), y_mix.astype(np.float32)


def build_model(num_classes, img_size):
    base = BaseNetwork(
        weights='imagenet', include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.15)(x) # Giảm nhẹ cường độ tăng cường ảnh xoay (0.20 -> 0.15) để kéo gần khoảng cách Train/Val
    x = layers.RandomZoom(0.10)(x)     # Giảm nhẹ Zoom (0.15 -> 0.10)
    x = layers.RandomBrightness(0.08)(x) # Giảm nhẹ Brightness (0.10 -> 0.08)
    x = layers.RandomContrast(0.08)(x)   # Giảm nhẹ Contrast (0.10 -> 0.08)

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return tf.keras.Model(inputs, outputs), base


def plot_history(h1, h2, test_acc, img_size):
    acc      = h1.history['accuracy']     + h2.history['accuracy']
    val_acc  = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss     = h1.history['loss']         + h2.history['loss']
    val_loss = h1.history['val_loss']     + h2.history['val_loss']
    split    = len(h1.history['accuracy'])
    r        = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(r, acc,     label='Train')
    ax1.plot(r, val_acc, label='Val')
    ax1.axvline(x=split, color='red', linestyle='--', label='Fine-tune')
    ax1.set_title('Accuracy'); ax1.set_xlabel('Epoch')
    ax1.legend(); ax1.grid(True)

    ax2.plot(r, loss,     label='Train')
    ax2.plot(r, val_loss, label='Val')
    ax2.axvline(x=split, color='red', linestyle='--', label='Fine-tune')
    ax2.set_title('Loss'); ax2.set_xlabel('Epoch')
    ax2.legend(); ax2.grid(True)

    plt.suptitle(f'{MODEL_NAME} ({img_size}px) — Test Accuracy: {test_acc*100:.2f}%',
                 fontsize=13)
    plt.tight_layout()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "cnn_training_history.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Bieu do da luu: {path}")


def run_cnn():
    os.makedirs(MODELS_DIR, exist_ok=True)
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
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, img_size = result

    # ----------------------------------------------------------------
    # 2. PREPROCESS — chuyển [0,1] → chuẩn hóa theo mô hình
    # ----------------------------------------------------------------
    print("\nBUOC 2: PREPROCESS INPUT")
    X_train = preprocess_input((X_train * 255.0).astype(np.float32))
    X_val   = preprocess_input((X_val   * 255.0).astype(np.float32))
    X_test  = preprocess_input((X_test  * 255.0).astype(np.float32))

    # ----------------------------------------------------------------
    # 3. CLASS WEIGHTS + MIXUP
    # ----------------------------------------------------------------
    cw_arr  = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict = {i: w for i, w in enumerate(cw_arr)}
    print(f"  Class weights: { {CATEGORIES[k]: round(v,2) for k,v in cw_dict.items()} }")

    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_val_cat   = tf.keras.utils.to_categorical(y_val,   num_classes)
    y_test_cat  = tf.keras.utils.to_categorical(y_test,  num_classes)

    print("  Ap dung MixUp...")
    X_train_mix, y_train_mix = mixup_data(X_train, y_train_cat, alpha=0.2)
    del X_train
    gc.collect()

    # ----------------------------------------------------------------
    # 4. BUILD MODEL
    # ----------------------------------------------------------------
    print("\nBUOC 3: XAY DUNG MODEL")
    model, base_model = build_model(num_classes, img_size)
    print(f"  Tong params: {model.count_params():,}")

    # ================================================================
    # PHA 1: WARM-UP
    # ================================================================
    print("\n" + "=" * 60)
    print(f"PHA 1: WARM-UP (base dong bang, LR=1e-3, Epochs={EPOCHS_PHASE1})")
    print("=" * 60)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    h1 = model.fit(
        X_train_mix, y_train_mix,
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS_PHASE1, batch_size=BATCH_SIZE,
        class_weight=cw_dict,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', patience=PATIENCE_PHASE1,
                          restore_best_weights=True, verbose=1),
            ModelCheckpoint(os.path.join(MODELS_DIR, "cnn_phase1_best.keras"),
                            monitor='val_accuracy', save_best_only=True, verbose=0),
        ], verbose=1
    )
    print(f"\n  Pha 1 tot nhat: {max(h1.history['val_accuracy'])*100:.2f}%")

    # ================================================================
    # PHA 2: FINE-TUNING
    # ================================================================
    print("\n" + "=" * 60)
    print(f"PHA 2: FINE-TUNING (mo 40 layer cuoi, LR=5e-5, Epochs={EPOCHS_PHASE2})")
    print("=" * 60)

    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False
    print(f"  Layer duoc fine-tune: {sum(1 for l in base_model.layers if l.trainable)}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(5e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    best_model_path = os.path.join(MODELS_DIR, "cnn_trash_model.keras")
    h2 = model.fit(
        X_train_mix, y_train_mix,
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS_PHASE2, batch_size=BATCH_SIZE,
        class_weight=cw_dict,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', patience=PATIENCE_PHASE2,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                              patience=3 if not HAS_GPU else 5, min_lr=1e-7, verbose=1),
            ModelCheckpoint(best_model_path, monitor='val_accuracy',
                            save_best_only=True, verbose=1),
        ], verbose=1
    )
    print(f"\n  Pha 2 tot nhat: {max(h2.history['val_accuracy'])*100:.2f}%")

    # ----------------------------------------------------------------
    # 5. ĐÁNH GIÁ TRÊN TEST SET
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("KET QUA TREN TAP TEST DOC LAP")
    print("=" * 60)
    best = tf.keras.models.load_model(best_model_path)
    loss, acc = best.evaluate(X_test, y_test_cat, batch_size=BATCH_SIZE, verbose=0)
    print(f"  Test Loss    : {loss:.4f}")
    print(f"  Test Accuracy: {acc*100:.2f}%")

    plot_history(h1, h2, acc, img_size)
    print(f"\n[HOAN THANH] Model: {best_model_path}")


if __name__ == "__main__":
    run_cnn()