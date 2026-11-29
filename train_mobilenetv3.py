"""
train_mobilenetv3.py -- Implementasi & Pelatihan Model MobileNetV3-Large (Transfer Learning)
Proyek: Klasifikasi Sampah Rumah Tangga Berbasis Computer Vision
Mata Kuliah Computer Vision | Anggota 2 (Model Engineer - MobileNetV3)

Skrip ini sengaja dibuat identik dengan train_efficientnet.py. Yang berbeda hanya backbone
(MobileNetV3Large), nama folder hasil, dan judul grafik, supaya perbandingan kedua model adil.

Protokol Pelatihan Standar (Identik untuk perbandingan apple-to-apple):
- Seed deterministik: 42
- Input size: 224x224 RGB
- Augmentasi data latih: RandomFlip, RandomRotation, RandomZoom, RandomContrast
- Class weights otomatis dimuat dari dataset_final/class_weights.json
- Tahap 1 (Feature Extraction): Base model di-freeze (15 epoch, lr=1e-3)
- Tahap 2 (Fine-Tuning): Unfreeze 30 layer teratas (15 epoch, lr=1e-5)
"""

import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# 1. KONFIGURASI & REPRODUCIBILITY (SEED 42)
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_DIR = Path("dataset_final")
OUTPUT_DIR = Path("results_mobilenetv3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE_1 = 15  # Feature extraction
EPOCHS_STAGE_2 = 15  # Fine-tuning


def load_datasets():
    """Memuat dataset train, val, dan test dari struktur folder Anggota 1."""
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    test_dir = DATASET_DIR / "test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Folder {train_dir} tidak ditemukan! "
            "Jalankan 'python build_from_splits.py' terlebih dahulu."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names
    print(f"Urutan Kelas Terdeteksi: {class_names}")

    # Optimasi performa pipeline pembacaan data
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def load_class_weights(class_names):
    """Memuat class_weights.json dari Anggota 1 dan memetakannya ke indeks kelas."""
    cw_path = DATASET_DIR / "class_weights.json"
    with open(cw_path, "r") as f:
        cw_dict = json.load(f)

    # Mapping nama kelas ke indeks integer sesuai urutan image_dataset_from_directory
    class_weights = {idx: cw_dict[name] for idx, name in enumerate(class_names)}
    print(f"Class Weights Diterapkan: {class_weights}")
    return class_weights


def build_mobilenetv3(num_classes):
    """Membangun arsitektur MobileNetV3-Large dengan Augmentasi & Classification Head."""
    # Layer Augmentasi Data
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            layers.RandomRotation(0.2, seed=SEED),
            layers.RandomZoom(0.15, seed=SEED),
            layers.RandomContrast(0.15, seed=SEED),
        ],
        name="data_augmentation",
    )

    # Backbone MobileNetV3-Large (Pre-trained ImageNet)
    # include_preprocessing=True -> normalisasi piksel 0-255 dilakukan di dalam model,
    # sama seperti backbone pada train_efficientnet.py, jadi tidak ada normalisasi manual.
    base_model = MobileNetV3Large(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_preprocessing=True,
    )
    base_model.trainable = False  

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3, seed=SEED)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="MobileNetV3Large_TrashClassifier")
    return model, base_model


def plot_training_history(history_1, history_2):
    """Menyimpan grafik Akurasi dan Loss dari gabungan Tahap 1 & Tahap 2."""
    acc = history_1.history["accuracy"] + history_2.history["accuracy"]
    val_acc = history_1.history["val_accuracy"] + history_2.history["val_accuracy"]
    loss = history_1.history["loss"] + history_2.history["loss"]
    val_loss = history_1.history["val_loss"] + history_2.history["val_loss"]

    epochs_range = range(1, len(acc) + 1)
    fine_tune_start = len(history_1.history["accuracy"])

    plt.figure(figsize=(14, 5))

    # Plot Akurasi
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.axvline(fine_tune_start, color="gray", linestyle="--", label="Mulai Fine-Tuning")
    plt.title("MobileNetV3-Large: Training & Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.axvline(fine_tune_start, color="gray", linestyle="--", label="Mulai Fine-Tuning")
    plt.title("MobileNetV3-Large: Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=300)
    plt.close()


def evaluate_model(model, test_ds, class_names):
    """Mengevaluasi model pada data uji (Test Set) dan menyimpan metrik."""
    print("\n--- EVALUASI PADA DATA UJI (TEST SET) ---")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")

    # Prediksi seluruh data uji
    y_true = np.concatenate([y for _, y in test_ds], axis=0)
    y_true_idx = np.argmax(y_true, axis=1)

    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred_idx = np.argmax(y_pred_probs, axis=1)

    # Classification Report (Precision, Recall, F1-Score)
    report_str = classification_report(
        y_true_idx, y_pred_idx, target_names=class_names, digits=4
    )
    print("\nClassification Report:\n", report_str)

    with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        f.write(report_str)

    # Confusion Matrix
    cm = confusion_matrix(y_true_idx, y_pred_idx)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix - MobileNetV3-Large (Test Set)")
    plt.ylabel("Label Aktual")
    plt.xlabel("Label Prediksi")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()


def main():
    train_ds, val_ds, test_ds, class_names = load_datasets()
    class_weights = load_class_weights(class_names)

    model, base_model = build_mobilenetv3(num_classes=len(class_names))
    model.summary()

    # TAHAP 1: FEATURE EXTRACTION (BASE FROZEN)
    print("\n=== TAHAP 1: FEATURE EXTRACTION ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_1 = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE_1,
        class_weight=class_weights,
        callbacks=callbacks_1,
    )

    # TAHAP 2: FINE-TUNING (UNFREEZE TOP LAYERS)
    print("\n=== TAHAP 2: FINE-TUNING ===")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = OUTPUT_DIR / "best_mobilenetv3_large.keras"
    callbacks_2 = [
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]

    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE_2,
        class_weight=class_weights,
        callbacks=callbacks_2,
    )

    plot_training_history(history_1, history_2)
    evaluate_model(model, test_ds, class_names)
    print(f"\nSeluruh hasil dan model tersimpan di folder: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()