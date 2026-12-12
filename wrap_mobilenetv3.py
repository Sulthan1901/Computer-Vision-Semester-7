"""
wrap_mobilenetv3.py -- Menempelkan lapisan normalisasi di depan model MobileNetV3-Large.

Kenapa skrip ini perlu:
Model MobileNetV3-Large dari notebook Diva dilatih dengan normalisasi manual di luar model
(gambar dibagi 255, dikurangi mean ImageNet, lalu dibagi std ImageNet) dan
include_preprocessing=False. Sementara evaluate_models.py dan app.py mengirim gambar mentah
(piksel 0 sampai 255), sama seperti untuk EfficientNet-B0 yang normalisasinya ada di dalam model.

Skrip ini membuat model baru:
    gambar mentah -> Rescaling(1/255) -> Normalization(mean, std ImageNet) -> model Diva
Bobot model Diva tidak diubah sama sekali, jadi prediksinya identik dengan aslinya.

Pemakaian (dari folder utama repo, setelah python build_from_splits.py):
    python wrap_mobilenetv3.py

Hasil:
    results_mobilenetv3/best_mobilenetv3_large_raw.keras  -> model asli Diva (arsip, tidak diubah)
    results_mobilenetv3/best_mobilenetv3_large.keras      -> model terbungkus, dipakai evaluasi dan demo
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results_mobilenetv3"
MODEL_PATH = RESULTS_DIR / "best_mobilenetv3_large.keras"
RAW_PATH = RESULTS_DIR / "best_mobilenetv3_large_raw.keras"
TEST_DIR = ROOT / "dataset_final" / "test"
TRAIN_DIR = ROOT / "dataset_final" / "train"
IMG_SIZE = (224, 224)

# Sama persis dengan yang dipakai di notebook Diva
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def is_already_wrapped(model):
    return any(isinstance(layer, layers.Normalization) for layer in model.layers)


def prepare_raw_model():
    """Pastikan model asli Diva tersimpan sebagai *_raw.keras dan kembalikan model itu."""
    if RAW_PATH.exists():
        print(f"Memakai model asli yang sudah diarsipkan: {RAW_PATH.name}")
        return tf.keras.models.load_model(RAW_PATH)

    if not MODEL_PATH.exists():
        sys.exit(f"Model tidak ditemukan: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    if is_already_wrapped(model):
        sys.exit(
            f"{MODEL_PATH.name} sudah terbungkus normalisasi, tetapi {RAW_PATH.name} tidak ada. "
            "Kembalikan model asli Diva ke results_mobilenetv3/ lalu jalankan ulang."
        )

    shutil.copy2(MODEL_PATH, RAW_PATH)
    print(f"Model asli Diva diarsipkan sebagai: {RAW_PATH.name}")
    return model


def build_wrapped_model(raw_model):
    inputs = layers.Input(shape=IMG_SIZE + (3,), name="gambar_mentah_0_255")
    x = layers.Rescaling(1.0 / 255.0, name="rescaling_0_1")(inputs)
    x = layers.Normalization(
        mean=IMAGENET_MEAN.tolist(),
        variance=(IMAGENET_STD ** 2).tolist(),
        name="normalisasi_imagenet",
    )(x)
    outputs = raw_model(x, training=False)
    return models.Model(inputs, outputs, name="MobileNetV3_Large_6Class_dengan_normalisasi")


def verify(raw_model, wrapped_model):
    """Bandingkan prediksi model asli (input dinormalisasi manual) dengan model terbungkus
    (input mentah) pada seluruh data test."""
    if not TEST_DIR.is_dir() or not TRAIN_DIR.is_dir():
        print(
            "\nPeringatan: dataset_final belum ada, verifikasi dilewati. "
            "Jalankan python build_from_splits.py lalu jalankan skrip ini lagi."
        )
        return

    class_names = sorted(p.name for p in TRAIN_DIR.iterdir() if p.is_dir())
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=32,
        shuffle=False,
        label_mode="int",
    )

    y_true, raw_probs, wrapped_probs = [], [], []
    for images, labels in test_ds:
        normalized = (images / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        raw_probs.append(raw_model(normalized, training=False).numpy())
        wrapped_probs.append(wrapped_model(images, training=False).numpy())
        y_true.append(labels.numpy())

    y_true = np.concatenate(y_true)
    raw_probs = np.concatenate(raw_probs)
    wrapped_probs = np.concatenate(wrapped_probs)
    raw_pred = raw_probs.argmax(axis=1)
    wrapped_pred = wrapped_probs.argmax(axis=1)

    same_predictions = int(np.sum(raw_pred == wrapped_pred))
    max_diff = float(np.max(np.abs(raw_probs - wrapped_probs)))
    print("\n--- Verifikasi pada data test ---")
    print(f"Jumlah gambar test           : {len(y_true)}")
    print(f"Accuracy model asli          : {np.mean(raw_pred == y_true):.4f}")
    print(f"Accuracy model terbungkus    : {np.mean(wrapped_pred == y_true):.4f}")
    print(f"Prediksi yang sama           : {same_predictions}/{len(y_true)}")
    print(f"Selisih probabilitas maksimum: {max_diff:.2e}")

    if same_predictions != len(y_true):
        sys.exit("Prediksi berbeda. Model terbungkus TIDAK disimpan sebagai model utama.")


def main():
    raw_model = prepare_raw_model()
    if raw_model.output_shape[-1] != 6:
        sys.exit(f"Model memiliki {raw_model.output_shape[-1]} output, seharusnya 6.")

    wrapped_model = build_wrapped_model(raw_model)
    verify(raw_model, wrapped_model)

    wrapped_model.save(MODEL_PATH)
    print(f"\nModel terbungkus disimpan sebagai: {MODEL_PATH.name}")
    print("Sekarang evaluate_models.py dan app.py bisa langsung dipakai.")


if __name__ == "__main__":
    main()