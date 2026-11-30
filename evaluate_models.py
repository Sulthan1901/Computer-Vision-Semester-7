"""Evaluate both trained classifiers on the shared, held-out test split."""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_PATHS = {
    "EfficientNet-B0": ROOT / "results_efficientnet_b0" / "best_efficientnet_b0.keras",
    "MobileNetV3-Large": ROOT / "results_mobilenetv3" / "best_mobilenetv3_large.keras",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate EfficientNet-B0 and MobileNetV3 on the shared test split."
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset_final")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_comparison")
    parser.add_argument(
        "--efficientnet-path", type=Path, default=MODEL_PATHS["EfficientNet-B0"]
    )
    parser.add_argument(
        "--mobilenetv3-path", type=Path, default=MODEL_PATHS["MobileNetV3-Large"]
    )
    return parser.parse_args()


def load_test_dataset(dataset_dir, class_names):
    test_dir = dataset_dir / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Folder test tidak ditemukan: {test_dir}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    return test_ds.prefetch(tf.data.AUTOTUNE)


def measure_single_image_latency(model, test_ds):
    """Measure model-call latency, excluding image decoding and preprocessing."""
    first_images, _ = next(iter(test_ds))
    warmup_image = first_images[:1]
    for _ in range(10):
        model(warmup_image, training=False).numpy()

    timings_ms = []
    for images, _ in test_ds:
        for image in tf.unstack(images):
            start = time.perf_counter()
            model(image[tf.newaxis, ...], training=False).numpy()
            timings_ms.append((time.perf_counter() - start) * 1000)

    values = np.asarray(timings_ms, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Tidak ada gambar pada dataset test untuk mengukur latency.")
    return {
        "mean_ms_per_image": float(np.mean(values)),
        "median_ms_per_image": float(np.median(values)),
        "p95_ms_per_image": float(np.percentile(values, 95)),
        "images_per_second": float(1000 / np.mean(values)),
    }


def evaluate_one_model(model_name, model_path, test_ds, y_true, class_names):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {model_name} tidak ditemukan: {model_path}. "
            "Latih model terlebih dahulu atau berikan path checkpoint yang benar."
        )

    model = tf.keras.models.load_model(model_path)
    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            f"Checkpoint {model_name} memiliki {model.output_shape[-1]} output, "
            f"sedangkan test set memiliki {len(class_names)} kelas."
        )

    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    if len(y_pred) != len(y_true):
        raise ValueError(
            f"Jumlah prediksi {model_name} ({len(y_pred)}) tidak sama dengan "
            f"jumlah label test ({len(y_true)})."
        )

    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    confusion_pairs = []
    for i in range(len(class_names)):
        for j in range(i + 1, len(class_names)):
            count = int(matrix[i, j] + matrix[j, i])
            if count:
                confusion_pairs.append(
                    {
                        "classes": [class_names[i], class_names[j]],
                        "total_misclassifications": count,
                        "actual_first_predicted_second": int(matrix[i, j]),
                        "actual_second_predicted_first": int(matrix[j, i]),
                    }
                )
    confusion_pairs.sort(
        key=lambda pair: pair["total_misclassifications"], reverse=True
    )

    latency = measure_single_image_latency(model, test_ds)
    return {
        "accuracy": float(report["accuracy"]),
        "macro_avg": report["macro avg"],
        "weighted_avg": report["weighted avg"],
        "per_class": {name: report[name] for name in class_names},
        "confusion_matrix": matrix.tolist(),
        "most_confused_class_pairs": confusion_pairs,
        "inference_latency": latency,
        "classification_report": report_text,
    }


def plot_results(results, y_true, class_names, output_dir):
    model_names = list(results)
    metric_values = {
        "Accuracy": [
            results[name]["accuracy"] for name in model_names
        ],
        "Macro Precision": [
            results[name]["macro_avg"]["precision"] for name in model_names
        ],
        "Macro Recall": [
            results[name]["macro_avg"]["recall"] for name in model_names
        ],
        "Macro F1-Score": [
            results[name]["macro_avg"]["f1-score"] for name in model_names
        ],
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metric_values))
    width = 0.35
    for index, name in enumerate(model_names):
        values = [metric_values[metric][index] for metric in metric_values]
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x, list(metric_values))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Metrik pada Test Set")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "metric_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(model_names))
    width = 0.24
    latency_metrics = [
        ("Rata-rata", "mean_ms_per_image"),
        ("Median", "median_ms_per_image"),
        ("P95", "p95_ms_per_image"),
    ]
    for index, (label, key) in enumerate(latency_metrics):
        values = [results[name]["inference_latency"][key] for name in model_names]
        bars = ax.bar(x + (index - 1) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(x, model_names)
    ax.set_ylabel("Milidetik per gambar (lebih rendah lebih cepat)")
    ax.set_title("Waktu Inferensi per Gambar")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "inference_latency.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(model_names), figsize=(7 * len(model_names), 6))
    for ax, name in zip(np.atleast_1d(axes), model_names):
        matrix = np.asarray(results[name]["confusion_matrix"])
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=row_totals != 0,
        )
        sns.heatmap(
            normalized,
            annot=matrix,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    fig.suptitle(
        "Confusion Matrix pada Test Set (jumlah; warna = proporsi per kelas aktual)"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=300)
    plt.close(fig)

    supports = np.bincount(y_true, minlength=len(class_names))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        class_names, supports, color=sns.color_palette("Blues", len(class_names))
    )
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Jumlah gambar")
    ax.set_title("Distribusi Kelas pada Test Set")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_class_distribution.png", dpi=300)
    plt.close(fig)


def main():
    args = parse_args()
    model_paths = {
        "EfficientNet-B0": args.efficientnet_path,
        "MobileNetV3-Large": args.mobilenetv3_path,
    }
    missing_models = [
        f"{name}: {path}" for name, path in model_paths.items() if not path.is_file()
    ]
    if missing_models:
        raise FileNotFoundError(
            "Checkpoint model berikut belum tersedia:\n  "
            + "\n  ".join(missing_models)
        )

    train_dir = args.dataset_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Folder train tidak ditemukan: {train_dir}")
    class_names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if not class_names:
        raise ValueError(f"Tidak ada folder kelas di {train_dir}")

    test_ds = load_test_dataset(args.dataset_dir, class_names)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    if y_true.size == 0:
        raise ValueError("Dataset test kosong.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, path in model_paths.items():
        print(f"\n--- Evaluasi {name} ---")
        results[name] = evaluate_one_model(name, path, test_ds, y_true, class_names)
        model_result = results[name]
        print(model_result["classification_report"])
        print(
            "Inference latency: "
            f"{model_result['inference_latency']['mean_ms_per_image']:.3f} ms/gambar "
            "(rata-rata)"
        )
        print("Pasangan kelas yang paling sering tertukar:")
        if model_result["most_confused_class_pairs"]:
            for pair in model_result["most_confused_class_pairs"]:
                print(
                    f"  {pair['classes'][0]} <-> {pair['classes'][1]}: "
                    f"{pair['total_misclassifications']} gambar"
                )
        else:
            print("  Tidak ada salah klasifikasi antar kelas.")

    serializable_results = {
        name: {
            key: value
            for key, value in model_result.items()
            if key != "classification_report"
        }
        for name, model_result in results.items()
    }
    output_json = {
        "test_samples": int(len(y_true)),
        "class_names": class_names,
        "test_class_counts": {
            name: int(count)
            for name, count in zip(
                class_names, np.bincount(y_true, minlength=len(class_names))
            )
        },
        "models": serializable_results,
    }
    with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(output_json, file, indent=2, ensure_ascii=False)

    report_lines = [
        f"Jumlah gambar test: {len(y_true)}",
        f"Urutan kelas: {', '.join(class_names)}",
        "Latency diukur per gambar pada tensor yang sudah dimuat/resized; "
        "waktu baca dan preprocessing gambar tidak termasuk.",
    ]
    rows = []
    for name, model_result in results.items():
        macro = model_result["macro_avg"]
        latency = model_result["inference_latency"]
        rows.append(
            {
                "model": name,
                "accuracy": model_result["accuracy"],
                "macro_precision": macro["precision"],
                "macro_recall": macro["recall"],
                "macro_f1": macro["f1-score"],
                "weighted_f1": model_result["weighted_avg"]["f1-score"],
                "mean_ms_per_image": latency["mean_ms_per_image"],
                "median_ms_per_image": latency["median_ms_per_image"],
                "p95_ms_per_image": latency["p95_ms_per_image"],
                "images_per_second": latency["images_per_second"],
            }
        )
        report_lines.extend(
            [
                "",
                f"=== {name} ===",
                model_result["classification_report"],
                "Latency: "
                f"mean={latency['mean_ms_per_image']:.3f} ms/gambar, "
                f"median={latency['median_ms_per_image']:.3f} ms/gambar, "
                f"P95={latency['p95_ms_per_image']:.3f} ms/gambar, "
                f"throughput={latency['images_per_second']:.2f} gambar/detik",
                "Pasangan kelas paling sering tertukar:",
            ]
        )
        if model_result["most_confused_class_pairs"]:
            report_lines.extend(
                f"- {pair['classes'][0]} <-> {pair['classes'][1]}: "
                f"{pair['total_misclassifications']} gambar "
                f"({pair['actual_first_predicted_second']} dan "
                f"{pair['actual_second_predicted_first']} per arah)"
                for pair in model_result["most_confused_class_pairs"]
            )
        else:
            report_lines.append("- Tidak ada salah klasifikasi antar kelas.")

    with open(
        args.output_dir / "test_classification_report.txt", "w", encoding="utf-8"
    ) as file:
        file.write("\n".join(report_lines) + "\n")
    with open(
        args.output_dir / "model_comparison.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plot_results(results, y_true, class_names, args.output_dir)
    print(f"\nSeluruh hasil evaluasi tersimpan di: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
