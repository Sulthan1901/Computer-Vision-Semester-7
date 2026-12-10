"""Local Gradio demo for comparing both trained image classifiers."""

from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
# Urutan harus sama dengan urutan folder (alfabetis) saat training
CLASS_NAMES = ("kaca", "karton", "kertas", "logam", "plastik", "residu")
MODEL_PATHS = {
    "EfficientNet-B0": ROOT / "results_efficientnet_b0" / "best_efficientnet_b0.keras",
    "MobileNetV3-Large": ROOT / "results_mobilenetv3" / "best_mobilenetv3_large.keras",
}


def load_models():
    missing_paths = [
        f"{name}: {path}" for name, path in MODEL_PATHS.items() if not path.is_file()
    ]
    if missing_paths:
        raise FileNotFoundError(
            "Checkpoint model tidak ditemukan:\n  " + "\n  ".join(missing_paths)
        )

    models = {
        name: tf.keras.models.load_model(path) for name, path in MODEL_PATHS.items()
    }
    for name, model in models.items():
        if model.output_shape[-1] != len(CLASS_NAMES):
            raise ValueError(
                f"Checkpoint {name} memiliki {model.output_shape[-1]} output; "
                f"yang diharapkan {len(CLASS_NAMES)}."
            )
    return models


MODELS = load_models()


def predict_image(image):
    if image is None:
        raise gr.Error("Unggah gambar terlebih dahulu.")

    image = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    batch = np.asarray(image, dtype=np.float32)[np.newaxis, ...]

    predictions = []
    for model in MODELS.values():
        probabilities = model(batch, training=False).numpy()[0]
        predictions.append(
            {
                class_name: float(probability)
                for class_name, probability in zip(CLASS_NAMES, probabilities)
            }
        )
    return predictions


with gr.Blocks(title="Perbandingan Model Klasifikasi Sampah") as demo:
    gr.Markdown(
        "# Demo Klasifikasi Sampah\n"
        "Unggah satu gambar untuk membandingkan prediksi EfficientNet-B0 dan "
        "MobileNetV3-Large."
    )
    image_input = gr.Image(type="pil", label="Gambar sampah")
    predict_button = gr.Button("Klasifikasikan", variant="primary")
    with gr.Row():
        efficientnet_output = gr.Label(
            num_top_classes=len(CLASS_NAMES), label="EfficientNet-B0"
        )
        mobilenet_output = gr.Label(
            num_top_classes=len(CLASS_NAMES), label="MobileNetV3-Large"
        )
    predict_button.click(
        fn=predict_image,
        inputs=image_input,
        outputs=[efficientnet_output, mobilenet_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)