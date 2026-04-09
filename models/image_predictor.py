from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except Exception:  # pragma: no cover
    tf = None


MODEL_PATHS = [
    Path("models/fibroid_cnn.keras"),
    Path("models/fibroid_cnn.h5"),
]

_MODEL = None
DEFAULT_CLASS_NAMES = ["normal", "abnormal"]


def get_image_model() -> Any:
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if tf is None:
        return None

    for path in MODEL_PATHS:
        if path.exists():
            _MODEL = tf.keras.models.load_model(path)
            return _MODEL
    return None


def get_class_names(model: Any) -> list[str]:
    names = getattr(model, "class_names", None) if model is not None else None
    if isinstance(names, (list, tuple)) and len(names) >= 2:
        return [str(x).lower() for x in names]
    return DEFAULT_CLASS_NAMES


def _preprocess(image_bytes: bytes, size: int = 224) -> np.ndarray:
    img = Image.open(BytesIO(image_bytes)).convert("RGB").resize((size, size))
    arr = np.asarray(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)


def _classify_with_threshold(probabilities: np.ndarray, threshold: float = 0.65) -> Tuple[str, float]:
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(1, -1)
    if probabilities.shape[1] == 1:
        abnormal_prob = float(probabilities[0][0])
        label = "abnormal" if abnormal_prob >= threshold else "normal"
        confidence = abnormal_prob if label == "abnormal" else 1.0 - abnormal_prob
        return label, confidence

    pred_class = int(np.argmax(probabilities[0]))
    confidence = float(probabilities[0][pred_class])
    # class mapping: 0 normal, 1 abnormal
    if pred_class == 1 and confidence >= threshold:
        return "abnormal", confidence
    return "normal", max(confidence, 1.0 - confidence)


def annotate_ultrasound_box(image_bytes: bytes) -> Image.Image:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    width, height = image.size
    x1, y1 = int(width * 0.32), int(height * 0.30)
    x2, y2 = int(width * 0.70), int(height * 0.72)
    overlay = image.copy()
    arr = np.array(overlay)
    # draw rectangle border without external dependencies
    arr[y1:y1 + 3, x1:x2] = [255, 72, 72]
    arr[y2 - 3:y2, x1:x2] = [255, 72, 72]
    arr[y1:y2, x1:x1 + 3] = [255, 72, 72]
    arr[y1:y2, x2 - 3:x2] = [255, 72, 72]
    return Image.fromarray(arr)


def predict_fibroid_image(image_bytes: bytes, threshold: float = 0.65) -> Dict[str, Any]:
    model = get_image_model()
    class_names = get_class_names(model)
    x = _preprocess(image_bytes)

    if model is not None:
        pred = np.array(model.predict(x, verbose=0))
        pred = np.clip(pred.astype("float32"), 0.0, 1.0)
        pred_class = int(np.argmax(pred[0])) if pred.ndim > 1 else int(pred[0] >= threshold)
        confidence = float(np.max(pred[0])) if pred.ndim > 1 else float(pred[0])
        class_label = class_names[pred_class] if pred_class < len(class_names) else "normal"
        label = "abnormal" if class_label == "abnormal" and confidence > threshold else "normal"
        abnormal_prob = float(pred[0][1]) if pred.ndim > 1 and pred.shape[1] > 1 else float(pred[0][0])
        source = "cnn_model"
    else:
        # fallback: deterministic visual heuristic, keeps app functional if model artifact is missing
        brightness = float(np.mean(x))
        abnormal_prob = min(max((0.6 - brightness) * 1.5 + 0.5, 0.0), 1.0)
        label = "abnormal" if abnormal_prob >= threshold else "normal"
        confidence = abnormal_prob if label == "abnormal" else (1.0 - abnormal_prob)
        source = "fallback_heuristic"
        pred = np.array([[1.0 - abnormal_prob, abnormal_prob]], dtype="float32")
        pred_class = int(np.argmax(pred[0]))

    return {
        "label": label,
        "confidence": round(confidence * 100.0, 2),
        "abnormal_probability": round(abnormal_prob * 100.0, 2),
        "source": source,
        "predicted_class": class_names[pred_class] if pred_class < len(class_names) else label,
        "class_names": class_names,
        "raw_prediction": [round(float(v), 4) for v in pred[0]],
    }


def analyze_image(image_bytes: bytes) -> Dict[str, Any]:
    result = predict_fibroid_image(image_bytes)
    result["annotated_image"] = annotate_ultrasound_box(image_bytes)
    return result
