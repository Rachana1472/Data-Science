from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data.processing import load_reference_dataset
from models.tabular_predictor import predict_all


OUTPUT_PATH = Path("outputs/evaluation_metrics.json")


def _parse_label(pred_value: str) -> str:
    text = str(pred_value)
    if "(" in text and ")" in text:
        return text.split("(")[-1].replace(")", "").strip()
    return text.strip()


def evaluate_tabular_classification(df: pd.DataFrame) -> Dict[str, object]:
    summary_df, _, warnings = predict_all(df)

    mappings = {
        "PCOS": ("PCOS Risk", "pcos_risk"),
        "Thyroid": ("Thyroid Risk", "thyroid_risk"),
        "Fibroid": ("Fibroid Risk", "fibroid_risk"),
    }
    metrics: Dict[str, object] = {"warnings_count": len(warnings), "diseases": {}}

    for disease, (pred_col, true_col) in mappings.items():
        if true_col not in df.columns:
            metrics["diseases"][disease] = {"error": f"Missing ground-truth column: {true_col}"}
            continue

        y_true = df[true_col].astype(str).str.upper().tolist()
        y_pred = summary_df[pred_col].apply(_parse_label).astype(str).str.upper().tolist()

        labels = sorted(list(set(y_true) | set(y_pred)))
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        metrics["diseases"][disease] = {
            "accuracy": round(float(accuracy), 4),
            "precision_weighted": round(float(precision), 4),
            "recall_weighted": round(float(recall), 4),
            "f1_weighted": round(float(f1), 4),
            "labels": labels,
            "confusion_matrix": cm.tolist(),
        }

    return metrics


def evaluate_kmeans_clustering(df: pd.DataFrame) -> Dict[str, object]:
    feature_cols = [
        "cycle_irregularity",
        "hormonal_stability_index",
        "pcos_risk_score",
        "thyroid_risk_score",
        "stress_impact",
        "fibroid_risk_score",
    ]
    for col in feature_cols:
        if col not in df.columns:
            return {"error": f"Missing clustering feature: {col}"}

    x = df[feature_cols].copy()
    x = x.apply(pd.to_numeric, errors="coerce").fillna(x.mean(numeric_only=True))
    x_scaled = StandardScaler().fit_transform(x)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(x_scaled)
    sil = silhouette_score(x_scaled, labels)
    return {"silhouette_score": round(float(sil), 4), "n_clusters": 3}


def evaluate() -> Dict[str, object]:
    df = load_reference_dataset()
    results = {
        "dataset_rows": int(len(df)),
        "tabular_classification": evaluate_tabular_classification(df),
        "kmeans_clustering": evaluate_kmeans_clustering(df),
        "cnn_image_model": {
            "status": "not_evaluated",
            "reason": "No image dataset/model artifact found in repository",
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
