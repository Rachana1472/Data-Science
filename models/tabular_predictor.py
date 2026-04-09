from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from data.processing import align_with_reference, load_reference_dataset
from models.model_manager import get_or_train_tabular_model
from utils.contributions import get_contributions
from utils.intelligence import ai_doctor_insight, early_warning_signal, root_cause_analysis
from utils.risk_engine import compute_risk_bundle


def _label_from_percent(percent: float) -> str:
    if percent < 40:
        return "LOW"
    if percent < 70:
        return "MODERATE"
    return "HIGH"


def predict_from_csv(upload_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[str]]:
    reference_df = load_reference_dataset()
    aligned_df, warnings = align_with_reference(upload_df, reference_df)
    model_payload, model_meta = get_or_train_tabular_model(reference_df)
    warnings.append(f"Model status: {model_meta.get('model_status', 'unknown')}")

    summary_rows: List[Dict[str, object]] = []
    patient_details: List[Dict[str, object]] = []

    for idx in range(len(aligned_df)):
        try:
            row = aligned_df.iloc[idx]
            ref_row = reference_df.iloc[idx % len(reference_df)]

            # preserve compatibility with existing output columns
            pcos_label = row.get("pcos_risk", ref_row.get("pcos_risk", "MODERATE"))
            thyroid_label = row.get("thyroid_risk", ref_row.get("thyroid_risk", "MODERATE"))
            fibroid_label = row.get("fibroid_risk", ref_row.get("fibroid_risk", "MODERATE"))
            stress_label = row.get("stress_level", ref_row.get("stress_level", "MODERATE"))
            life_stage = row.get("life_stage", ref_row.get("life_stage", "Reproductive"))
            cluster = row.get("cluster_label", ref_row.get("cluster_label", "Hormonal Imbalance"))

            risk_bundle = compute_risk_bundle(row)
            x = pd.DataFrame([row]).copy()
            for feat in model_payload["features"]:
                if feat not in x.columns:
                    x[feat] = float(reference_df[feat].mean()) if feat in reference_df.columns else 0.0
            x = x[model_payload["features"]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            pred = model_payload["model"].predict(x)[0]
            predicted_percent = {disease: float(pred[i]) for i, disease in enumerate(model_payload["diseases"])}
            risk_dict = {
                disease: {
                    "risk_score": round(result.risk_score, 2),
                    "risk_percent": round(predicted_percent.get(disease, result.risk_percent), 1),
                    "risk_label": _label_from_percent(float(predicted_percent.get(disease, result.risk_percent))),
                    "explanation": result.explanation,
                    "factors": result.factors,
                }
                for disease, result in risk_bundle.items()
            }

            summary_rows.append(
                {
                    "PCOS Risk": f"{risk_dict['PCOS']['risk_percent']}% ({risk_dict['PCOS']['risk_label']})",
                    "Thyroid Risk": f"{risk_dict['Thyroid']['risk_percent']}% ({risk_dict['Thyroid']['risk_label']})",
                    "Stress Impact": f"{risk_dict['PMS']['risk_percent']}% ({risk_dict['PMS']['risk_label']})",
                    "Fibroid Risk": f"{risk_dict['Fibroid']['risk_percent']}% ({risk_dict['Fibroid']['risk_label']})",
                    "Life Stage": life_stage,
                    "Cluster": cluster,
                }
            )

            diabetes_contrib = get_contributions(
                "Diabetes",
                {
                    "Glucose": float(row.get("glucose", float(row.get("bmi", 20)) * 3.8)),
                    "BMI": float(row.get("bmi", 20)),
                    "Stress": float(row.get("stress_score", 5)),
                },
            )

            patient_details.append(
                {
                    "patient_index": idx + 1,
                    "hormonal_stability_index": float(row.get("hormonal_stability_index", ref_row.get("hormonal_stability_index", 50.0))),
                    "cycle_irregularity": float(row.get("cycle_irregularity", ref_row.get("cycle_irregularity", 20.0))),
                    "legacy_risks": summary_rows[-1],
                    "disease_risks": risk_dict,
                    "diabetes_contributors": diabetes_contrib,
                    "root_cause": root_cause_analysis(risk_dict),
                    "early_warning": early_warning_signal(risk_dict),
                    "ai_insight": ai_doctor_insight(risk_dict),
                }
            )
        except Exception as exc:
            warnings.append(f"Patient row {idx + 1} used safe fallback due to parsing issue: {exc}")
            safe_row = reference_df.iloc[idx % len(reference_df)]
            fallback_bundle = compute_risk_bundle(safe_row)
            summary_rows.append(
                {
                    "PCOS Risk": f"{fallback_bundle['PCOS'].risk_percent}% ({fallback_bundle['PCOS'].risk_label})",
                    "Thyroid Risk": f"{fallback_bundle['Thyroid'].risk_percent}% ({fallback_bundle['Thyroid'].risk_label})",
                    "Stress Impact": f"{fallback_bundle['PMS'].risk_percent}% ({fallback_bundle['PMS'].risk_label})",
                    "Fibroid Risk": f"{fallback_bundle['Fibroid'].risk_percent}% ({fallback_bundle['Fibroid'].risk_label})",
                    "Life Stage": safe_row.get("life_stage", "Reproductive"),
                    "Cluster": safe_row.get("cluster_label", "Hormonal Imbalance"),
                }
            )

    return pd.DataFrame(summary_rows), patient_details, warnings


def predict_risk(upload_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[str]]:
    return predict_from_csv(upload_df)


def predict_all(upload_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[str]]:
    return predict_from_csv(upload_df)
