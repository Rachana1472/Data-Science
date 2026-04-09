from __future__ import annotations

from typing import Dict


WEIGHTS = {
    "Diabetes": {"Glucose": 0.4, "BMI": 0.3, "Stress": 0.3},
    "PCOS": {"BMI": 0.35, "PCOS symptoms": 0.4, "Cycle variability": 0.25},
    "Thyroid": {"TSH": 0.45, "Fatigue": 0.3, "Thyroid symptoms": 0.25},
    "Fibroid": {"Fibroid symptoms": 0.45, "Cycle variability": 0.25, "Cramps": 0.3},
    "Endometriosis": {"Cramps": 0.5, "Cycle irregularity": 0.3, "Fatigue": 0.2},
    "PMS": {"PMS severity": 0.45, "Stress": 0.3, "Sleep deficit": 0.25},
}


def _normalize(values: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(v, 0.0) for v in values.values()) or 1.0
    return {k: round((max(v, 0.0) / total) * 100.0, 1) for k, v in values.items()}


def get_contributions(disease: str, feature_values: Dict[str, float]) -> Dict[str, float]:
    base = WEIGHTS.get(disease, {})
    weighted = {factor: feature_values.get(factor, 0.0) * weight for factor, weight in base.items()}
    return _normalize(weighted)
