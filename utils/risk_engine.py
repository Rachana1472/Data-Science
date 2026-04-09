from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd


@dataclass
class DiseaseRisk:
    risk_score: float
    risk_percent: float
    risk_label: str
    explanation: str
    factors: List[str]


def _label(score: float, low: float = 10.0, high: float = 20.0) -> str:
    if score < low:
        return "LOW"
    if score < high:
        return "MODERATE"
    return "HIGH"


def _safe(row: pd.Series, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_percent(score: float, cap: float = 35.0) -> float:
    return max(1.0, min(99.0, round((score / cap) * 100.0, 1)))


def compute_risk_bundle(row: pd.Series) -> Dict[str, DiseaseRisk]:
    bmi = _safe(row, "bmi")
    cycle_variability = _safe(row, "cycle_variability")
    cycle_length = max(_safe(row, "cycle_length", 28.0), 1.0)
    pcos_symptom = _safe(row, "pcos_symptom_score")
    thyroid_symptom = _safe(row, "thyroid_symptom_score")
    fibroid_symptom = _safe(row, "fibroid_symptom_score")
    fatigue = _safe(row, "fatigue")
    stress = _safe(row, "stress_score")
    sleep = _safe(row, "sleep_hours", 7.0)
    tsh = _safe(row, "tsh")
    cramps = _safe(row, "cramps")
    pms_severity = _safe(row, "pms_severity")
    glucose = _safe(row, "glucose", bmi * 3.8)
    prolactin = _safe(row, "prolactin", 10.0 + thyroid_symptom * 1.2)

    cycle_irregularity = (cycle_variability / cycle_length) * 100.0

    pcos_score = bmi * 0.3 + pcos_symptom * 2.0 + cycle_variability * 1.5
    thyroid_score = tsh * 2.0 + fatigue * 2.0 + thyroid_symptom * 1.5
    fibroid_score = fibroid_symptom * 2.0 + cycle_variability * 1.5 + cramps * 2.0
    diabetes_score = glucose * 0.08 + bmi * 0.9 + stress * 0.7
    endometriosis_score = cramps * 2.6 + cycle_irregularity * 0.55 + fatigue * 1.4
    pms_score = pms_severity * 2.3 + stress * 1.7 + max(0.0, 8.0 - sleep) * 1.6
    prolactin_score = prolactin * 0.7 + thyroid_symptom * 1.6 + stress * 1.1

    def explain(name: str, label: str, factors: List[str]) -> str:
        return f"{label} {name.lower()} risk is driven by {factors[0].lower()} and {factors[1].lower()}."

    bundle: Dict[str, DiseaseRisk] = {
        "PCOS": DiseaseRisk(
            risk_score=pcos_score,
            risk_percent=_to_percent(pcos_score),
            risk_label=_label(pcos_score),
            factors=["BMI", "PCOS symptoms", "Cycle variability"],
            explanation="",
        ),
        "Thyroid": DiseaseRisk(
            risk_score=thyroid_score,
            risk_percent=_to_percent(thyroid_score),
            risk_label=_label(thyroid_score),
            factors=["TSH", "Fatigue", "Thyroid symptoms"],
            explanation="",
        ),
        "Fibroid": DiseaseRisk(
            risk_score=fibroid_score,
            risk_percent=_to_percent(fibroid_score),
            risk_label=_label(fibroid_score),
            factors=["Fibroid symptoms", "Cycle variability", "Cramps"],
            explanation="",
        ),
        "Diabetes": DiseaseRisk(
            risk_score=diabetes_score,
            risk_percent=_to_percent(diabetes_score),
            risk_label=_label(diabetes_score, low=12.0, high=22.0),
            factors=["Glucose", "BMI", "Stress"],
            explanation="",
        ),
        "Endometriosis": DiseaseRisk(
            risk_score=endometriosis_score,
            risk_percent=_to_percent(endometriosis_score),
            risk_label=_label(endometriosis_score, low=12.0, high=24.0),
            factors=["Cramps", "Cycle irregularity", "Fatigue"],
            explanation="",
        ),
        "PMS": DiseaseRisk(
            risk_score=pms_score,
            risk_percent=_to_percent(pms_score),
            risk_label=_label(pms_score),
            factors=["PMS severity", "Stress", "Sleep deficit"],
            explanation="",
        ),
        "Prolactin Disorder": DiseaseRisk(
            risk_score=prolactin_score,
            risk_percent=_to_percent(prolactin_score),
            risk_label=_label(prolactin_score, low=14.0, high=26.0),
            factors=["Prolactin proxy", "Thyroid symptoms", "Stress"],
            explanation="",
        ),
    }

    for name, disease in bundle.items():
        disease.explanation = explain(name, disease.risk_label, disease.factors)

    return bundle


def risk_bundle_to_frame(bundle: Dict[str, DiseaseRisk]) -> pd.DataFrame:
    rows = []
    for disease, result in bundle.items():
        rows.append(
            {
                "disease": disease,
                "risk_score": round(result.risk_score, 2),
                "risk_percent": result.risk_percent,
                "risk_label": result.risk_label,
                "explanation": result.explanation,
                "contributing_factors": ", ".join(result.factors),
            }
        )
    return pd.DataFrame(rows)
