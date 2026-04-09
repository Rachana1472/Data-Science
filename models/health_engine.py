from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from models.image_predictor import analyze_image
from models.tabular_predictor import predict_all, predict_risk
from utils.reporting import generate_report


def run_patient_pipeline(upload_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[str]]:
    return predict_risk(upload_df)


def predict_all_pipeline(upload_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[str]]:
    return predict_all(upload_df)


def run_image_pipeline(image_bytes: bytes) -> Dict[str, object]:
    return analyze_image(image_bytes)


def run_report_pipeline(patient_payload: Dict[str, object]) -> Dict[str, object]:
    return generate_report(patient_payload)


def fuse_tabular_and_image(patient: Dict[str, object], image_result: Dict[str, object]) -> Dict[str, str]:
    fibroid_label = str(patient.get("disease_risks", {}).get("Fibroid", {}).get("risk_label", "LOW"))
    tabular_high = fibroid_label == "HIGH"
    image_high = str(image_result.get("label")) == "abnormal"
    if tabular_high and image_high:
        return {"fusion_status": "Strong confirmation: tabular and image both indicate high fibroid risk."}
    if tabular_high != image_high:
        return {"fusion_status": "Mismatch warning: tabular and image predictions differ. Review clinician context."}
    return {"fusion_status": "Consistent low/moderate signal across tabular and image analysis."}
