from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from data.synthetic import ensure_synthetic_file
from utils.risk_engine import compute_risk_bundle


DISEASES = ["PCOS", "Thyroid", "Fibroid", "Diabetes", "Endometriosis", "PMS", "Prolactin Disorder"]
FEATURES = [
    "age",
    "cycle_length",
    "cycle_variability",
    "stress_score",
    "sleep_hours",
    "tsh",
    "fatigue",
    "cramps",
    "pms_severity",
    "pcos_symptom_score",
    "thyroid_symptom_score",
    "fibroid_symptom_score",
    "bmi",
    "glucose",
    "prolactin",
]


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    for col in FEATURES:
        if col not in x.columns:
            if col == "glucose":
                x[col] = pd.to_numeric(x.get("bmi", 22), errors="coerce").fillna(22) * 3.8
            elif col == "prolactin":
                x[col] = 12.0
            else:
                x[col] = 0.0
        x[col] = pd.to_numeric(x[col], errors="coerce").fillna(float(pd.to_numeric(x[col], errors="coerce").mean() or 0.0))
    return x[FEATURES]


def _build_targets(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        bundle = compute_risk_bundle(row)
        rows.append([bundle[d].risk_percent for d in DISEASES])
    return pd.DataFrame(rows, columns=DISEASES)


def train_or_refresh_tabular_model(reference_df: pd.DataFrame, artifact_path: Path) -> Tuple[Path, Dict[str, str]]:
    synth_path = Path("data/processed/synthetic_training_dataset.csv")
    synthetic = ensure_synthetic_file(reference_df, synth_path, min_rows=1200)
    train_df = pd.concat([reference_df, synthetic], ignore_index=True)

    x = _prepare_features(train_df)
    y = _build_targets(train_df)

    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=220, random_state=42, n_jobs=-1))
    model.fit(x, y)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "features": FEATURES, "diseases": DISEASES}
    joblib.dump(payload, artifact_path)
    return artifact_path, {"rows_used": str(len(train_df)), "synthetic_rows": str(len(synthetic))}
