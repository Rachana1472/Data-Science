from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd

from training.tabular_training import train_or_refresh_tabular_model


ARTIFACT = Path("models/artifacts/tabular_risk_model.joblib")


def get_or_train_tabular_model(reference_df: pd.DataFrame) -> Tuple[Dict[str, object], Dict[str, str]]:
    metadata: Dict[str, str] = {}
    if ARTIFACT.exists():
        payload = joblib.load(ARTIFACT)
        return payload, {"model_status": "loaded_existing"}

    path, meta = train_or_refresh_tabular_model(reference_df, ARTIFACT)
    payload = joblib.load(path)
    metadata.update(meta)
    metadata["model_status"] = "trained_from_reference_plus_synthetic"
    return payload, metadata
