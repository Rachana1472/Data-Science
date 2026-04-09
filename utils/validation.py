from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd


CRITICAL_NUMERIC_COLUMNS = [
    "age",
    "cycle_length",
    "cycle_variability",
    "bmi",
    "stress_score",
    "sleep_hours",
    "tsh",
    "fatigue",
    "cramps",
    "pms_severity",
    "pcos_symptom_score",
    "thyroid_symptom_score",
    "fibroid_symptom_score",
]

MEDIAN_PREFERRED = {"bmi", "glucose", "stress_score", "cycle_variability", "tsh"}


def safe_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            try:
                out[col] = pd.to_numeric(out[col])
            except Exception:
                # keep textual columns unchanged
                pass
    return out


def validate_and_fill(df: pd.DataFrame, reference_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    warnings: List[str] = []
    out = safe_to_numeric(df)

    if out.empty:
        warnings.append("Uploaded dataset is empty. Default reference row was used.")
        return reference_df.head(1).copy(), warnings

    for col in reference_df.columns:
        if col not in out.columns:
            if pd.api.types.is_numeric_dtype(reference_df[col]):
                fill = float(reference_df[col].median()) if col in MEDIAN_PREFERRED else float(reference_df[col].mean())
                out[col] = fill
            else:
                mode = reference_df[col].mode()
                out[col] = mode.iloc[0] if not mode.empty else "unknown"
            warnings.append(f"Missing column '{col}' added with safe defaults.")

    for col in out.columns:
        if pd.api.types.is_numeric_dtype(reference_df[col]) if col in reference_df.columns else False:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            fill_value = float(reference_df[col].median()) if col in MEDIAN_PREFERRED else float(reference_df[col].mean())
            null_count = int(out[col].isna().sum())
            if null_count > 0:
                out[col] = out[col].fillna(fill_value)
                strategy = "median" if col in MEDIAN_PREFERRED else "mean"
                warnings.append(f"Column '{col}' had {null_count} invalid values; filled with {strategy}.")
        else:
            null_count = int(out[col].isna().sum())
            if null_count > 0:
                mode = out[col].mode()
                fill_value = mode.iloc[0] if not mode.empty else "unknown"
                out[col] = out[col].fillna(fill_value)
                warnings.append(f"Column '{col}' had {null_count} missing values; filled with mode.")

    # ensure critical features exist and numeric
    for col in CRITICAL_NUMERIC_COLUMNS:
        if col not in out.columns:
            out[col] = float(reference_df[col].mean()) if col in reference_df.columns else 0.0
            warnings.append(f"Critical feature '{col}' was missing; defaulted safely.")
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(
            float(reference_df[col].mean()) if col in reference_df.columns else 0.0
        )

    return out, warnings
