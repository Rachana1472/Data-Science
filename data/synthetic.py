from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def generate_synthetic_dataset(reference_df: pd.DataFrame, n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if reference_df.empty:
        raise ValueError("Reference dataframe is empty; cannot synthesize data.")

    synth = pd.DataFrame()
    num_cols = _numeric_columns(reference_df)
    cat_cols = [c for c in reference_df.columns if c not in num_cols]

    for col in num_cols:
        series = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        if series.empty:
            synth[col] = np.zeros(n_rows)
            continue
        mu = float(series.mean())
        sigma = float(series.std()) if float(series.std()) > 0 else max(1.0, abs(mu) * 0.08)
        sampled = rng.normal(mu, sigma, n_rows)
        min_v = float(series.quantile(0.01))
        max_v = float(series.quantile(0.99))
        synth[col] = np.clip(sampled, min_v, max_v)

    for col in cat_cols:
        mode = reference_df[col].mode()
        fill = mode.iloc[0] if not mode.empty else "unknown"
        synth[col] = [fill] * n_rows

    # domain-specific guards
    if "age" in synth.columns:
        synth["age"] = np.clip(synth["age"], 14, 55).round(0)
    if "sleep_hours" in synth.columns:
        synth["sleep_hours"] = np.clip(synth["sleep_hours"], 3.5, 10.5)
    if "stress_score" in synth.columns:
        synth["stress_score"] = np.clip(synth["stress_score"], 0, 10)
    if "cycle_length" in synth.columns:
        synth["cycle_length"] = np.clip(synth["cycle_length"], 20, 45)
    if "cycle_variability" in synth.columns:
        synth["cycle_variability"] = np.clip(synth["cycle_variability"], 0, 20)
    if "bmi" in synth.columns:
        synth["bmi"] = np.clip(synth["bmi"], 15, 45)

    return synth


def ensure_synthetic_file(reference_df: pd.DataFrame, out_path: Path, min_rows: int = 1000) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = pd.read_csv(out_path)
        if len(existing) >= min_rows:
            return existing
    synth = generate_synthetic_dataset(reference_df, n_rows=min_rows)
    synth.to_csv(out_path, index=False)
    return synth
