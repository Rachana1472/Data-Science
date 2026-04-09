from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from utils.validation import validate_and_fill

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA = ROOT / "project_data" / "processed" / "final_clustered_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"


def load_reference_dataset() -> pd.DataFrame:
    if PROCESSED_DATA.exists():
        return pd.read_csv(PROCESSED_DATA)
    fallback = ROOT / "project_data" / "processed" / "master_dataset.csv"
    if fallback.exists():
        return pd.read_csv(fallback)
    raise FileNotFoundError("No processed dataset available. Please run preprocessing or upload data.")


def align_with_reference(upload_df: pd.DataFrame, reference_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    aligned, warnings = validate_and_fill(upload_df, reference_df)
    ordered_columns = list(upload_df.columns) + [c for c in reference_df.columns if c not in upload_df.columns]
    aligned = aligned[[c for c in ordered_columns if c in aligned.columns]]
    return aligned, warnings


def save_results(df: pd.DataFrame, filename: str = "output_results.csv") -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path
