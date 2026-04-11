import json
from pathlib import Path

import pandas as pd

def get_repo_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"

def load_fails(data_dir: str | Path | None = None) -> pd.DataFrame:
    base_dir = Path(data_dir) if data_dir is not None else get_repo_data_dir()
    filepath = base_dir / "DG2_fails.csv"
    if not filepath.exists():
        raise FileNotFoundError(f"Fails dataset not found: {filepath}")

    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["unit_id"] = df["unit_id"].astype(str)
    return df

def load_censors(data_dir: str | Path | None = None) -> pd.DataFrame:
    base_dir = Path(data_dir) if data_dir is not None else get_repo_data_dir()
    filepath = base_dir / "DG2_censors.csv"
    if not filepath.exists():
        raise FileNotFoundError(f"Censors dataset not found: {filepath}")

    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["unit_id"] = df["unit_id"].astype(str)
    return df