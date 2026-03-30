from pathlib import Path

import pandas as pd


DEFAULT_MS_TESTBEISPIEL_FILENAME = "mgo-testdaten-ms-testbeispiel.csv"
MS_TESTBEISPIEL_COLUMN_MAP = {
    "Datum": "timestamp",
    "Schiff": "ship_name",
    "IMO": "imo",
    "MGO_Verbrauch_MT": "mgo_consumption_mt",
    "Betriebsstunden": "operating_hours",
    "Durchschnittsgeschwindigkeit_kn": "avg_speed_kn",
    "Seemeilen": "nautical_miles",
    "Wetter_Faktor": "weather_factor",
    "Ladung_Prozent": "cargo_percent",
    "Hauptmaschine_Stunden": "main_engine_hours",
    "Hilfsmaschine_Stunden": "aux_engine_hours",
}


def get_repo_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def get_ms_testbeispiel_path() -> Path:
    return get_repo_data_dir() / DEFAULT_MS_TESTBEISPIEL_FILENAME


def load_ms_testbeispiel_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path is not None else get_ms_testbeispiel_path()

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return pd.read_csv(
        path,
        sep=";",
        decimal=",",
        parse_dates=["Datum"],
    )


def transform_ms_testbeispiel_data(data: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [column for column in MS_TESTBEISPIEL_COLUMN_MAP if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    transformed = data.rename(columns=MS_TESTBEISPIEL_COLUMN_MAP).copy()
    transformed["timestamp"] = pd.to_datetime(transformed["timestamp"], errors="coerce")

    if transformed["timestamp"].isna().any():
        raise ValueError("Column 'Datum' contains invalid timestamps.")

    transformed = transformed.sort_values("timestamp").reset_index(drop=True)
    transformed["unit_id"] = transformed["imo"].astype(str)

    start_timestamp = transformed["timestamp"].min()
    transformed["age_index"] = (
        transformed["timestamp"] - start_timestamp
    ).dt.total_seconds() / 86400.0

    ordered_columns = [
        "unit_id",
        "ship_name",
        "imo",
        "timestamp",
        "age_index",
        "mgo_consumption_mt",
        "operating_hours",
        "avg_speed_kn",
        "nautical_miles",
        "weather_factor",
        "cargo_percent",
        "main_engine_hours",
        "aux_engine_hours",
    ]
    return transformed[ordered_columns]


def load_and_transform_ms_testbeispiel_data(
    csv_path: str | Path | None = None,
) -> pd.DataFrame:
    return transform_ms_testbeispiel_data(load_ms_testbeispiel_data(csv_path))