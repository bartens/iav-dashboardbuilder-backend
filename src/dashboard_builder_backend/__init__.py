from .data_loader import (
    load_and_transform_ms_testbeispiel_data,
    load_ms_testbeispiel_data,
    transform_ms_testbeispiel_data,
)

__all__ = [
    "load_and_transform_ms_testbeispiel_data",
    "load_ms_testbeispiel_data",
    "transform_ms_testbeispiel_data",
]


def hello() -> str:
    return "Hello from dashboard-builder-backend!"
