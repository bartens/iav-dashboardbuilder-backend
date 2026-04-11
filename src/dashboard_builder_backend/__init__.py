from .data_loader import (
    load_fails,
    load_censors,
)

__all__ = [
    "load_fails",
    "load_censors",
]


def hello() -> str:
    return "Hello from dashboard-builder-backend!"
