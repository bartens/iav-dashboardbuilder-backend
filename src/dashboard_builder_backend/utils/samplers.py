"""
sampler-facing density builders like Weibull mixture,
lognormal mixture, uniform mixture, conditional mixture
"""

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from .distributions import (
    linear_to_log_params,
    mixture_cdf,
    mixture_pdf,
    weibull_pdf,
)


def _to_numpy_1d(values, dtype=float) -> np.ndarray:
    arr = np.asarray(values, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError("Expected a 1D sequence.")
    return arr


def _to_list(values) -> list:
    return np.asarray(values).tolist()


def _validate_equal_lengths(**arrays) -> None:
    lengths = {name: len(value) for name, value in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"All parameter arrays must have the same length. Got: {lengths}")


def _normalize_weights(weights) -> np.ndarray:
    ws = _to_numpy_1d(weights, dtype=float)
    if len(ws) == 0:
        raise ValueError("mixture_coeffs must not be empty.")
    if np.any(ws < 0):
        raise ValueError("Mixture coefficients must be non-negative.")
    total = float(ws.sum())
    if total <= 0:
        raise ValueError("Mixture coefficients must sum to a positive value.")
    return ws / total


def _finite_positive(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return values[values > 0]


def x_max_from_data(
    fails_df: pd.DataFrame,
    censors_df: pd.DataFrame | None = None,
    *,
    q: float = 0.995,
    pad: float = 1.15,
    min_x_max: float = 1.0,
) -> float:
    xs = []

    if fails_df is not None and len(fails_df):
        xs.append(np.asarray(fails_df["age_index"], dtype=float))

    if censors_df is not None and len(censors_df):
        xs.append(np.asarray(censors_df["age_index"], dtype=float))

    if not xs:
        return float(min_x_max)

    x = np.concatenate(xs)
    x = _finite_positive(x)

    if x.size == 0:
        return float(min_x_max)

    xm = np.quantile(x, q) * pad
    return float(max(xm, min_x_max))


def observed_horizon_last_failure(
    fails_df: pd.DataFrame,
    *,
    pad: float = 1.05,
    min_W: float = 1.0,
) -> float:
    if fails_df is None or len(fails_df) == 0:
        return float(min_W)

    x = np.asarray(fails_df["age_index"], dtype=float)
    x = _finite_positive(x)

    if x.size == 0:
        return float(min_W)

    return float(max(np.max(x) * pad, min_W))


def build_weibull_mixture_density_data(
    mixture_coeffs,
    scale_params,
    shape_params,
    *,
    x_min: float = 1e-9,
    x_max: float | None = None,
    n_points: int = 1000,
) -> dict[str, Any]:
    ws = _normalize_weights(mixture_coeffs)
    scales = _to_numpy_1d(scale_params, dtype=float)
    shapes = _to_numpy_1d(shape_params, dtype=float)

    _validate_equal_lengths(ws=ws, scales=scales, shapes=shapes)

    if np.any(scales <= 0):
        raise ValueError("All scale params must be > 0.")
    if np.any(shapes <= 0):
        raise ValueError("All shape params must be > 0.")

    if x_max is None:
        x_max = float(np.max(scales) * 2.0)

    x = np.linspace(x_min, x_max, n_points)
    total_y = np.zeros_like(x)
    series = []

    for i, (w, s, k) in enumerate(zip(ws, scales, shapes), start=1):
        y = w * weibull_pdf(x, s, k)
        total_y += y
        series.append(
            {
                "name": f"Comp {i}",
                "kind": "component",
                "weight": float(w),
                "scale": float(s),
                "shape": float(k),
                "y": _to_list(y),
            }
        )

    series.append(
        {
            "name": "Mixture Total",
            "kind": "total",
            "y": _to_list(total_y),
        }
    )

    return {
        "x": _to_list(x),
        "series": series,
        "meta": {
            "distribution": "weibull_mixture",
            "x_min": float(x_min),
            "x_max": float(x_max),
            "n_points": int(n_points),
        },
    }


def build_lognormal_mixture_density_data(
    mixture_coeffs,
    mu_params,
    sigma_params,
    *,
    x_min: float = 0.01,
    x_max: float = 200.0,
    n_points: int = 1000,
) -> dict[str, Any]:
    ws = _normalize_weights(mixture_coeffs)
    mus = _to_numpy_1d(mu_params, dtype=float)
    sigmas = _to_numpy_1d(sigma_params, dtype=float)

    _validate_equal_lengths(ws=ws, mus=mus, sigmas=sigmas)

    if np.any(mus <= 0):
        raise ValueError("All mu params must be > 0.")
    if np.any(sigmas <= 0):
        raise ValueError("All sigma params must be > 0.")

    x = np.linspace(x_min, x_max, n_points)
    total_y = np.zeros_like(x)
    series = []

    for i, (w, mu_lin, sigma_lin) in enumerate(zip(ws, mus, sigmas), start=1):
        mu_log, sig_log = linear_to_log_params(mu_lin, sigma_lin)
        y = (
            w
            * (1.0 / (x * sig_log * np.sqrt(2.0 * np.pi)))
            * np.exp(-((np.log(x) - mu_log) ** 2) / (2.0 * sig_log**2))
        )
        total_y += y
        series.append(
            {
                "name": f"Comp {i}",
                "kind": "component",
                "weight": float(w),
                "mu": float(mu_lin),
                "sigma": float(sigma_lin),
                "y": _to_list(y),
            }
        )

    series.append(
        {
            "name": "Mixture Total",
            "kind": "total",
            "y": _to_list(total_y),
        }
    )

    return {
        "x": _to_list(x),
        "series": series,
        "meta": {
            "distribution": "lognormal_mixture",
            "x_min": float(x_min),
            "x_max": float(x_max),
            "n_points": int(n_points),
        },
    }


def build_uniform_mixture_density_data(
    mixture_coeffs,
    min_values,
    max_values,
    *,
    timestamp_prod_start=None,
    left_pad_days: int = 10,
    future_pad_days: int = 14,
    n_points: int = 1200,
) -> dict[str, Any]:
    ws = _normalize_weights(mixture_coeffs)
    mins = _to_numpy_1d(min_values, dtype=float)
    maxs = _to_numpy_1d(max_values, dtype=float)

    _validate_equal_lengths(ws=ws, mins=mins, maxs=maxs)

    if np.any(maxs < mins):
        raise ValueError("Each max_value must be >= its min_value.")

    if timestamp_prod_start is None:
        timestamp_prod_start = dt.date.today()
    elif isinstance(timestamp_prod_start, dt.datetime):
        timestamp_prod_start = timestamp_prod_start.date()

    min_days = float(np.min(mins))
    max_days = float(np.max(maxs))

    left_days = min_days - left_pad_days
    right_days = max_days + future_pad_days

    x_days = np.linspace(left_days, right_days, n_points)
    x_dates = [
        (timestamp_prod_start + dt.timedelta(days=float(d))).isoformat()
        for d in x_days
    ]

    total_y = np.zeros_like(x_days)
    series = []

    for i, (w, a, b) in enumerate(zip(ws, mins, maxs), start=1):
        width = b - a
        y = (
            np.zeros_like(x_days)
            if width == 0
            else np.where((x_days >= a) & (x_days <= b), w / width, 0.0)
        )
        total_y += y

        series.append(
            {
                "name": f"Comp {i}",
                "kind": "component",
                "weight": float(w),
                "min_day": float(a),
                "max_day": float(b),
                "y": _to_list(y),
            }
        )

    series.append(
        {
            "name": "Mixture Total",
            "kind": "total",
            "y": _to_list(total_y),
        }
    )

    return {
        "x": x_dates,
        "x_days": _to_list(x_days),
        "series": series,
        "meta": {
            "distribution": "uniform_mixture",
            "prod_start_date": timestamp_prod_start.isoformat(),
            "left_days": float(left_days),
            "right_days": float(right_days),
            "n_points": int(n_points),
        },
    }


def build_conditional_mixture_density_data(
    fails_df: pd.DataFrame,
    mixture_coeffs,
    scale_params,
    shape_params,
    *,
    W: float | None = None,
    n_points: int = 1500,
) -> dict[str, Any]:
    if W is None:
        W = observed_horizon_last_failure(fails_df, pad=1.05)

    x = np.linspace(1e-9, W, n_points)
    f = mixture_pdf(x, mixture_coeffs, scale_params, shape_params)
    f_w = float(mixture_cdf(np.array([W]), mixture_coeffs, scale_params, shape_params)[0])

    eps = 1e-12
    f_cond = f / max(f_w, eps)
    tail_mass = 1.0 - f_w

    return {
        "x": _to_list(x),
        "series": [
            {
                "name": "Conditional mixture",
                "kind": "conditional",
                "y": _to_list(f_cond),
            },
            {
                "name": "Unconditional mixture",
                "kind": "unconditional",
                "y": _to_list(f),
            },
        ],
        "meta": {
            "distribution": "conditional_weibull_mixture",
            "W": float(W),
            "tail_mass": float(tail_mass),
            "n_points": int(n_points),
        },
    }