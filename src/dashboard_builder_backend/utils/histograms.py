"""
build histogram/bar payloads from prediction / fail / censor data
"""
from typing import Any

import numpy as np
import pandas as pd


def _to_list(values) -> list:
    return np.asarray(values).tolist()


def build_failures_per_prediction_date_data(
    prediction_table: pd.DataFrame,
) -> dict[str, Any]:
    cols = [c for c in prediction_table.columns if c != "unit_id"]
    counts = [int(prediction_table[c].sum()) for c in cols]

    return {
        "labels": cols,
        "counts": counts,
        "meta": {
            "kind": "bar",
            "measure": "failures_per_prediction_date",
        },
    }


def build_age_index_histogram_data(
    fails_df: pd.DataFrame,
    censors_df: pd.DataFrame | None = None,
    *,
    bins: int = 50,
    density: bool = False,
    positive_only: bool = False,
) -> dict[str, Any]:
    fail_x = np.asarray(fails_df["age_index"], dtype=float)
    fail_x = fail_x[np.isfinite(fail_x)]

    if positive_only:
        fail_x = fail_x[fail_x > 0]

    cens_x = np.array([], dtype=float)
    if censors_df is not None and len(censors_df):
        cens_x = np.asarray(censors_df["age_index"], dtype=float)
        cens_x = cens_x[np.isfinite(cens_x)]
        if positive_only:
            cens_x = cens_x[cens_x > 0]

    merged_parts = [x for x in [fail_x, cens_x] if x.size > 0]
    if not merged_parts:
        return {
            "bin_edges": [],
            "bin_centers": [],
            "series": [],
            "meta": {
                "kind": "age_index_histogram",
                "bins": bins,
                "density": density,
                "positive_only": positive_only,
            },
        }

    merged = np.concatenate(merged_parts)
    edges = np.histogram_bin_edges(merged, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    fail_counts, _ = np.histogram(fail_x, bins=edges, density=density)

    series = [{"name": "Failures", "counts": _to_list(fail_counts)}]

    if cens_x.size > 0:
        censor_counts, _ = np.histogram(cens_x, bins=edges, density=density)
        series.append({"name": "Censors", "counts": _to_list(censor_counts)})

    return {
        "bin_edges": _to_list(edges),
        "bin_centers": _to_list(centers),
        "series": series,
        "meta": {
            "kind": "age_index_histogram",
            "bins": bins,
            "density": density,
            "positive_only": positive_only,
        },
    }


def build_numeric_histogram_data(
    df: pd.DataFrame,
    column: str,
    bins: int = 50,
) -> dict[str, Any]:
    values = np.asarray(df[column], dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return {
            "bin_edges": [],
            "bin_centers": [],
            "series": [],
            "meta": {"kind": f"{column}_histogram", "bins": bins},
        }

    edges = np.histogram_bin_edges(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    counts, _ = np.histogram(values, bins=edges)

    return {
        "bin_edges": _to_list(edges),
        "bin_centers": _to_list(centers),
        "series": [{"name": column, "counts": _to_list(counts)}],
        "meta": {"kind": f"{column}_histogram", "bins": bins},
    }

def build_timestamp_histogram_data(
    fails_df: pd.DataFrame,
    censors_df: pd.DataFrame,
    *,
    bins: int = 50,
) -> dict[str, Any]:
    fail_ts = pd.to_datetime(fails_df["timestamp"], errors="coerce").dropna()
    censor_ts = pd.to_datetime(censors_df["timestamp"], errors="coerce").dropna()

    all_ts = pd.concat([fail_ts, censor_ts], ignore_index=True)
    if all_ts.empty:
        return {
            "bin_edges": [],
            "bin_centers": [],
            "series": [],
            "meta": {
                "kind": "timestamp_histogram",
                "bins": bins,
            },
        }

    all_ns = all_ts.astype("int64").to_numpy()
    edges = np.linspace(all_ns.min(), all_ns.max(), bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0

    fail_counts, _ = np.histogram(fail_ts.astype("int64").to_numpy(), bins=edges)
    censor_counts, _ = np.histogram(censor_ts.astype("int64").to_numpy(), bins=edges)

    return {
        "bin_edges": pd.to_datetime(edges.astype("int64")).astype(str).tolist(),
        "bin_centers": pd.to_datetime(centers.astype("int64")).astype(str).tolist(),
        "series": [
            {"name": "Fails", "counts": fail_counts.tolist()},
            {"name": "Censors", "counts": censor_counts.tolist()},
        ],
        "meta": {
            "kind": "timestamp_histogram",
            "bins": bins,
        },
    }


def build_mixture_vs_empirical_density_data(
    fails_df: pd.DataFrame,
    censors_df: pd.DataFrame | None,
    *,
    nbins: int = 80,
    show_censors: bool = True,
) -> dict[str, Any]:
    """
    Histogram side only, for overlay with sampler density data from samplers.py.
    """
    return build_age_index_histogram_data(
        fails_df,
        censors_df if show_censors else None,
        bins=nbins,
        density=True,
        positive_only=True,
    )