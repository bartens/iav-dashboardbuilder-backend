import datetime
from typing import List, Optional
import math
import pandas as pd
import strawberry

from dashboard_builder_backend.data_loader import load_fails, load_censors
from dashboard_builder_backend.utils.histograms import (
    build_age_index_histogram_data,
    build_timestamp_histogram_data,
    build_numeric_histogram_data,
)
from dashboard_builder_backend.utils.samplers import (
    build_weibull_mixture_density_data,
    x_max_from_data,
)

def _safe_float(val) -> float:
    if pd.isna(val) or math.isnan(val):
        return 0.0
    return float(val)

@strawberry.type
class HistogramSeries:
    name: str
    counts: List[float]

@strawberry.type
class TimestampHistogram:
    bin_edges: List[str]
    bin_centers: List[str]
    series: List[HistogramSeries]

@strawberry.type
class AgeIndexHistogram:
    bin_edges: List[float]
    bin_centers: List[float]
    series: List[HistogramSeries]

@strawberry.type
class NumericHistogram:
    bin_edges: List[float]
    bin_centers: List[float]
    series: List[HistogramSeries]

@strawberry.type
class DensitySeries:
    name: str
    kind: str
    y: List[float]
    weight: Optional[float] = None
    scale: Optional[float] = None
    shape: Optional[float] = None

@strawberry.type
class WeibullMixtureDensity:
    x: List[float]
    series: List[DensitySeries]

@strawberry.type
class EventRecord:
    unit_id: str
    timestamp: datetime.datetime
    age_index: float
    is_failure: bool

@strawberry.type
class Query:
    @strawberry.field
    def get_event_data(
        self,
        unit_id: Optional[str] = None,
        start_time: Optional[datetime.datetime] = None,
        end_time: Optional[datetime.datetime] = None,
        failures_only: Optional[bool] = False,
    ) -> List[EventRecord]:
        fails_df = load_fails()
        fails_df['is_failure'] = True
        censors_df = load_censors()
        censors_df['is_failure'] = False
        
        df = pd.concat([fails_df, censors_df], ignore_index=True)

        if failures_only:
            df = df[df['is_failure'] == True]
            
        if unit_id:
            df = df[df['unit_id'] == unit_id]
        if start_time:
            df = df[df['timestamp'] >= pd.to_datetime(start_time)]
        if end_time:
            df = df[df['timestamp'] <= pd.to_datetime(end_time)]

        records = []
        for _, row in df.iterrows():
            records.append(
                EventRecord(
                    unit_id=str(row['unit_id']),
                    timestamp=row['timestamp'].to_pydatetime(),
                    age_index=_safe_float(row['age_index']),
                    is_failure=bool(row['is_failure']),
                )
            )
        return records

    @strawberry.field
    def get_timestamp_histogram(
        self, bins: int = 50
    ) -> TimestampHistogram:
        hist_data = build_timestamp_histogram_data(
            fails_df=load_fails(), censors_df=load_censors(), bins=bins
        )
        return TimestampHistogram(
            bin_edges=hist_data['bin_edges'],
            bin_centers=hist_data['bin_centers'],
            series=[
                HistogramSeries(name=s['name'], counts=s['counts'])
                for s in hist_data['series']
            ],
        )

    @strawberry.field
    def get_age_index_histogram(
        self,
        bins: int = 50,
        density: bool = False,
        positive_only: bool = True,
    ) -> AgeIndexHistogram:
        hist_data = build_age_index_histogram_data(
            fails_df=load_fails(),
            censors_df=load_censors(),
            bins=bins,
            density=density,
            positive_only=positive_only,
        )
        return AgeIndexHistogram(
            bin_edges=hist_data['bin_edges'],
            bin_centers=hist_data['bin_centers'],
            series=[
                HistogramSeries(name=s['name'], counts=s['counts'])
                for s in hist_data['series']
            ],
        )

    @strawberry.field
    def get_weibull_mixture_density(
        self,
        mixture_coeffs: List[float],
        scale_params: List[float],
        shape_params: List[float],
    ) -> WeibullMixtureDensity:
        fails_df = load_fails()
        x_max = x_max_from_data(fails_df)

        density_data = build_weibull_mixture_density_data(
            mixture_coeffs=mixture_coeffs,
            scale_params=scale_params,
            shape_params=shape_params,
            x_max=x_max,
        )
        return WeibullMixtureDensity(
            x=density_data['x'],
            series=[
                DensitySeries(
                    name=s.get('name', ''),
                    kind=s.get('kind', ''),
                    y=s.get('y', []),
                    weight=s.get('weight'),
                    scale=s.get('scale'),
                    shape=s.get('shape'),
                )
                for s in density_data['series']
            ],
        )

schema = strawberry.Schema(query=Query)
