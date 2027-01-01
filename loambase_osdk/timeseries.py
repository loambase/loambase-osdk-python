from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

from loambase_osdk.models import TimeSeriesResult

if TYPE_CHECKING:
    from loambase_osdk.client import LoambaseClient


class TimeSeriesAccessor:
    """
    Typed accessor for a platform Time-Series Property (TSP) mounted on an Ontology ObjectType.

    Supports:
    - `.points(...)`: governed time-window + entity-key point query with built-in statistical summary
      (`min`, `max`, `avg`, `p50`, `p95`, `stddev`, `latestValue`)
    - `.to_polars(...)`: zero-copy governed analytics slice directly into Polars DataFrame
    """

    def __init__(self, client: LoambaseClient, object_name: str, property_api_name: str) -> None:
        self._client = client
        self._object_name = object_name
        self._property_api_name = property_api_name

    @property
    def object_name(self) -> str:
        return self._object_name

    @property
    def property_api_name(self) -> str:
        return self._property_api_name

    def points(
        self,
        primary_keys: Optional[Sequence[str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        include_extra_columns: bool = True,
        max_points: int = 10_000,
    ) -> TimeSeriesResult:
        return self._client.query_timeseries(
            object_name=self._object_name,
            property_api_name=self._property_api_name,
            primary_keys=primary_keys,
            start_time=start_time,
            end_time=end_time,
            filters=filters,
            include_extra_columns=include_extra_columns,
            max_points=max_points,
        )

    def to_polars(
        self,
        select_columns: Optional[Sequence[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_rows: int = 50_000,
        prefer_parquet: bool = False,
    ) -> Any:
        slice_vo = self._client.export_slice(
            object_name=self._object_name,
            time_series_property=self._property_api_name,
            select_properties=select_columns,
            exact_filters=filters,
            max_rows=max_rows,
            prefer_presigned_parquet=prefer_parquet,
            alias=f"{self._object_name}_{self._property_api_name}",
        )
        return self._client.slice_to_polars(slice_vo)
