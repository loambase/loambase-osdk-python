from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Generic, Mapping, Optional, Sequence, TypeVar, Union

from pydantic import BaseModel

from loambase_osdk.filters import FilterExpr

E = TypeVar("E")

NumberValue = Union[int, float]
DecimalValue = Union[Decimal, str, int, float]
DateValue = Union[str, date, datetime]


def _unwrap_enum(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    return value


def _normalize_date_value(value: DateValue) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


@dataclass(frozen=True)
class SortSpec:
    """Immutable sort specification for Ontology queries."""

    property_api_name: str
    direction: str = "ASC"

    def __post_init__(self) -> None:
        dir_upper = self.direction.strip().upper()
        if dir_upper not in ("ASC", "DESC"):
            raise ValueError(f"Sort direction must be 'ASC' or 'DESC', got {self.direction!r}")
        object.__setattr__(self, "direction", dir_upper)

    def to_wire(self) -> Dict[str, str]:
        return {
            "propertyApiName": self.property_api_name,
            "direction": self.direction,
        }


class _BaseField:
    """Base descriptor for typed Ontology property predicates."""

    __slots__ = ("property_api_name",)

    def __init__(self, property_api_name: str) -> None:
        cleaned = (property_api_name or "").strip()
        if not cleaned:
            raise ValueError("property_api_name must not be empty")
        self.property_api_name = cleaned

    @property
    def name(self) -> str:
        return self.property_api_name

    def is_null(self) -> FilterExpr:
        return FilterExpr.is_null(self.property_api_name)

    def is_not_null(self) -> FilterExpr:
        return FilterExpr.is_not_null(self.property_api_name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.property_api_name!r})"


class _SortableField(_BaseField):
    """Mixin adding `.asc()` and `.desc()` sort specification builders."""

    __slots__ = ()

    def asc(self) -> SortSpec:
        return SortSpec(self.property_api_name, "ASC")

    def desc(self) -> SortSpec:
        return SortSpec(self.property_api_name, "DESC")


class StringField(_SortableField):
    """Typed field descriptor for STRING and RICH_TEXT properties."""

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, _unwrap_enum(value))

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, _unwrap_enum(value))

    def eq(self, value: str) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, _unwrap_enum(value))

    def ne(self, value: str) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, _unwrap_enum(value))

    def in_(self, values: Sequence[str]) -> FilterExpr:
        return FilterExpr.in_(self.property_api_name, [_unwrap_enum(v) for v in values])

    def not_in(self, values: Sequence[str]) -> FilterExpr:
        return FilterExpr.nin(self.property_api_name, [_unwrap_enum(v) for v in values])

    def contains(self, value: str) -> FilterExpr:
        return FilterExpr.contains(self.property_api_name, value)

    def like(self, pattern: str) -> FilterExpr:
        return FilterExpr.like(self.property_api_name, pattern)

    def ilike(self, pattern: str) -> FilterExpr:
        return FilterExpr.ilike(self.property_api_name, pattern)

    def starts_with(self, prefix: str) -> FilterExpr:
        return FilterExpr.starts_with(self.property_api_name, prefix)

    def ends_with(self, suffix: str) -> FilterExpr:
        return FilterExpr.ends_with(self.property_api_name, suffix)

    def is_empty(self) -> FilterExpr:
        return FilterExpr.is_empty(self.property_api_name)

    def is_not_empty(self) -> FilterExpr:
        return FilterExpr.is_not_empty(self.property_api_name)


class EnumField(_SortableField, Generic[E]):
    """Typed field descriptor for controlled enum STRING properties.

    Automatically unwraps Python ``Enum.value`` whenever a Python ``Enum`` member is passed.
    """

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, _unwrap_enum(value))

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, _unwrap_enum(value))

    def eq(self, value: Union[E, Enum, str]) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, _unwrap_enum(value))

    def ne(self, value: Union[E, Enum, str]) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, _unwrap_enum(value))

    def in_(self, values: Sequence[Union[E, Enum, str]]) -> FilterExpr:
        return FilterExpr.in_(self.property_api_name, [_unwrap_enum(v) for v in values])

    def not_in(self, values: Sequence[Union[E, Enum, str]]) -> FilterExpr:
        return FilterExpr.nin(self.property_api_name, [_unwrap_enum(v) for v in values])


class NumberField(_SortableField):
    """Typed field descriptor for INTEGER, LONG, and DOUBLE numeric properties."""

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, value)

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, value)

    def __gt__(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, value)

    def __ge__(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, value)

    def __lt__(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, value)

    def __le__(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, value)

    def eq(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, value)

    def ne(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, value)

    def gt(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, value)

    def gte(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, value)

    def lt(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, value)

    def lte(self, value: NumberValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, value)

    def in_(self, values: Sequence[NumberValue]) -> FilterExpr:
        return FilterExpr.in_(self.property_api_name, values)

    def not_in(self, values: Sequence[NumberValue]) -> FilterExpr:
        return FilterExpr.nin(self.property_api_name, values)


class DecimalField(_SortableField):
    """Typed field descriptor for arbitrary-precision DECIMAL properties."""

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, value)

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, value)

    def __gt__(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, value)

    def __ge__(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, value)

    def __lt__(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, value)

    def __le__(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, value)

    def eq(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, value)

    def ne(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, value)

    def gt(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, value)

    def gte(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, value)

    def lt(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, value)

    def lte(self, value: DecimalValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, value)

    def in_(self, values: Sequence[DecimalValue]) -> FilterExpr:
        return FilterExpr.in_(self.property_api_name, values)

    def not_in(self, values: Sequence[DecimalValue]) -> FilterExpr:
        return FilterExpr.nin(self.property_api_name, values)


class BooleanField(_BaseField):
    """Typed field descriptor for BOOLEAN properties."""

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, value)

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, value)

    def eq(self, value: bool) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, value)

    def ne(self, value: bool) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, value)


class DateField(_SortableField):
    """Typed field descriptor for DATE and TIMESTAMP properties."""

    __slots__ = ()

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.eq(self.property_api_name, _normalize_date_value(value))

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr.ne(self.property_api_name, _normalize_date_value(value))

    def __gt__(self, value: DateValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, _normalize_date_value(value))

    def __ge__(self, value: DateValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, _normalize_date_value(value))

    def __lt__(self, value: DateValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, _normalize_date_value(value))

    def __le__(self, value: DateValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, _normalize_date_value(value))

    def eq(self, value: DateValue) -> FilterExpr:
        return FilterExpr.eq(self.property_api_name, _normalize_date_value(value))

    def ne(self, value: DateValue) -> FilterExpr:
        return FilterExpr.ne(self.property_api_name, _normalize_date_value(value))

    def gt(self, value: DateValue) -> FilterExpr:
        return FilterExpr.gt(self.property_api_name, _normalize_date_value(value))

    def gte(self, value: DateValue) -> FilterExpr:
        return FilterExpr.gte(self.property_api_name, _normalize_date_value(value))

    def lt(self, value: DateValue) -> FilterExpr:
        return FilterExpr.lt(self.property_api_name, _normalize_date_value(value))

    def lte(self, value: DateValue) -> FilterExpr:
        return FilterExpr.lte(self.property_api_name, _normalize_date_value(value))

    def in_(self, values: Sequence[DateValue]) -> FilterExpr:
        return FilterExpr.in_(self.property_api_name, [_normalize_date_value(v) for v in values])

    def not_in(self, values: Sequence[DateValue]) -> FilterExpr:
        return FilterExpr.nin(self.property_api_name, [_normalize_date_value(v) for v in values])


class ArrayField(_BaseField):
    """Typed field descriptor for ARRAY properties."""

    __slots__ = ()

    def contains(self, value: Any) -> FilterExpr:
        return FilterExpr.contains(self.property_api_name, value)

    def is_empty(self) -> FilterExpr:
        return FilterExpr.is_empty(self.property_api_name)

    def is_not_empty(self) -> FilterExpr:
        return FilterExpr.is_not_empty(self.property_api_name)


class StructField(_BaseField):
    """Typed field descriptor for STRUCT properties."""

    __slots__ = ()

    def contains(self, value: Any) -> FilterExpr:
        return FilterExpr.contains(self.property_api_name, value)

    def like(self, pattern: str) -> FilterExpr:
        return FilterExpr.like(self.property_api_name, pattern)

    def ilike(self, pattern: str) -> FilterExpr:
        return FilterExpr.ilike(self.property_api_name, pattern)


class GeoPointField(_BaseField):
    """Typed field descriptor for GEOPOINT properties."""

    __slots__ = ()

    def geo_bbox(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> FilterExpr:
        return FilterExpr.geo_bbox(self.property_api_name, min_lon, min_lat, max_lon, max_lat)

    def geo_within_distance(
        self,
        center_lat: float,
        center_lon: float,
        radius_meters: float,
    ) -> FilterExpr:
        return FilterExpr.geo_within_distance(
            self.property_api_name, center_lat, center_lon, radius_meters
        )

    def geo_intersects(self, geometry: Union[BaseModel, Mapping[str, Any]]) -> FilterExpr:
        return FilterExpr.geo_intersects(self.property_api_name, geometry)


class GeoShapeField(_BaseField):
    """Typed field descriptor for GEOSHAPE properties."""

    __slots__ = ()

    def geo_bbox(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> FilterExpr:
        return FilterExpr.geo_bbox(self.property_api_name, min_lon, min_lat, max_lon, max_lat)

    def geo_contains_point(self, point_lat: float, point_lon: float) -> FilterExpr:
        return FilterExpr.geo_contains_point(self.property_api_name, point_lat, point_lon)

    def geo_intersects(self, geometry: Union[BaseModel, Mapping[str, Any]]) -> FilterExpr:
        return FilterExpr.geo_intersects(self.property_api_name, geometry)


class MediaField(_BaseField):
    """Typed field descriptor for MEDIA_REF and MEDIA_LIST properties."""

    __slots__ = ()

    def is_empty(self) -> FilterExpr:
        return FilterExpr.is_empty(self.property_api_name)

    def is_not_empty(self) -> FilterExpr:
        return FilterExpr.is_not_empty(self.property_api_name)


class TimeSeriesField(_BaseField):
    """Typed field descriptor for TIME_SERIES properties."""

    __slots__ = ()

    def ts_has_data(self, window: Optional[str] = None) -> FilterExpr:
        return FilterExpr.ts_has_data(self.property_api_name, window=window)

    def ts_no_data(self, window: Optional[str] = None) -> FilterExpr:
        return FilterExpr.ts_no_data(self.property_api_name, window=window)

    def ts_agg_compare(
        self,
        agg: str,
        op: str,
        threshold: Union[int, float],
        window: Optional[str] = None,
    ) -> FilterExpr:
        return FilterExpr.ts_agg_compare(
            self.property_api_name, agg, op, threshold, window=window
        )

    def ts_latest_eq(self, value: Any, window: Optional[str] = None) -> FilterExpr:
        return FilterExpr.ts_latest_eq(self.property_api_name, value, window=window)

    def ts_any_match(self, values: Sequence[Any], window: Optional[str] = None) -> FilterExpr:
        return FilterExpr.ts_any_match(self.property_api_name, values, window=window)

    def ts_match_count(
        self,
        values: Sequence[Any],
        min_count: int = 1,
        window: Optional[str] = None,
    ) -> FilterExpr:
        return FilterExpr.ts_match_count(
            self.property_api_name, values, min_count=min_count, window=window
        )


__all__ = [
    "SortSpec",
    "StringField",
    "EnumField",
    "NumberField",
    "DecimalField",
    "BooleanField",
    "DateField",
    "ArrayField",
    "StructField",
    "GeoPointField",
    "GeoShapeField",
    "MediaField",
    "TimeSeriesField",
]
