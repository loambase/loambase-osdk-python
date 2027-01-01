from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from pydantic import BaseModel


def _freeze_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return _freeze_value(val.value)
    if isinstance(val, BaseModel):
        return val.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(val, Mapping):
        return {str(k): _freeze_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return tuple(_freeze_value(item) for item in val)
    return val


def _to_wire_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return _to_wire_value(val.value)
    if isinstance(val, BaseModel):
        return val.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(val, Decimal):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _to_wire_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_wire_value(item) for item in val]
    return val


def _normalize_values(values: Any) -> Tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        return (_freeze_value(values),)
    return tuple(_freeze_value(v) for v in values)


@dataclass(frozen=True)
class FilterExpr:
    """
    Immutable, strongly-typed LoamBase Ontology filter AST node.

    Covers all 27 backend `FilterOperatorEnum` operators (comparison, membership,
    string matching, null/empty checks, spatial predicates, and time-series
    predicates) plus boolean combinators (`and_`, `or_`, `not_`).
    """

    property_api_name: Optional[str] = None
    operator: Optional[str] = None
    value: Any = None
    has_value: bool = False
    logic_operator: Optional[str] = None
    conditions: Tuple["FilterExpr", ...] = ()

    @property
    def is_group(self) -> bool:
        return self.logic_operator is not None

    @property
    def is_leaf(self) -> bool:
        return self.property_api_name is not None and self.operator is not None

    # ==================== Comparison operators (6) ====================

    @classmethod
    def eq(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="EQUALS", value=_freeze_value(value), has_value=True)

    @classmethod
    def ne(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="NOT_EQUALS", value=_freeze_value(value), has_value=True)

    @classmethod
    def gt(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="GREATER_THAN", value=_freeze_value(value), has_value=True)

    @classmethod
    def gte(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="GREATER_OR_EQUALS", value=_freeze_value(value), has_value=True)

    @classmethod
    def lt(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="LESS_THAN", value=_freeze_value(value), has_value=True)

    @classmethod
    def lte(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="LESS_OR_EQUALS", value=_freeze_value(value), has_value=True)

    # ==================== Membership operators (2) ====================

    @classmethod
    def in_(cls, field: str, values: Sequence[Any]) -> FilterExpr:
        return cls(property_api_name=field, operator="IN", value=_normalize_values(values), has_value=True)

    @classmethod
    def nin(cls, field: str, values: Sequence[Any]) -> FilterExpr:
        return cls(property_api_name=field, operator="NOT_IN", value=_normalize_values(values), has_value=True)

    @classmethod
    def not_in(cls, field: str, values: Sequence[Any]) -> FilterExpr:
        return cls.nin(field, values)

    # ==================== String / collection matching operators (5) ====================

    @classmethod
    def contains(cls, field: str, value: Any) -> FilterExpr:
        return cls(property_api_name=field, operator="CONTAINS", value=_freeze_value(value), has_value=True)

    @classmethod
    def like(cls, field: str, pattern: str) -> FilterExpr:
        return cls(property_api_name=field, operator="LIKE", value=pattern, has_value=True)

    @classmethod
    def ilike(cls, field: str, pattern: str) -> FilterExpr:
        return cls(property_api_name=field, operator="ILIKE", value=pattern, has_value=True)

    @classmethod
    def starts_with(cls, field: str, prefix: str) -> FilterExpr:
        return cls(property_api_name=field, operator="STARTS_WITH", value=prefix, has_value=True)

    @classmethod
    def ends_with(cls, field: str, suffix: str) -> FilterExpr:
        return cls(property_api_name=field, operator="ENDS_WITH", value=suffix, has_value=True)

    # ==================== Null / empty checks (4) ====================

    @classmethod
    def is_null(cls, field: str) -> FilterExpr:
        return cls(property_api_name=field, operator="IS_NULL", has_value=False)

    @classmethod
    def is_not_null(cls, field: str) -> FilterExpr:
        return cls(property_api_name=field, operator="IS_NOT_NULL", has_value=False)

    @classmethod
    def is_empty(cls, field: str) -> FilterExpr:
        return cls(property_api_name=field, operator="IS_EMPTY", has_value=False)

    @classmethod
    def is_not_empty(cls, field: str) -> FilterExpr:
        return cls(property_api_name=field, operator="IS_NOT_EMPTY", has_value=False)

    # ==================== Spatial / Geo operators (4) ====================

    @classmethod
    def geo_within_distance(
        cls,
        field: str,
        center_lat: float,
        center_lon: float,
        radius_meters: float,
    ) -> FilterExpr:
        return cls(
            property_api_name=field,
            operator="GEO_WITHIN_DISTANCE",
            value={
                "centerLat": center_lat,
                "centerLon": center_lon,
                "radiusMeters": radius_meters,
            },
            has_value=True,
        )

    @classmethod
    def geo_bbox(
        cls,
        field: str,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> FilterExpr:
        return cls(
            property_api_name=field,
            operator="GEO_BBOX",
            value=(min_lon, min_lat, max_lon, max_lat),
            has_value=True,
        )

    @classmethod
    def geo_contains_point(
        cls,
        field: str,
        point_lat: float,
        point_lon: float,
    ) -> FilterExpr:
        return cls(
            property_api_name=field,
            operator="GEO_CONTAINS_POINT",
            value={
                "pointLat": point_lat,
                "pointLon": point_lon,
            },
            has_value=True,
        )

    @classmethod
    def geo_intersects(
        cls,
        field: str,
        geometry: Union[BaseModel, Mapping[str, Any]],
    ) -> FilterExpr:
        geom_dict = (
            geometry.model_dump(mode="json", by_alias=True, exclude_none=True)
            if isinstance(geometry, BaseModel)
            else _freeze_value(geometry)
        )
        return cls(
            property_api_name=field,
            operator="GEO_INTERSECTS",
            value=geom_dict,
            has_value=True,
        )

    # ==================== Time-Series operators (6) ====================

    @classmethod
    def ts_agg_compare(
        cls,
        field: str,
        agg: str,
        op: str,
        threshold: Union[int, float],
        window: Optional[str] = None,
    ) -> FilterExpr:
        payload: Dict[str, Any] = {
            "agg": agg.strip().upper(),
            "op": op.strip().upper(),
            "threshold": threshold,
        }
        if window is not None:
            payload["window"] = window
        return cls(
            property_api_name=field,
            operator="TS_AGG_COMPARE",
            value=payload,
            has_value=True,
        )

    @classmethod
    def ts_latest_eq(
        cls,
        field: str,
        value: Any,
        window: Optional[str] = None,
    ) -> FilterExpr:
        payload: Dict[str, Any] = {"value": _freeze_value(value)}
        if window is not None:
            payload["window"] = window
        return cls(
            property_api_name=field,
            operator="TS_LATEST_EQ",
            value=payload,
            has_value=True,
        )

    @classmethod
    def ts_any_match(
        cls,
        field: str,
        values: Sequence[Any],
        window: Optional[str] = None,
    ) -> FilterExpr:
        payload: Dict[str, Any] = {"values": _normalize_values(values)}
        if window is not None:
            payload["window"] = window
        return cls(
            property_api_name=field,
            operator="TS_ANY_MATCH",
            value=payload,
            has_value=True,
        )

    @classmethod
    def ts_match_count(
        cls,
        field: str,
        values: Sequence[Any],
        min_count: int = 1,
        window: Optional[str] = None,
    ) -> FilterExpr:
        payload: Dict[str, Any] = {
            "values": _normalize_values(values),
            "minCount": min_count,
        }
        if window is not None:
            payload["window"] = window
        return cls(
            property_api_name=field,
            operator="TS_MATCH_COUNT",
            value=payload,
            has_value=True,
        )

    @classmethod
    def ts_has_data(
        cls,
        field: str,
        window: Optional[str] = None,
    ) -> FilterExpr:
        if window is None:
            return cls(property_api_name=field, operator="TS_HAS_DATA", has_value=False)
        return cls(
            property_api_name=field,
            operator="TS_HAS_DATA",
            value={"window": window},
            has_value=True,
        )

    @classmethod
    def ts_no_data(
        cls,
        field: str,
        window: Optional[str] = None,
    ) -> FilterExpr:
        if window is None:
            return cls(property_api_name=field, operator="TS_NO_DATA", has_value=False)
        return cls(
            property_api_name=field,
            operator="TS_NO_DATA",
            value={"window": window},
            has_value=True,
        )

    # ==================== Boolean combinators ====================

    @classmethod
    def and_(cls, *conditions: FilterExpr) -> FilterExpr:
        return cls(logic_operator="AND", conditions=tuple(conditions))

    @classmethod
    def or_(cls, *conditions: FilterExpr) -> FilterExpr:
        return cls(logic_operator="OR", conditions=tuple(conditions))

    @classmethod
    def not_(cls, condition: FilterExpr) -> FilterExpr:
        return cls(logic_operator="NOT", conditions=(condition,))

    def __and__(self, other: FilterExpr) -> FilterExpr:
        if not isinstance(other, FilterExpr):
            return NotImplemented
        return FilterExpr.and_(self, other)

    def __or__(self, other: FilterExpr) -> FilterExpr:
        if not isinstance(other, FilterExpr):
            return NotImplemented
        return FilterExpr.or_(self, other)

    def __invert__(self) -> FilterExpr:
        return FilterExpr.not_(self)

    # ==================== Wire serialization ====================

    def to_wire(self) -> Dict[str, Any]:
        """Serialize this node (leaf or boolean group) into backend FilterNode JSON dict."""
        if self.is_group:
            return {
                "logicOperator": self.logic_operator,
                "conditions": [c.to_wire() for c in self.conditions],
            }
        wire: Dict[str, Any] = {
            "propertyApiName": self.property_api_name,
            "operator": self.operator,
        }
        if self.has_value:
            wire["value"] = _to_wire_value(self.value)
        return wire

    def to_root_wire(self) -> Dict[str, Any]:
        """Serialize as a top-level FilterSpec group (wraps bare leaf in AND)."""
        if self.is_group:
            return self.to_wire()
        return {
            "logicOperator": "AND",
            "conditions": [self.to_wire()],
        }


__all__ = ["FilterExpr"]
