from __future__ import annotations

from collections.abc import ItemsView, KeysView, ValuesView
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar, Union
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")
R = TypeVar("R", bound=BaseModel)

_ALIAS_MAP_CACHE: WeakKeyDictionary[type, Dict[str, str]] = WeakKeyDictionary()


class _DictCompatModel(BaseModel):
    """Pydantic v2 BaseModel with 100% backward-compatible dict-style access.

    Allows callers to read fields using either Python snake_case field names or
    wire camelCase aliases via ``obj["key"]``, ``obj.get("key")``, ``"key" in obj``,
    ``.keys()``, ``.items()``, and ``.values()``, alongside typed attribute access.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @classmethod
    def _alias_to_field_map(cls) -> Dict[str, str]:
        cached = _ALIAS_MAP_CACHE.get(cls)
        if cached is not None:
            return cached
        mapping: Dict[str, str] = {}
        for field_name, field_info in cls.model_fields.items():
            mapping[field_name] = field_name
            if isinstance(field_info.alias, str) and field_info.alias:
                mapping[field_info.alias] = field_name
            if isinstance(field_info.validation_alias, str) and field_info.validation_alias:
                mapping[field_info.validation_alias] = field_name
        _ALIAS_MAP_CACHE[cls] = mapping
        return mapping

    def _dict_view(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for field_name, field_info in type(self).model_fields.items():
            val = getattr(self, field_name)
            if field_name in self.model_fields_set or val is not None:
                key = (
                    field_info.alias
                    if isinstance(field_info.alias, str) and field_info.alias
                    else field_name
                )
                result[key] = val
        if self.model_extra:
            for k, v in self.model_extra.items():
                if k not in result:
                    result[k] = v
        return result

    def __getitem__(self, key: str) -> Any:
        field_name = type(self)._alias_to_field_map().get(key)
        if field_name is not None:
            return getattr(self, field_name)
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        field_name = type(self)._alias_to_field_map().get(key)
        if field_name is not None:
            val = getattr(self, field_name)
            if val is None and field_name not in self.model_fields_set:
                return default
            return val
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        field_name = type(self)._alias_to_field_map().get(key)
        if field_name is not None:
            val = getattr(self, field_name)
            return field_name in self.model_fields_set or val is not None
        return bool(self.model_extra and key in self.model_extra)

    def keys(self) -> KeysView[str]:
        return self._dict_view().keys()

    def items(self) -> ItemsView[str, Any]:
        return self._dict_view().items()

    def values(self) -> ValuesView[Any]:
        return self._dict_view().values()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return any(
                candidate == other
                for candidate in (
                    self.model_dump(by_alias=True),
                    self.model_dump(by_alias=True, exclude_none=True),
                    self.model_dump(by_alias=True, exclude_unset=True),
                    self.model_dump(),
                    self.model_dump(exclude_none=True),
                )
            )
        return super().__eq__(other)


class TimeSeriesPoint(_DictCompatModel):
    """Single timestamped observation returned by a Time-Series Property query."""

    timestamp: str
    value: Any = None
    extra: Optional[Dict[str, Any]] = None

    @property
    def float_value(self) -> Optional[float]:
        if self.value is None or isinstance(self.value, bool):
            return None
        if isinstance(self.value, (int, float, Decimal)):
            return float(self.value)
        try:
            return float(self.value)
        except (TypeError, ValueError):
            return None

    @property
    def decimal_value(self) -> Optional[Decimal]:
        if self.value is None or isinstance(self.value, bool):
            return None
        if isinstance(self.value, Decimal):
            return self.value
        if isinstance(self.value, int):
            return Decimal(self.value)
        if isinstance(self.value, float):
            return Decimal(str(self.value))
        try:
            return Decimal(str(self.value))
        except (InvalidOperation, TypeError, ValueError):
            return None


class TimeSeriesSummary(_DictCompatModel):
    """Server-side statistical summary for a Time-Series bucket."""

    count: Optional[int] = None
    min: Optional[float] = None
    max: Optional[float] = None
    avg: Optional[float] = None
    p50: Optional[float] = None
    p95: Optional[float] = None
    stddev: Optional[float] = None
    latest_value: Any = Field(default=None, alias="latestValue")
    latest_timestamp: Optional[str] = Field(default=None, alias="latestTimestamp")


class TimeSeriesBucket(_DictCompatModel):
    """Series of observations grouped by entity key."""

    primary_key: Optional[str] = Field(default=None, alias="primaryKey")
    series_key: Optional[str] = Field(default=None, alias="seriesKey")
    summary: Optional[TimeSeriesSummary] = None
    points: List[TimeSeriesPoint] = Field(default_factory=list)

    @property
    def effective_key(self) -> str:
        return self.primary_key or self.series_key or ""


class TimeSeriesResult(_DictCompatModel):
    """Typed response returned by `POST /api/v1/ontology/objects/{obj}/timeseries/{prop}:query`."""

    object_name: Optional[str] = Field(default=None, alias="objectName")
    property_api_name: Optional[str] = Field(default=None, alias="propertyApiName")
    value_type: Optional[str] = Field(default=None, alias="valueType")
    unit: Optional[str] = None
    total_points: int = Field(default=0, alias="totalPoints")
    truncated: bool = False
    series: List[TimeSeriesBucket] = Field(default_factory=list)


class GeoMatchedItem(_DictCompatModel):
    """Single spatial match entry returned in `GeoQueryRespVO.items`."""

    primary_key: Optional[str] = Field(default=None, alias="primaryKey")
    geometry: Optional[Dict[str, Any]] = None
    distance_meters: Optional[float] = Field(default=None, alias="distanceMeters")
    properties: Dict[str, Any] = Field(default_factory=dict)


class GeoQueryResult(_DictCompatModel, Generic[T]):
    """Typed response returned by geospatial queries (`POST /api/v1/ontology/objects/{obj}/geo/{prop}:query`).

    Supports both typed object record lists (`records: List[T]`, `total`, `masked_properties`)
    and `GeoQueryRespVO` wire payloads (`totalMatched`, `items`).
    """

    records: List[T] = Field(default_factory=list)
    total: int = 0
    masked_properties: Dict[str, str] = Field(default_factory=dict, alias="maskedProperties")
    object_name: Optional[str] = Field(default=None, alias="objectName")
    property_api_name: Optional[str] = Field(default=None, alias="propertyApiName")
    operation: Optional[str] = None
    total_matched: Optional[int] = Field(default=None, alias="totalMatched")

    @model_validator(mode="after")
    def _normalize_geo_result(self) -> GeoQueryResult[T]:
        if self.model_extra and isinstance(self.model_extra.get("items"), list):
            self.model_extra["items"] = [
                item if isinstance(item, GeoMatchedItem) else GeoMatchedItem.model_validate(item)
                if isinstance(item, dict)
                else item
                for item in self.model_extra["items"]
            ]
        if "total" not in self.model_fields_set and self.total == 0:
            if self.total_matched is not None:
                self.total = self.total_matched
            elif self.records:
                self.total = len(self.records)
        return self


class UnitConversionResult(_DictCompatModel):
    """Typed response returned by `POST /api/v1/ontology/value-types:convert-unit`."""

    from_value_type: Optional[str] = Field(default=None, alias="fromValueType")
    to_value_type: Optional[str] = Field(default=None, alias="toValueType")
    input_value: Optional[float] = Field(default=None, alias="inputValue")
    converted_value: float = Field(alias="convertedValue")
    dimension: Optional[str] = None
    source_symbol: Optional[str] = Field(default=None, alias="sourceSymbol")
    target_symbol: Optional[str] = Field(default=None, alias="targetSymbol")

    @model_validator(mode="before")
    @classmethod
    def _coerce_source_value(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "inputValue" not in data
            and "input_value" not in data
            and "sourceValue" in data
        ):
            copied = dict(data)
            copied["inputValue"] = data["sourceValue"]
            return copied
        return data


class FunctionRunResult(_DictCompatModel):
    """Typed response for sync/async Hosted Ontology Function execution and run polling."""

    run_id: Optional[str] = Field(default=None, alias="runId")
    id: Optional[str] = None
    api_name: Optional[str] = Field(default=None, alias="apiName")
    status: Optional[str] = None
    output: Any = None
    result_json: Any = Field(default=None, alias="resultJson")
    error_message: Optional[str] = Field(default=None, alias="errorMessage")
    trace_id: Optional[str] = Field(default=None, alias="traceId")

    @property
    def effective_run_id(self) -> Optional[str]:
        return self.run_id or self.id

    def output_as(self, model_cls: Type[R]) -> R:
        """Parse function output (`output`, `result_json`, or direct payload fields) into a Pydantic model."""
        payload = self.output if self.output is not None else self.result_json
        if payload is None:
            payload = self.model_dump(by_alias=True, exclude_none=True)
        if isinstance(payload, model_cls):
            return payload
        if isinstance(payload, str):
            return model_cls.model_validate_json(payload)
        return model_cls.model_validate(payload)


class ValueTypeInfo(_DictCompatModel):
    """Semantic ValueType descriptor returned by `GET /api/v1/ontology/value-types`."""

    name: Optional[str] = None
    api_name: Optional[str] = Field(default=None, alias="apiName")
    display_name: Optional[str] = Field(default=None, alias="displayName")
    base_type: Optional[str] = Field(default=None, alias="baseType")
    unit: Optional[Union[str, Dict[str, Any]]] = None
    dimension: Optional[str] = None
    polarity: Optional[str] = None
    min_val: Optional[float] = Field(default=None, alias="minVal")
    max_val: Optional[float] = Field(default=None, alias="maxVal")

    @model_validator(mode="after")
    def _extract_nested_metadata(self) -> ValueTypeInfo:
        extra = self.model_extra or {}
        if self.dimension is None and isinstance(self.unit, dict):
            dim = self.unit.get("dimension")
            if isinstance(dim, str):
                self.dimension = dim
        if self.polarity is None and isinstance(extra.get("semantics"), dict):
            pol = extra["semantics"].get("polarity")
            if isinstance(pol, str):
                self.polarity = pol
        if isinstance(extra.get("validation"), dict):
            val_cfg = extra["validation"]
            if self.min_val is None and val_cfg.get("min") is not None:
                self.min_val = float(val_cfg["min"])
            if self.max_val is None and val_cfg.get("max") is not None:
                self.max_val = float(val_cfg["max"])
        return self

    @property
    def effective_name(self) -> str:
        return self.name or self.api_name or ""

    @property
    def unit_symbol(self) -> Optional[str]:
        if isinstance(self.unit, str):
            return self.unit
        if isinstance(self.unit, dict):
            sym = self.unit.get("symbol")
            return str(sym) if sym is not None else None
        return None


class DecisionVerdict(_DictCompatModel):
    """Typed response for DMN Decision Model evaluation (``DecisionVerdictDTO``).

    Exposes canonical ``DecisionVerdictDTO`` fields (`model_api_name`, `status`,
    `gate_triggered`, `primary`, `hits`, `total_score`, `grade`, etc.) alongside
    a backward-compatible ``verdict`` property and full dict-style access.
    """

    model_api_name: Optional[str] = Field(default=None, alias="modelApiName")
    model_version: Optional[int] = Field(default=None, alias="modelVersion")
    mode: Optional[str] = None
    target_object: Optional[str] = Field(default=None, alias="targetObject")
    object_id: Optional[str] = Field(default=None, alias="objectId")
    status: Optional[str] = None
    gate_triggered: Optional[Dict[str, Any]] = Field(default=None, alias="gateTriggered")
    primary: Optional[Dict[str, Any]] = None
    hits: List[Dict[str, Any]] = Field(default_factory=list)
    inconclusive_rules: List[Dict[str, Any]] = Field(default_factory=list, alias="inconclusiveRules")
    total_score: Optional[float] = Field(default=None, alias="totalScore")
    grade: Optional[str] = None
    grade_label: Optional[str] = Field(default=None, alias="gradeLabel")
    aggregate_value: Any = Field(default=None, alias="aggregateValue")
    drill_downs: List[Dict[str, Any]] = Field(default_factory=list, alias="drillDowns")
    recommended_actions: List[Dict[str, Any]] = Field(default_factory=list, alias="recommendedActions")
    reasoning_handoffs: List[Dict[str, Any]] = Field(default_factory=list, alias="reasoningHandoffs")
    resolved_refs: Dict[str, Any] = Field(default_factory=dict, alias="resolvedRefs")
    duration_ms: Optional[int] = Field(default=None, alias="durationMs")

    @property
    def verdict(self) -> Any:
        extra = self.model_extra or {}
        if "verdict" in extra and extra["verdict"] is not None:
            return extra["verdict"]
        if "decision" in extra and extra["decision"] is not None:
            return extra["decision"]
        st = (self.status or "").strip().upper()
        if st == "GATE_SHORT_CIRCUIT":
            if isinstance(self.gate_triggered, dict):
                out = self.gate_triggered.get("output") or self.gate_triggered.get("outputs")
                if isinstance(out, dict) and out.get("verdict") is not None:
                    return out["verdict"]
            return "BLOCK"
        if st == "DECIDED":
            if isinstance(self.primary, dict):
                if "outputs" in self.primary and self.primary["outputs"] is not None:
                    return self.primary["outputs"]
                if "output" in self.primary and self.primary["output"] is not None:
                    return self.primary["output"]
            return "PASS"
        if st:
            return st
        return None

    def __getitem__(self, key: str) -> Any:
        if key == "verdict" and not (self.model_extra and "verdict" in self.model_extra):
            val = self.verdict
            if val is not None:
                return val
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "verdict" and not (self.model_extra and "verdict" in self.model_extra):
            val = self.verdict
            return val if val is not None else default
        return super().get(key, default)
