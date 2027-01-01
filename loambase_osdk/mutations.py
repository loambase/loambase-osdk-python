from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, Generic, List, Literal, Mapping, Optional, Type, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field

from loambase_osdk.models import _DictCompatModel

T = TypeVar("T")

BatchWriteMode = Literal["CREATE", "UPSERT", "UPDATE", "DELETE"]


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, BaseModel):
        return val.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(val, Decimal):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(item) for item in val]
    return val


def serialize_create_payload(payload: Union[BaseModel, Mapping[str, Any], None]) -> Dict[str, Any]:
    """Serialize a full creation/upsert payload (JSON-safe, omitting unset/None optional fields)."""
    if payload is None:
        return {}
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json", by_alias=True, exclude_none=True)
    return {str(k): _json_safe_value(v) for k, v in payload.items()}


def serialize_patch_payload(patch: Union[BaseModel, Mapping[str, Any], None]) -> Dict[str, Any]:
    """
    Serialize a partial update patch payload.

    CRITICAL: For Pydantic ``BaseModel`` patches, uses ``exclude_unset=True`` so fields
    that were not explicitly provided by the caller are NEVER sent as ``null``.
    """
    if patch is None:
        return {}
    if isinstance(patch, BaseModel):
        return patch.model_dump(mode="json", by_alias=True, exclude_unset=True)
    return {str(k): _json_safe_value(v) for k, v in patch.items()}


def unwrap_mutation_snapshot(object_name: str, snapshot_raw: Any) -> Dict[str, Any]:
    """
    Unwrap backend mutation snapshots supporting BOTH flat maps (``{"equip_id": ...}``)
    and nested envelopes (``{objectName: {...}}`` or ``{"default": {...}}``).
    """
    if not isinstance(snapshot_raw, dict) or not snapshot_raw:
        return {}
    by_obj = snapshot_raw.get(object_name)
    if isinstance(by_obj, dict):
        return dict(by_obj)
    by_default = snapshot_raw.get("default")
    if isinstance(by_default, dict) and len(snapshot_raw) == 1:
        return dict(by_default)
    return dict(snapshot_raw)


def decode_optional_model(raw: Dict[str, Any], model_cls: Optional[Type[T]]) -> Optional[T]:
    if not raw:
        return None
    if model_cls is None or model_cls is dict or not hasattr(model_cls, "model_validate"):
        return raw  # type: ignore[return-value]
    return model_cls.model_validate(raw)  # type: ignore[attr-defined]


class PageResult(_DictCompatModel, Generic[T]):
    """
    Typed paginated Ontology query result carrying pagination metadata,
    Column-Level Security (CLS) ``masked_properties``, and query ``warnings``.
    """

    records: List[T] = Field(default_factory=list)
    total: Optional[int] = 0
    current: int = 1
    size: int = 20
    has_exact_total: bool = Field(default=True, alias="hasExactTotal")
    has_more: Optional[bool] = Field(default=None, alias="hasMore")
    next_cursor: Optional[str] = Field(default=None, alias="nextCursor")
    masked_properties: Dict[str, str] = Field(default_factory=dict, alias="maskedProperties")
    warnings: List[str] = Field(default_factory=list)

    @property
    def total_known(self) -> bool:
        return bool(self.has_exact_total and self.total is not None and self.total >= 0)

    @property
    def has_next_page(self) -> bool:
        if self.has_more is not None:
            return bool(self.has_more)
        if self.next_cursor:
            return True
        if self.total_known and self.total is not None:
            return self.size > 0 and (self.current * self.size) < self.total
        return self.size > 0 and len(self.records) >= self.size

    def is_masked(self, field_api_name: str) -> bool:
        return bool(field_api_name and self.masked_properties.get(field_api_name))

    def format_field(self, value: Any, field_api_name: str) -> str:
        """
        CLS-safe display formatter for a field value on this page.

        Returns ``"•••"`` when the field is masked or equals ``"***"``, preserves ``"sha256:..."``
        hashes, and returns ``"—"`` for ``None``, empty strings, or ``NaN``/``Inf`` values.
        """
        strategy = self.masked_properties.get(field_api_name)
        if strategy:
            if isinstance(value, str) and value.strip().startswith("sha256:"):
                return value.strip()
            return "•••"
        if value is None:
            return "—"
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return "—"
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "***":
                return "•••"
            if stripped == "" or stripped.lower() == "nan":
                return "—"
            return value
        text = str(value)
        if text == "***":
            return "•••"
        if text == "" or text.lower() == "nan":
            return "—"
        return text


@dataclass(frozen=True)
class AggregateSpec:
    """Immutable aggregation specification for ``POST /api/v1/ontology/query``."""

    property_api_name: Optional[str] = None
    metric_api_name: Optional[str] = None
    operator: Optional[str] = None
    alias: Optional[str] = None

    def to_wire(self) -> Dict[str, Any]:
        wire: Dict[str, Any] = {}
        if self.property_api_name is not None:
            wire["propertyApiName"] = self.property_api_name
        if self.metric_api_name is not None:
            wire["metricApiName"] = self.metric_api_name
        if self.operator is not None:
            wire["operator"] = self.operator.strip().upper()
        if self.alias is not None:
            wire["alias"] = self.alias
        return wire

    @classmethod
    def count(cls, property_api_name: Optional[str] = None, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="COUNT", alias=alias)

    @classmethod
    def sum(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="SUM", alias=alias)

    @classmethod
    def avg(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="AVG", alias=alias)

    @classmethod
    def min(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="MIN", alias=alias)

    @classmethod
    def max(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="MAX", alias=alias)

    @classmethod
    def count_distinct(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="COUNT_DISTINCT", alias=alias)

    @classmethod
    def p50(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="P50", alias=alias)

    @classmethod
    def p90(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="P90", alias=alias)

    @classmethod
    def p95(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="P95", alias=alias)

    @classmethod
    def stddev(cls, property_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        return cls(property_api_name=property_api_name, operator="STDDEV", alias=alias)

    @classmethod
    def metric(cls, metric_api_name: str, alias: Optional[str] = None) -> AggregateSpec:
        cleaned = (metric_api_name or "").strip()
        if not cleaned:
            raise ValueError("metric_api_name must not be empty")
        return cls(metric_api_name=cleaned, alias=alias or cleaned)


class MutationResult(_DictCompatModel, Generic[T]):
    """Typed response returned by direct CRUD / Link / Unlink Ontology mutation endpoints."""

    affected_rows: int = Field(default=0, alias="affectedRows")
    snapshot: Optional[T] = None
    raw_snapshot: Dict[str, Any] = Field(default_factory=dict, alias="rawSnapshot")
    rule_decision: Optional[Dict[str, Any]] = Field(default=None, alias="ruleDecision")

    @classmethod
    def from_wire(
        cls,
        object_name: str,
        raw: Any,
        model_cls: Optional[Type[T]] = None,
    ) -> MutationResult[T]:
        payload = raw if isinstance(raw, dict) else {}
        affected = payload.get("affectedRows")
        if affected is None:
            affected = payload.get("affected_rows", 0)
        unwrapped = unwrap_mutation_snapshot(object_name, payload.get("snapshot"))
        decoded = decode_optional_model(unwrapped, model_cls)
        rule_decision = payload.get("ruleDecision")
        if rule_decision is None:
            rule_decision = payload.get("rule_decision")
        return cls(
            affected_rows=int(affected or 0),
            snapshot=decoded,
            raw_snapshot=unwrapped,
            rule_decision=dict(rule_decision) if isinstance(rule_decision, dict) else None,
        )


class BatchWriteItem(BaseModel):
    """Single item in a ``POST /api/v1/ontology/objects/{obj}:batch-write`` request."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    primary_key_value: Optional[str] = Field(default=None, alias="primaryKeyValue")
    # Put Dict[str, Any] before BaseModel so Pydantic v2 preserves plain dicts instead of coercing them into empty BaseModel().
    properties: Optional[Union[Dict[str, Any], BaseModel]] = Field(
        default=None, alias="propertiesByPropertyApiName"
    )


class BatchWriteItemResult(_DictCompatModel, Generic[T]):
    """Per-item outcome inside a ``BatchWriteResult``."""

    index: int = 0
    primary_key: Optional[str] = Field(default=None, alias="primaryKey")
    ok: bool = True
    affected_rows: int = Field(default=0, alias="affectedRows")
    snapshot: Optional[T] = None
    raw_snapshot: Dict[str, Any] = Field(default_factory=dict, alias="rawSnapshot")
    error_code: Optional[str] = Field(default=None, alias="errorCode")
    error_message: Optional[str] = Field(default=None, alias="errorMessage")


class BatchWriteResult(_DictCompatModel, Generic[T]):
    """Aggregated response returned by ``POST /api/v1/ontology/objects/{obj}:batch-write``."""

    mode: str = ""
    atomic: bool = True
    total_count: int = Field(default=0, alias="totalCount")
    succeeded_count: int = Field(default=0, alias="succeededCount")
    failed_count: int = Field(default=0, alias="failedCount")
    results: List[BatchWriteItemResult[T]] = Field(default_factory=list)

    @classmethod
    def from_wire(
        cls,
        object_name: str,
        raw: Any,
        model_cls: Optional[Type[T]] = None,
        *,
        default_mode: str = "",
        default_atomic: bool = True,
    ) -> BatchWriteResult[T]:
        payload = raw if isinstance(raw, dict) else {}
        raw_results = payload.get("results")
        parsed_items: List[BatchWriteItemResult[T]] = []
        if isinstance(raw_results, list):
            for idx, entry in enumerate(raw_results):
                if not isinstance(entry, dict):
                    continue
                item_idx = entry.get("index", idx)
                pk = (
                    entry.get("primaryKey")
                    if "primaryKey" in entry
                    else entry.get("primary_key", entry.get("primaryKeyValue"))
                )
                ok_raw = entry.get("ok") if "ok" in entry else entry.get("success", True)
                affected = entry.get("affectedRows")
                if affected is None:
                    affected = entry.get("affected_rows", 0)
                unwrapped = unwrap_mutation_snapshot(object_name, entry.get("snapshot"))
                decoded = decode_optional_model(unwrapped, model_cls)
                err_code = entry.get("errorCode") if "errorCode" in entry else entry.get("error_code")
                err_msg = entry.get("errorMessage") if "errorMessage" in entry else entry.get("error_message")
                parsed_items.append(
                    BatchWriteItemResult[T](
                        index=int(item_idx),
                        primary_key=str(pk) if pk is not None else None,
                        ok=bool(ok_raw),
                        affected_rows=int(affected or 0),
                        snapshot=decoded,
                        raw_snapshot=unwrapped,
                        error_code=str(err_code) if err_code is not None else None,
                        error_message=str(err_msg) if err_msg is not None else None,
                    )
                )

        total_count = payload.get("totalCount")
        if total_count is None:
            total_count = payload.get("total_count", len(parsed_items))
        succeeded_count = payload.get("succeededCount")
        if succeeded_count is None:
            succeeded_count = payload.get("succeeded_count", sum(1 for r in parsed_items if r.ok))
        failed_count = payload.get("failedCount")
        if failed_count is None:
            failed_count = payload.get("failed_count", sum(1 for r in parsed_items if not r.ok))

        return cls(
            mode=str(payload.get("mode") or default_mode),
            atomic=bool(payload.get("atomic") if "atomic" in payload else default_atomic),
            total_count=int(total_count),
            succeeded_count=int(succeeded_count),
            failed_count=int(failed_count),
            results=parsed_items,
        )


__all__ = [
    "PageResult",
    "AggregateSpec",
    "MutationResult",
    "BatchWriteMode",
    "BatchWriteItem",
    "BatchWriteItemResult",
    "BatchWriteResult",
    "serialize_create_payload",
    "serialize_patch_payload",
    "unwrap_mutation_snapshot",
    "decode_optional_model",
]
