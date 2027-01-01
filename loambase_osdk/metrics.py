from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Type, TypeVar, Union

from pydantic import BaseModel, Field

from loambase_osdk.errors import LoambaseApiError
from loambase_osdk.filters import FilterExpr, _to_wire_value
from loambase_osdk.models import _DictCompatModel
from loambase_osdk.mutations import AggregateSpec

if TYPE_CHECKING:
    from loambase_osdk.client import LoambaseClient

R = TypeVar("R", bound=BaseModel)

_DERIVED_FALLBACK_RE = re.compile(r"derived|派生|expression|composite", re.IGNORECASE)

FilterInput = Union[FilterExpr, Sequence[Union[FilterExpr, Mapping[str, Any]]], Mapping[str, Any], None]


def _normalize_unified_filters(filters: FilterInput) -> Optional[Dict[str, Any]]:
    if filters is None:
        return None
    if isinstance(filters, FilterExpr):
        return filters.to_root_wire()
    if isinstance(filters, Mapping):
        if "logicOperator" in filters and "conditions" in filters:
            return dict(filters)
        if "propertyApiName" in filters and "operator" in filters:
            return {"logicOperator": "AND", "conditions": [dict(filters)]}
        return dict(filters)
    items = list(filters)
    if not items:
        return None
    if all(isinstance(item, FilterExpr) for item in items):
        exprs = [item for item in items if isinstance(item, FilterExpr)]
        if len(exprs) == 1:
            return exprs[0].to_root_wire()
        return FilterExpr.and_(*exprs).to_root_wire()
    conditions: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, FilterExpr):
            conditions.append(item.to_wire())
        elif isinstance(item, Mapping):
            conditions.append(dict(item))
    return {"logicOperator": "AND", "conditions": conditions} if conditions else None


def _flatten_dashboard_filters(filters: FilterInput) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def walk_expr(expr: FilterExpr) -> None:
        if expr.is_group:
            for child in expr.conditions:
                walk_expr(child)
            return
        if expr.property_api_name and expr.operator:
            dto: Dict[str, Any] = {
                "field": expr.property_api_name,
                "operator": expr.operator,
            }
            if expr.has_value:
                dto["value"] = _to_wire_value(expr.value)
            out.append(dto)

    def walk_dict(node: Mapping[str, Any]) -> None:
        conds = node.get("conditions")
        if isinstance(conds, list):
            for child in conds:
                if isinstance(child, Mapping):
                    walk_dict(child)
            return
        field = node.get("field") or node.get("propertyApiName")
        op = node.get("operator")
        if field and op:
            dto: Dict[str, Any] = {"field": str(field), "operator": str(op)}
            if "value" in node and node["value"] is not None:
                dto["value"] = _to_wire_value(node["value"])
            out.append(dto)

    if filters is None:
        return out
    if isinstance(filters, FilterExpr):
        walk_expr(filters)
    elif isinstance(filters, Mapping):
        walk_dict(filters)
    else:
        for item in filters:
            if isinstance(item, FilterExpr):
                walk_expr(item)
            elif isinstance(item, Mapping):
                walk_dict(item)
    return out


def _to_dashboard_time_range(time_range: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not time_range:
        return None
    tr: Dict[str, Any] = {}
    field = time_range.get("field") or time_range.get("targetPropertyApiName")
    if field:
        tr["field"] = str(field)
    if time_range.get("start") is not None:
        tr["start"] = time_range["start"]
    if time_range.get("end") is not None:
        tr["end"] = time_range["end"]
    return tr or None


def _extract_metric_value(rows: List[Dict[str, Any]], alias: str, metric_api_name: str) -> Any:
    if not rows:
        return None
    first = rows[0]
    if alias and alias in first:
        return first[alias]
    if metric_api_name and metric_api_name in first:
        return first[metric_api_name]
    if "value" in first:
        return first["value"]
    return None


class MetricResult(_DictCompatModel):
    """Typed result returned by Ontology Metric evaluation (BASE / DERIVED / ad-hoc property aggregation)."""

    value: Any = None
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    masked_properties: Dict[str, str] = Field(default_factory=dict, alias="maskedProperties")
    warnings: List[str] = Field(default_factory=list)

    @property
    def float_value(self) -> Optional[float]:
        if self.value is None or isinstance(self.value, bool):
            return None
        try:
            f = float(self.value)
        except (TypeError, ValueError):
            return None
        if math.isnan(f) or math.isinf(f):
            return None
        return f

    @property
    def decimal_value(self) -> Optional[Decimal]:
        if self.value is None or isinstance(self.value, bool):
            return None
        if isinstance(self.value, Decimal):
            return None if (self.value.is_nan() or self.value.is_infinite()) else self.value
        if isinstance(self.value, int):
            return Decimal(self.value)
        if isinstance(self.value, float):
            if math.isnan(self.value) or math.isinf(self.value):
                return None
            return Decimal(str(self.value))
        try:
            dec = Decimal(str(self.value).strip())
        except (InvalidOperation, TypeError, ValueError):
            return None
        return None if (dec.is_nan() or dec.is_infinite()) else dec

    def decode_rows(self, row_model: Type[R]) -> List[R]:
        return [row_model.model_validate(row) for row in self.rows]


class MetricClient:
    """
    Evaluates governed Ontology Metrics:
    - ``BASE`` metrics & ad-hoc property aggregations via ``POST /api/v1/ontology/query``
    - ``DERIVED`` / ``COMPOSITE`` metrics via ``POST /api/v1/view-runtime/dashboard/query``
    """

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    def evaluate(
        self,
        object_name: str,
        metric_api_name: str,
        *,
        metric_type: Optional[str] = None,
        filters: FilterInput = None,
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        time_range: Optional[Mapping[str, Any]] = None,
        alias: Optional[str] = None,
        property_api_name: Optional[str] = None,
        operator: Optional[str] = None,
    ) -> MetricResult:
        eff_type = str(metric_type or "").strip().upper()
        if property_api_name is None and eff_type in ("DERIVED", "COMPOSITE"):
            return self.evaluate_derived(
                object_name,
                metric_api_name,
                filters=filters,
                group_by=group_by,
                time_range=time_range,
                alias=alias,
            )

        effective_alias = alias or metric_api_name
        if property_api_name is not None:
            agg = AggregateSpec(
                property_api_name=property_api_name,
                operator=(operator or "COUNT").strip().upper(),
                alias=effective_alias,
            )
        else:
            agg = AggregateSpec(
                metric_api_name=metric_api_name,
                operator=operator.strip().upper() if operator else None,
                alias=effective_alias,
            )

        agg_wire = [agg.to_wire()]
        body: Dict[str, Any] = {
            "objectName": object_name,
            "aggregations": agg_wire,
            "aggregates": agg_wire,
        }
        filter_wire = _normalize_unified_filters(filters)
        if filter_wire is not None:
            body["filters"] = filter_wire
        if group_by:
            gb_wire = []
            for item in group_by:
                if isinstance(item, str) and item.strip():
                    gb_wire.append({"propertyApiName": item.strip()})
                elif isinstance(item, Mapping):
                    gb_wire.append(dict(item))
            if gb_wire:
                body["groupBy"] = gb_wire
        if time_range:
            body["timeRange"] = dict(time_range)

        try:
            data = self._client._request_json("POST", "/api/v1/ontology/query", body)
        except LoambaseApiError as exc:
            err_text = f"{exc.message} {exc.code or ''} {exc.body or ''}"
            if property_api_name is None and _DERIVED_FALLBACK_RE.search(err_text):
                return self.evaluate_derived(
                    object_name,
                    metric_api_name,
                    filters=filters,
                    group_by=group_by,
                    time_range=time_range,
                    alias=alias,
                )
            raise

        data_dict = data if isinstance(data, dict) else {}
        raw_rows = data_dict.get("aggregations")
        if not isinstance(raw_rows, list) or len(raw_rows) == 0:
            raw_rows = data_dict.get("records")
        rows: List[Dict[str, Any]] = [dict(r) for r in raw_rows if isinstance(r, Mapping)] if isinstance(raw_rows, list) else []
        value = _extract_metric_value(rows, effective_alias, metric_api_name)
        masked = data_dict.get("maskedProperties")
        warnings = data_dict.get("warnings")
        return MetricResult(
            value=value,
            rows=rows,
            masked_properties=dict(masked) if isinstance(masked, Mapping) else {},
            warnings=[str(w) for w in warnings] if isinstance(warnings, list) else [],
        )

    def evaluate_base(
        self,
        object_name: str,
        metric_api_name: str,
        *,
        filters: FilterInput = None,
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        time_range: Optional[Mapping[str, Any]] = None,
        alias: Optional[str] = None,
    ) -> MetricResult:
        return self.evaluate(
            object_name,
            metric_api_name,
            metric_type="BASE",
            filters=filters,
            group_by=group_by,
            time_range=time_range,
            alias=alias,
        )

    def evaluate_derived(
        self,
        object_name: str,
        metric_api_name: str,
        *,
        filters: FilterInput = None,
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        time_range: Optional[Mapping[str, Any]] = None,
        alias: Optional[str] = None,
    ) -> MetricResult:
        effective_alias = alias or metric_api_name
        metric_query: Dict[str, Any] = {
            "objectName": object_name,
            "metricApiName": metric_api_name,
        }
        if group_by:
            gb_fields: List[str] = []
            for item in group_by:
                if isinstance(item, str) and item.strip():
                    gb_fields.append(item.strip())
                elif isinstance(item, Mapping):
                    prop = item.get("propertyApiName")
                    if prop:
                        gb_fields.append(str(prop))
            if gb_fields:
                metric_query["groupBy"] = gb_fields
        flat_filters = _flatten_dashboard_filters(filters)
        if flat_filters:
            metric_query["filters"] = flat_filters
        dash_tr = _to_dashboard_time_range(time_range)
        if dash_tr:
            metric_query["timeRange"] = dash_tr

        data = self._client._request_json(
            "POST",
            "/api/v1/view-runtime/dashboard/query",
            {"metricQueries": {"m": metric_query}},
        )
        data_dict = data if isinstance(data, dict) else {}
        errors = data_dict.get("errors")
        if isinstance(errors, Mapping) and len(errors) > 0:
            err_msg = errors.get("m") or "; ".join(str(v) for v in errors.values())
            raise LoambaseApiError(
                400,
                f"Derived metric evaluation failed: {err_msg}",
                body=data_dict,
                code="METRIC_EVALUATION_ERROR",
            )

        results_map = data_dict.get("results")
        bucket = results_map.get("m") if isinstance(results_map, Mapping) else {}
        if not isinstance(bucket, Mapping):
            bucket = {}
        raw_rows = bucket.get("rows")
        rows: List[Dict[str, Any]] = []
        if isinstance(raw_rows, list):
            for row in raw_rows:
                if isinstance(row, Mapping):
                    r = dict(row)
                    if effective_alias not in r and metric_api_name not in r and "value" in r:
                        r[effective_alias] = r["value"]
                    rows.append(r)

        value = _extract_metric_value(rows, effective_alias, metric_api_name)
        if value is None:
            value = bucket.get("value")
        return MetricResult(value=value, rows=rows)

    def evaluate_property(
        self,
        object_name: str,
        property_api_name: str,
        operator: str,
        *,
        filters: FilterInput = None,
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        time_range: Optional[Mapping[str, Any]] = None,
        alias: Optional[str] = None,
    ) -> MetricResult:
        op_upper = operator.strip().upper()
        effective_alias = alias or f"{op_upper.lower()}_{property_api_name}"
        return self.evaluate(
            object_name,
            effective_alias,
            property_api_name=property_api_name,
            operator=op_upper,
            filters=filters,
            group_by=group_by,
            time_range=time_range,
            alias=effective_alias,
        )


__all__ = ["MetricResult", "MetricClient"]
