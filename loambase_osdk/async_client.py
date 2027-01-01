from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import time
import uuid
from typing import (
    Any,
    AsyncIterator,
    Callable,
    ClassVar,
    Dict,
    Generic,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    overload,
    runtime_checkable,
)
from urllib.parse import quote, urlparse, urlunparse

import httpx
from pydantic import BaseModel, ValidationError

from loambase_osdk.actions import ActionResult, ActionStagePlanResult
from loambase_osdk.auth import ServicePrincipalTokenProvider, TokenProvider
from loambase_osdk.client import (
    _compile_where_to_filters,
    _is_success_code,
    _normalize_facets_payload,
    _parse_api_error,
    _serialize_payload,
)
from loambase_osdk.enterprise import (
    _FAILED_FUNCTION_STATUSES,
    _TERMINAL_FUNCTION_STATUSES,
    _normalize_decision_batch_body,
    _normalize_decision_batch_response,
    _normalize_decision_eval_body,
    _normalize_workflow_complete_payload,
    _normalize_workflow_complete_response,
    _normalize_workflow_instance,
    _normalize_workflow_start_payload,
    _normalize_workflow_task,
)
from loambase_osdk.errors import LoambaseApiError
from loambase_osdk.fields import SortSpec
from loambase_osdk.filters import FilterExpr
from loambase_osdk.geo import GeoPoint, GeoShape
from loambase_osdk.metrics import (
    _DERIVED_FALLBACK_RE,
    FilterInput,
    MetricResult,
    _extract_metric_value,
    _flatten_dashboard_filters,
    _normalize_unified_filters,
    _to_dashboard_time_range,
)
from loambase_osdk.models import (
    DecisionVerdict,
    FunctionRunResult,
    GeoQueryResult,
    TimeSeriesResult,
    UnitConversionResult,
    ValueTypeInfo,
)
from loambase_osdk.mutations import (
    AggregateSpec,
    BatchWriteItem,
    BatchWriteMode,
    BatchWriteResult,
    MutationResult,
    PageResult,
    serialize_create_payload,
    serialize_patch_payload,
)
from loambase_osdk.object_set import (
    ObjectSet,
    _bind_batch_result,
    _bind_client,
    _bind_mutation_result,
)
from loambase_osdk.resilience import (
    RETRYABLE_STATUS_CODES,
    ErrorContext,
    RequestContext,
    RequestHooks,
    ResponseContext,
    RetryConfig,
    SchemaVerificationResult,
    _decode_function_response,
    _extract_function_schemas,
    _extract_object_schemas,
    _header_get_ci,
    compute_retry_delay,
    compute_schema_fingerprint,
    is_retry_safe,
)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R", bound=BaseModel)
AC = TypeVar("AC", bound="AsyncLoambaseClient")
AS = TypeVar("AS", bound="AsyncObjectSet[Any]")
TASet = TypeVar("TASet", bound="AsyncObjectSet[Any]")


async def _invoke_hook(fn: Optional[Callable[[Any], Any]], ctx: Any) -> None:
    if fn is None:
        return
    res = fn(ctx)
    if inspect.isawaitable(res):
        await res


# ==================== Async Auth ====================


@runtime_checkable
class AsyncTokenProvider(Protocol):
    """Async bearer token supplier for ``AsyncLoambaseClient``."""

    async def get_token(self) -> str: ...


class AsyncPatTokenProvider:
    """Static async TokenProvider backed by a PAT or bearer JWT."""

    def __init__(self, token: str) -> None:
        cleaned = (token or "").strip()
        if not cleaned:
            raise ValueError("PAT token must not be empty")
        self._token = cleaned

    async def get_token(self) -> str:
        return self._token


class AsyncServicePrincipalTokenProvider:
    """
    Async OAuth2 ``client_credentials`` TokenProvider with ``asyncio.Lock``
    in-memory caching and automatic pre-expiry refresh.
    """

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str,
        *,
        scope: Optional[str] = None,
        tenant_id: str = "",
        refresh_skew_seconds: float = 30.0,
        timeout: float = 30.0,
        http_client: Optional[httpx.AsyncClient] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        cleaned_url = (token_url or "").strip()
        cleaned_id = (client_id or "").strip()
        cleaned_secret = (client_secret or "").strip()
        if not cleaned_url:
            raise ValueError("token_url must not be empty")
        if not cleaned_id:
            raise ValueError("client_id must not be empty")
        if not cleaned_secret:
            raise ValueError("client_secret must not be empty")
        if refresh_skew_seconds < 0:
            raise ValueError("refresh_skew_seconds must be >= 0")

        self.token_url = cleaned_url
        self.client_id = cleaned_id
        self.client_secret = cleaned_secret
        self.scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        self.tenant_id = (tenant_id or "").strip()
        self.refresh_skew_seconds = float(refresh_skew_seconds)
        self.timeout = float(timeout)
        self._http_client = http_client
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = asyncio.Lock()
        self._access_token: Optional[str] = None
        self._expires_at: float = 0.0

    def invalidate(self) -> None:
        """Clear any cached token so the next ``await get_token()`` refreshes immediately."""
        self._access_token = None
        self._expires_at = 0.0

    async def get_token(self) -> str:
        """Return a cached valid OAuth2 access token, or fetch a fresh one when absent/expiring."""
        async with self._lock:
            now = self._clock()
            if self._access_token is not None and now < self._expires_at:
                return self._access_token

            token, expires_in = await self._fetch_token()
            effective_ttl = max(0.0, expires_in - self.refresh_skew_seconds)
            self._access_token = token
            self._expires_at = now + effective_ttl
            return token

    async def _fetch_token(self) -> Tuple[str, float]:
        form: Dict[str, str] = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        if self.scope:
            form["scope"] = self.scope

        headers: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        if self.tenant_id:
            headers["X-Tenant-Id"] = self.tenant_id

        if self._http_client is not None:
            resp = await self._http_client.post(
                self.token_url,
                data=form,
                headers=headers,
                timeout=self.timeout,
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
                resp = await client.post(self.token_url, data=form, headers=headers)

        if resp.status_code < 200 or resp.status_code >= 300:
            raise ServicePrincipalTokenProvider._parse_error(resp)

        try:
            body: Any = resp.json()
        except Exception as exc:
            raise LoambaseApiError(
                resp.status_code,
                f"Failed to decode OAuth2 token response JSON: {exc}",
                body=resp.text,
                code="OAUTH_TOKEN_INVALID",
            ) from exc

        payload: Any = body
        if isinstance(body, dict) and "data" in body and isinstance(body["data"], dict):
            code = body.get("code")
            if code not in (None, 0, 200, "0", "200", "OK", "SUCCESS"):
                raise ServicePrincipalTokenProvider._parse_error(resp, parsed=body)
            payload = body["data"]

        if not isinstance(payload, dict):
            raise LoambaseApiError(
                resp.status_code,
                "OAuth2 token response must be a JSON object",
                body=body,
                code="OAUTH_TOKEN_INVALID",
            )

        raw_token = payload.get("access_token") or payload.get("accessToken")
        access_token = str(raw_token).strip() if raw_token is not None else ""
        if not access_token:
            raise LoambaseApiError(
                resp.status_code,
                "OAuth2 token response missing access_token",
                body=body,
                code="OAUTH_TOKEN_INVALID",
            )

        raw_expires = payload.get("expires_in")
        if raw_expires is None:
            raw_expires = payload.get("expiresIn")
        expires_in = 300.0
        if raw_expires is not None:
            try:
                parsed_ttl = float(raw_expires)
                if parsed_ttl > 0:
                    expires_in = parsed_ttl
            except (TypeError, ValueError):
                pass

        return access_token, expires_in


# ==================== Async Domain Sub-Clients ====================


class AsyncMetricClient:
    """Async governed Ontology Metrics client (BASE / DERIVED / ad-hoc property aggregations)."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    async def evaluate(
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
            return await self.evaluate_derived(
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
            data = await self._client._request_json("POST", "/api/v1/ontology/query", body)
        except LoambaseApiError as exc:
            err_text = f"{exc.message} {exc.code or ''} {exc.body or ''}"
            if property_api_name is None and _DERIVED_FALLBACK_RE.search(err_text):
                return await self.evaluate_derived(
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
        rows: List[Dict[str, Any]] = (
            [dict(r) for r in raw_rows if isinstance(r, Mapping)]
            if isinstance(raw_rows, list)
            else []
        )
        value = _extract_metric_value(rows, effective_alias, metric_api_name)
        masked = data_dict.get("maskedProperties")
        warnings = data_dict.get("warnings")
        return MetricResult(
            value=value,
            rows=rows,
            masked_properties=dict(masked) if isinstance(masked, Mapping) else {},
            warnings=[str(w) for w in warnings] if isinstance(warnings, list) else [],
        )

    async def evaluate_base(
        self,
        object_name: str,
        metric_api_name: str,
        *,
        filters: FilterInput = None,
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        time_range: Optional[Mapping[str, Any]] = None,
        alias: Optional[str] = None,
    ) -> MetricResult:
        return await self.evaluate(
            object_name,
            metric_api_name,
            metric_type="BASE",
            filters=filters,
            group_by=group_by,
            time_range=time_range,
            alias=alias,
        )

    async def evaluate_derived(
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

        data = await self._client._request_json(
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

    async def evaluate_property(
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
        return await self.evaluate(
            object_name,
            effective_alias,
            property_api_name=property_api_name,
            operator=op_upper,
            filters=filters,
            group_by=group_by,
            time_range=time_range,
            alias=effective_alias,
        )


class AsyncActionClient:
    """Async governed Ontology Action 2PC lifecycle & ActionPlan client."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    async def _invoke(
        self,
        object_name: str,
        action_name: str,
        verb: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
        force_dry_run: bool = False,
        is_validate: bool = False,
    ) -> ActionResult:
        idem = (idempotency_key or "").strip() or str(uuid.uuid4())
        body: Dict[str, Any] = {
            "input": serialize_create_payload(input),
            "idempotencyKey": idem,
        }
        if primary_key_value is not None:
            body["primaryKeyValue"] = str(primary_key_value)
        if primary_key_values is not None:
            body["primaryKeyValues"] = [str(pk) for pk in primary_key_values]
        if force_dry_run:
            body["dryRun"] = True
        if execution_mode is not None:
            body["executionMode"] = execution_mode
        if stage_id is not None:
            body["stageId"] = stage_id
        if parent_run_id is not None:
            body["parentRunId"] = parent_run_id
        if actor_id is not None:
            body["actorId"] = actor_id
        if actor_type is not None:
            body["actorType"] = actor_type
        if purpose is not None:
            body["purpose"] = purpose
        if scenario is not None:
            body["scenario"] = scenario
        if decision_id is not None:
            body["decisionId"] = decision_id
        if trace_id is not None:
            body["traceId"] = trace_id
        if risk_level is not None:
            body["riskLevel"] = risk_level

        path = (
            f"/api/v1/actions/objects/{quote(object_name, safe='')}"
            f"/actions/{quote(action_name, safe='')}/{verb}"
        )
        raw = await self._client._request_json(
            "POST",
            path,
            body,
            per_request_headers={"Idempotency-Key": idem},
        )
        return ActionResult.from_wire(raw, is_validate=is_validate)

    async def validate(
        self,
        object_name: str,
        action_name: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> ActionResult:
        return await self._invoke(
            object_name,
            action_name,
            "validate",
            input,
            primary_key_value=primary_key_value,
            primary_key_values=primary_key_values,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            stage_id=stage_id,
            parent_run_id=parent_run_id,
            actor_id=actor_id,
            actor_type=actor_type,
            purpose=purpose,
            scenario=scenario,
            decision_id=decision_id,
            trace_id=trace_id,
            risk_level=risk_level,
            is_validate=True,
        )

    async def dry_run(
        self,
        object_name: str,
        action_name: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> ActionResult:
        return await self._invoke(
            object_name,
            action_name,
            "dry-run",
            input,
            primary_key_value=primary_key_value,
            primary_key_values=primary_key_values,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            stage_id=stage_id,
            parent_run_id=parent_run_id,
            actor_id=actor_id,
            actor_type=actor_type,
            purpose=purpose,
            scenario=scenario,
            decision_id=decision_id,
            trace_id=trace_id,
            risk_level=risk_level,
            force_dry_run=True,
        )

    async def stage(
        self,
        object_name: str,
        action_name: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> ActionResult:
        return await self._invoke(
            object_name,
            action_name,
            "stage",
            input,
            primary_key_value=primary_key_value,
            primary_key_values=primary_key_values,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            stage_id=stage_id,
            parent_run_id=parent_run_id,
            actor_id=actor_id,
            actor_type=actor_type,
            purpose=purpose,
            scenario=scenario,
            decision_id=decision_id,
            trace_id=trace_id,
            risk_level=risk_level,
        )

    async def execute(
        self,
        object_name: str,
        action_name: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> ActionResult:
        return await self._invoke(
            object_name,
            action_name,
            "run",
            input,
            primary_key_value=primary_key_value,
            primary_key_values=primary_key_values,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            stage_id=stage_id,
            parent_run_id=parent_run_id,
            actor_id=actor_id,
            actor_type=actor_type,
            purpose=purpose,
            scenario=scenario,
            decision_id=decision_id,
            trace_id=trace_id,
            risk_level=risk_level,
        )

    async def run(
        self,
        object_name: str,
        action_name: str,
        input: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        primary_key_value: Optional[str] = None,
        primary_key_values: Optional[Sequence[str]] = None,
        idempotency_key: Optional[str] = None,
        execution_mode: Optional[str] = None,
        stage_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> ActionResult:
        return await self.execute(
            object_name,
            action_name,
            input,
            primary_key_value=primary_key_value,
            primary_key_values=primary_key_values,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            stage_id=stage_id,
            parent_run_id=parent_run_id,
            actor_id=actor_id,
            actor_type=actor_type,
            purpose=purpose,
            scenario=scenario,
            decision_id=decision_id,
            trace_id=trace_id,
            risk_level=risk_level,
        )

    async def commit(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}/commit"
        raw = await self._client._request_json("POST", path, {})
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    async def rollback(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}/rollback"
        raw = await self._client._request_json("POST", path, {})
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    async def get_run_status(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}"
        raw = await self._client._request_json("GET", path)
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    async def list_runs(
        self,
        *,
        object_name: Optional[str] = None,
        primary_key_value: Optional[str] = None,
        action_name: Optional[str] = None,
        stage_id: Optional[str] = None,
        decision_id: Optional[str] = None,
        status: Optional[str] = None,
        current: int = 1,
        size: int = 20,
    ) -> PageResult[Dict[str, Any]]:
        params: Dict[str, Any] = {"current": current, "size": size}
        if object_name is not None:
            params["objectName"] = object_name
        if primary_key_value is not None:
            params["primaryKeyValue"] = primary_key_value
        if action_name is not None:
            params["actionName"] = action_name
        if stage_id is not None:
            params["stageId"] = stage_id
        if decision_id is not None:
            params["decisionId"] = decision_id
        if status is not None:
            params["status"] = status
        raw = await self._client._request_json("GET", "/api/v1/actions/runs", params=params)
        data = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        records = [dict(r) for r in raw_records if isinstance(r, Mapping)] if isinstance(raw_records, list) else []
        return PageResult[Dict[str, Any]](
            records=records,
            total=int(data.get("total", len(records))),
            current=int(data.get("current", current)),
            size=int(data.get("size", size)),
        )

    async def stage_plan(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        plan_name: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        purpose: Optional[str] = None,
        scenario: Optional[str] = None,
        decision_id: Optional[str] = None,
        case_id: Optional[str] = None,
        shadow_only: Optional[bool] = None,
        risk_level: Optional[str] = None,
        impact_preview: Optional[Mapping[str, Any]] = None,
    ) -> ActionStagePlanResult:
        idem = (idempotency_key or "").strip() or str(uuid.uuid4())
        normalized_actions: List[Dict[str, Any]] = []
        for item in actions:
            entry: Dict[str, Any] = {}
            obj_name = item.get("objectName") or item.get("object_name")
            act_name = item.get("actionName") or item.get("action_name")
            if obj_name is not None:
                entry["objectName"] = str(obj_name)
            if act_name is not None:
                entry["actionName"] = str(act_name)
            pk = item.get("primaryKeyValue") if "primaryKeyValue" in item else item.get("primary_key_value")
            if pk is not None:
                entry["primaryKeyValue"] = str(pk)
            pks = item.get("primaryKeyValues") if "primaryKeyValues" in item else item.get("primary_key_values")
            if pks is not None:
                entry["primaryKeyValues"] = [str(v) for v in pks]
            if "input" in item and item["input"] is not None:
                entry["input"] = serialize_create_payload(item["input"])
            if item.get("purpose") is not None:
                entry["purpose"] = item["purpose"]
            rl = item.get("riskLevel") if "riskLevel" in item else item.get("risk_level")
            if rl is not None:
                entry["riskLevel"] = rl
            normalized_actions.append(entry)

        body: Dict[str, Any] = {
            "idempotencyKey": idem,
            "actions": normalized_actions,
        }
        if plan_name is not None:
            body["planName"] = plan_name
        if purpose is not None:
            body["purpose"] = purpose
        if scenario is not None:
            body["scenario"] = scenario
        if decision_id is not None:
            body["decisionId"] = decision_id
        if case_id is not None:
            body["caseId"] = case_id
        if shadow_only is not None:
            body["shadowOnly"] = shadow_only
        if risk_level is not None:
            body["riskLevel"] = risk_level
        if impact_preview is not None:
            body["impactPreview"] = dict(impact_preview)

        raw = await self._client._request_json(
            "POST",
            "/api/v1/actions/stage-plan",
            body,
            per_request_headers={"Idempotency-Key": idem},
        )
        return ActionStagePlanResult.from_wire(raw)

    async def commit_plan(self, stage_id: str) -> ActionStagePlanResult:
        path = f"/api/v1/actions/stage-plan/{quote(stage_id, safe='')}/commit"
        raw = await self._client._request_json("POST", path, {})
        return ActionStagePlanResult.from_wire(raw, fallback_stage_id=stage_id)

    async def rollback_plan(self, stage_id: str, reason: Optional[str] = None) -> ActionStagePlanResult:
        path = f"/api/v1/actions/stage-plan/{quote(stage_id, safe='')}/rollback"
        params = {"reason": reason} if reason is not None else None
        raw = await self._client._request_json("POST", path, {}, params=params)
        return ActionStagePlanResult.from_wire(raw, fallback_stage_id=stage_id)


class AsyncFunctionClient:
    """Async governed Hosted Ontology Function execution & run polling client."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    @overload
    async def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    async def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    async def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        return await self._client.execute_function(api_name, payload, response_model=response_model)

    @overload
    async def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    async def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    async def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        return await self._client.execute_function_on_object(
            object_name, primary_key, api_name, payload, response_model=response_model
        )

    execute_on_object = execute_object_function

    async def execute_async(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        return await self._client.execute_function_async(api_name, payload)

    async def execute_object_function_async(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        return await self._client.execute_function_on_object_async(
            object_name, primary_key, api_name, payload
        )

    execute_on_object_async = execute_object_function_async

    async def get_run(self, run_id: str) -> FunctionRunResult:
        return await self._client.get_function_run(run_id)

    async def wait_for_run(
        self,
        run_id: str,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.3,
        *,
        raise_on_failure: bool = False,
    ) -> FunctionRunResult:
        """Asynchronously poll ``GET /api/v1/ontology/functions/runs/{run_id}`` until terminal status."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        interval = max(0.01, float(poll_interval_s))
        while True:
            run = await self.get_run(run_id)
            status_upper = (run.status or "").strip().upper()
            if status_upper in _TERMINAL_FUNCTION_STATUSES:
                if raise_on_failure and status_upper in _FAILED_FUNCTION_STATUSES:
                    raise LoambaseApiError(
                        500,
                        run.error_message or f"Function run {run_id} finished with status {status_upper}",
                        body=run.model_dump(by_alias=True),
                        code=status_upper,
                    )
                return run
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LoambaseApiError(
                    504,
                    f"Function run {run_id} timed out after {timeout_s}s (last status: {run.status})",
                    body=run.model_dump(by_alias=True),
                    code="POLL_TIMEOUT",
                )
            await asyncio.sleep(min(interval, remaining))

    async def simulate(
        self,
        api_name: str,
        params: Union[BaseModel, Dict[str, Any], None] = None,
        binding_config: Optional[Dict[str, str]] = None,
        field_binding_config: Optional[Dict[str, str]] = None,
        evaluate_counterfactual_dmn: bool = True,
        decision_model_api_name: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await self._client.simulate_function(
            api_name,
            params=params,
            binding_config=binding_config,
            field_binding_config=field_binding_config,
            evaluate_counterfactual_dmn=evaluate_counterfactual_dmn,
            decision_model_api_name=decision_model_api_name,
            as_of=as_of,
        )


class AsyncDecisionClient:
    """Async DMN Decision Model evaluation client."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    async def evaluate(
        self,
        model_api_name: str,
        body: Union[BaseModel, Mapping[str, Any], None] = None,
        *,
        object_id: Optional[str] = None,
        source_object: Optional[Mapping[str, Any]] = None,
        evidence_overrides: Optional[Mapping[str, Any]] = None,
        parameters: Optional[Mapping[str, Any]] = None,
        thresholds: Optional[Mapping[str, Any]] = None,
        dimensions: Optional[Mapping[str, Any]] = None,
        input: Optional[Mapping[str, Any]] = None,
        version: Optional[int] = None,
        use_draft: Optional[bool] = None,
    ) -> DecisionVerdict:
        path = f"/api/v1/ontology/decision-models/{quote(model_api_name, safe='')}:evaluate"
        payload = _normalize_decision_eval_body(
            body,
            object_id=object_id,
            source_object=source_object,
            evidence_overrides=evidence_overrides,
            parameters=parameters,
            thresholds=thresholds,
            dimensions=dimensions,
            input=input,
            version=version,
            use_draft=use_draft,
        )
        raw = await self._client._request_json("POST", path, payload)
        return DecisionVerdict.model_validate(dict(raw) if isinstance(raw, Mapping) else {})

    async def evaluate_batch(
        self,
        model_api_name: str,
        body: Union[BaseModel, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        path = f"/api/v1/ontology/decision-models/{quote(model_api_name, safe='')}:evaluate-batch"
        raw = await self._client._request_json("POST", path, _normalize_decision_batch_body(body))
        return _normalize_decision_batch_response(raw)


class AsyncWorkflowClient:
    """Async governed Workflow orchestration & human-task client."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    async def start(
        self,
        workflow_name: Union[str, Mapping[str, Any]] = "",
        input: Union[BaseModel, Mapping[str, Any], None] = None,
        *,
        definition_id: Optional[str] = None,
        business_key: Optional[str] = None,
        context: Union[BaseModel, Mapping[str, Any], None] = None,
        version: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = _normalize_workflow_start_payload(
            workflow_name,
            input,
            definition_id=definition_id,
            business_key=business_key,
            context=context,
            version=version,
            timeout_seconds=timeout_seconds,
        )
        raw = await self._client._request_json("POST", "/api/v1/workflows/instances", payload)
        return _normalize_workflow_instance(raw)

    async def get_instance(self, instance_id: str) -> Dict[str, Any]:
        path = f"/api/v1/workflows/instances/{quote(instance_id, safe='')}"
        raw = await self._client._request_json("GET", path)
        return _normalize_workflow_instance(raw, fallback_instance_id=instance_id)

    async def list_tasks(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        params = {str(k): v for k, v in (filters or {}).items() if v is not None}
        raw = await self._client._request_json("GET", "/api/v1/workflows/tasks", params=params or None)
        if isinstance(raw, list):
            return [_normalize_workflow_task(item) for item in raw if isinstance(item, Mapping)]
        if isinstance(raw, Mapping) and isinstance(raw.get("records"), list):
            return [_normalize_workflow_task(item) for item in raw["records"] if isinstance(item, Mapping)]
        return []

    async def complete_task(
        self,
        task_id: str,
        output: Union[BaseModel, Mapping[str, Any], None] = None,
        *,
        outcome: Optional[str] = None,
        variables: Union[BaseModel, Mapping[str, Any], None] = None,
    ) -> Dict[str, Any]:
        path = f"/api/v1/workflows/tasks/{quote(task_id, safe='')}/complete"
        wire_payload, eff_outcome = _normalize_workflow_complete_payload(
            output,
            outcome=outcome,
            variables=variables,
        )
        raw = await self._client._request_json("POST", path, wire_payload)
        return _normalize_workflow_complete_response(task_id, raw, outcome=eff_outcome)


class AsyncMediaClient:
    """Async Ontology-bound Media Asset client."""

    def __init__(self, client: AsyncLoambaseClient) -> None:
        self._client = client

    async def list(
        self,
        object_name: str,
        primary_key: str,
        property_api_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}/media"
        )
        params = {"propertyApiName": property_api_name} if property_api_name else None
        raw = await self._client._request_json("GET", path, params=params)
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, Mapping)]
        return []

    async def get_stream_url(self, asset_id: str) -> Dict[str, Any]:
        path = f"/api/v1/media/{quote(asset_id, safe='')}/stream-url"
        raw = await self._client._request_json("GET", path)
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def prepare_upload(
        self,
        object_name: str,
        object_pk: str,
        property_api_name: str,
        file_name: str,
        mime_type: str,
        size_bytes: int,
        *,
        content_sha256: Optional[str] = None,
        caption: Optional[str] = None,
        source_channel: str = "SDK_PYTHON",
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "objectName": object_name,
            "objectPk": str(object_pk),
            "propertyApiName": property_api_name,
            "fileName": file_name,
            "mimeType": mime_type,
            "sizeBytes": int(size_bytes),
            "sourceChannel": source_channel,
        }
        if content_sha256 is not None:
            body["contentSha256"] = content_sha256
        if caption is not None:
            body["caption"] = caption
        raw = await self._client._request_json("POST", "/api/v1/media/upload:prepare", body)
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def commit_upload(
        self,
        asset_id: str,
        object_name: str,
        object_pk: str,
        property_api_name: str,
        *,
        caption: Optional[str] = None,
        source_channel: str = "SDK_PYTHON",
        sync_index: Optional[bool] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "objectName": object_name,
            "objectPk": str(object_pk),
            "propertyApiName": property_api_name,
            "sourceChannel": source_channel,
        }
        if caption is not None:
            body["caption"] = caption
        if sync_index is not None:
            body["syncIndex"] = sync_index
        path = f"/api/v1/media/{quote(asset_id, safe='')}:commit"
        raw = await self._client._request_json("POST", path, body)
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def upload(
        self,
        object_name: str,
        object_pk: str,
        property_api_name: str,
        file_name: str,
        content: bytes,
        mime_type: str,
        *,
        caption: Optional[str] = None,
        source_channel: str = "SDK_PYTHON",
        sync_index: Optional[bool] = None,
    ) -> Dict[str, Any]:
        sha256 = hashlib.sha256(content).hexdigest()
        prep = await self.prepare_upload(
            object_name,
            object_pk,
            property_api_name,
            file_name,
            mime_type,
            len(content),
            content_sha256=sha256,
            caption=caption,
            source_channel=source_channel,
        )
        if prep.get("deduplicated") is True:
            return prep

        upload_url = prep.get("uploadUrl")
        asset_id = prep.get("assetId")
        if not upload_url or not asset_id:
            raise LoambaseApiError(
                500,
                "Media prepare_upload response missing uploadUrl or assetId",
                body=prep,
                code="MEDIA_UPLOAD_INVALID",
            )

        resolved_url = str(upload_url)
        if resolved_url.startswith("/"):
            resolved_url = f"{self._client.base_url}{resolved_url}"

        put_headers: Dict[str, str] = {}
        req_headers = prep.get("requiredHeaders")
        if isinstance(req_headers, Mapping):
            put_headers.update({str(k): str(v) for k, v in req_headers.items()})
        if not any(k.lower() == "content-type" for k in put_headers):
            put_headers["Content-Type"] = mime_type

        active_client = self._client._external_client or self._client._owned_client
        own_client = active_client is None
        http_client = active_client or httpx.AsyncClient(timeout=self._client.timeout, trust_env=False)
        try:
            try:
                resp = await http_client.put(resolved_url, content=content, headers=put_headers)
            except httpx.HTTPError:
                parsed = urlparse(resolved_url)
                if parsed.hostname == "minio" and self._client._external_client is None:
                    port = parsed.port or 9000
                    rewritten = urlunparse(parsed._replace(netloc=f"127.0.0.1:{port}"))
                    fallback_headers = dict(put_headers)
                    fallback_headers["Host"] = parsed.netloc
                    resp = await http_client.put(rewritten, content=content, headers=fallback_headers)
                else:
                    raise
            if resp.status_code < 200 or resp.status_code >= 300:
                raise LoambaseApiError(
                    resp.status_code,
                    f"Direct media PUT upload failed: {resp.text[:400]}",
                    body=resp.text,
                    code="MEDIA_UPLOAD_FAILED",
                )
        finally:
            if own_client:
                await http_client.aclose()

        return await self.commit_upload(
            str(asset_id),
            object_name,
            object_pk,
            property_api_name,
            caption=caption,
            source_channel=source_channel,
            sync_index=sync_index,
        )

    async def unbind(self, object_name: str, primary_key: str, binding_id: str) -> None:
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}/media/{quote(binding_id, safe='')}"
        )
        await self._client._request_json("DELETE", path)


class AsyncPermissionsClient:
    """Async RBAC & resource permission client with ``asyncio.Lock`` TTL caching."""

    _ADMIN_ROLES = frozenset({"ADMIN", "WS_ADMIN", "PLATFORM_ADMIN", "*"})

    def __init__(
        self,
        client: AsyncLoambaseClient,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._client = client
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at: float = 0.0

    async def get_my_permissions(
        self,
        force: bool = False,
        ttl_seconds: float = 60.0,
    ) -> Dict[str, Any]:
        async with self._lock:
            now = self._clock()
            if not force and self._cached is not None and (now - self._cached_at) < ttl_seconds:
                return self._cached
            raw = await self._client._request_json("GET", "/api/v1/access-control/my-permissions")
            data = raw if isinstance(raw, Mapping) else {}
            perms = data.get("permissions")
            roles = data.get("globalRoles")
            normalized: Dict[str, Any] = {
                "workspaceId": data.get("workspaceId"),
                "permissions": dict(perms) if isinstance(perms, Mapping) else {},
                "globalRoles": [str(r) for r in roles] if isinstance(roles, list) else [],
            }
            self._cached = normalized
            self._cached_at = self._clock()
            return normalized

    async def can(self, resource_type: str, resource_key: str, permission: str) -> bool:
        perms_doc = await self.get_my_permissions()
        global_roles = perms_doc.get("globalRoles") or []
        if any(str(role).upper() in self._ADMIN_ROLES for role in global_roles):
            return True

        permissions = perms_doc.get("permissions") or {}
        bucket = permissions.get(resource_type)
        if bucket is None:
            bucket = permissions.get(resource_type.upper())
        if not isinstance(bucket, Mapping):
            return False

        grants = bucket.get(resource_key)
        if grants is None:
            grants = bucket.get("*")
        if not isinstance(grants, list):
            return False

        target = permission.upper()
        return any(str(g) == "*" or str(g).upper() == target for g in grants)

    def invalidate(self) -> None:
        self._cached = None
        self._cached_at = 0.0


class AsyncTimeSeriesAccessor:
    """Async typed accessor for a platform Time-Series Property (TSP)."""

    def __init__(self, client: AsyncLoambaseClient, object_name: str, property_api_name: str) -> None:
        self._client = client
        self._object_name = object_name
        self._property_api_name = property_api_name

    @property
    def object_name(self) -> str:
        return self._object_name

    @property
    def property_api_name(self) -> str:
        return self._property_api_name

    async def points(
        self,
        primary_keys: Optional[Sequence[str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        include_extra_columns: bool = True,
        max_points: int = 10_000,
    ) -> TimeSeriesResult:
        return await self._client.query_timeseries(
            object_name=self._object_name,
            property_api_name=self._property_api_name,
            primary_keys=primary_keys,
            start_time=start_time,
            end_time=end_time,
            filters=filters,
            include_extra_columns=include_extra_columns,
            max_points=max_points,
        )


class AsyncGeoAccessor(Generic[T]):
    """Async typed accessor for GEOPOINT / GEOSHAPE properties."""

    def __init__(
        self,
        client: AsyncLoambaseClient,
        object_name: str,
        property_api_name: str,
        model_cls: Optional[Type[T]] = None,
    ) -> None:
        self._client = client
        self._object_name = object_name
        self._property_api_name = property_api_name
        self._model_cls = model_cls

    def _validate_result(self, raw_result: GeoQueryResult[Dict[str, Any]]) -> GeoQueryResult[T]:
        if self._model_cls is None:
            return raw_result  # type: ignore[return-value]
        raw_dict = raw_result.model_dump(by_alias=True, exclude_unset=True)
        model_cls: Any = self._model_cls
        if "records" in raw_result.model_fields_set:
            if hasattr(model_cls, "model_validate"):
                return GeoQueryResult[self._model_cls].model_validate(raw_dict)  # type: ignore[valid-type]
            return raw_result  # type: ignore[return-value]
        extra_items = raw_result.model_extra.get("items") if raw_result.model_extra else None
        if isinstance(extra_items, list) and hasattr(model_cls, "model_validate"):
            validated_records: List[Any] = []
            all_matched = True
            for item in extra_items:
                props = (
                    item.properties
                    if hasattr(item, "properties") and isinstance(item.properties, dict)
                    else item.get("properties")
                    if isinstance(item, dict)
                    else None
                )
                if isinstance(props, dict):
                    try:
                        validated_records.append(model_cls.model_validate(props))
                    except ValidationError:
                        all_matched = False
                        break
                else:
                    all_matched = False
                    break
            if all_matched and validated_records:
                raw_dict["records"] = validated_records
        return GeoQueryResult[self._model_cls].model_validate(raw_dict)  # type: ignore[valid-type]

    async def in_bbox(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = await self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="BBOX",
            bbox=[min_lon, min_lat, max_lon, max_lat],
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    async def within_distance(
        self,
        lat: float,
        lon: float,
        radius_meters: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = await self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="WITHIN_DISTANCE",
            center_lat=lat,
            center_lon=lon,
            radius_meters=radius_meters,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    async def contains_point(
        self,
        lat: float,
        lon: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = await self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="CONTAINS_POINT",
            point_lat=lat,
            point_lon=lon,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    async def intersects(
        self,
        geometry: Union[Dict[str, Any], GeoShape, GeoPoint],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        geom_dict = geometry.model_dump() if isinstance(geometry, BaseModel) else dict(geometry)
        res = await self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="INTERSECTS",
            geometry=geom_dict,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)


# ==================== Async ObjectSet ====================


class AsyncObjectSet(Generic[T]):
    """
    Native asyncio chainable, strongly-typed Ontology ObjectSet builder.

    Mirrors ``ObjectSet[T]`` with ``async``/``await`` I/O and ``async for`` lazy pagination.
    """

    def __init__(
        self,
        client: AsyncLoambaseClient,
        object_name: str,
        model_cls: Type[T],
        where: Optional[Dict[str, Any]] = None,
        select: Optional[List[str]] = None,
        filters: Optional[Sequence[FilterExpr]] = None,
        sorts: Optional[Sequence[Dict[str, str]]] = None,
        *,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        primary_key_value: Optional[str] = None,
        primary_key_field: Optional[str] = None,
    ) -> None:
        self._client = client
        self._object_name = object_name
        self._model_cls = model_cls
        self._where: Dict[str, Any] = dict(where or {})
        self._select: Optional[List[str]] = list(select) if select else None
        self._filters: List[FilterExpr] = list(filters or [])
        self._sorts: List[Dict[str, str]] = [dict(s) for s in (sorts or [])]
        self._limit: Optional[int] = limit
        self._offset: Optional[int] = offset
        self._primary_key_value: Optional[str] = primary_key_value
        inferred_pk = getattr(model_cls, "PRIMARY_KEY", None)
        self._primary_key_field: Optional[str] = (
            primary_key_field
            if primary_key_field is not None and primary_key_field != ""
            else (str(inferred_pk) if inferred_pk else None)
        )
        self._empty_short_circuit: bool = False

    @property
    def object_name(self) -> str:
        return self._object_name

    @property
    def primary_key_field(self) -> Optional[str]:
        return self._primary_key_field

    def _clone(
        self: AS,
        *,
        where: Optional[Dict[str, Any]] = None,
        select: Optional[List[str]] = None,
        replace_select: bool = False,
        filters: Optional[List[FilterExpr]] = None,
        sorts: Optional[List[Dict[str, str]]] = None,
        limit: Optional[int] = None,
        replace_limit: bool = False,
        offset: Optional[int] = None,
        replace_offset: bool = False,
        primary_key_value: Optional[str] = None,
        replace_pk: bool = False,
    ) -> AS:
        cloned = type(self)(
            self._client,
            self._object_name,
            self._model_cls,
            where=self._where if where is None else where,
            select=select if replace_select else self._select,
            filters=self._filters if filters is None else filters,
            sorts=self._sorts if sorts is None else sorts,
            limit=limit if replace_limit else self._limit,
            offset=offset if replace_offset else self._offset,
            primary_key_value=primary_key_value if replace_pk else self._primary_key_value,
            primary_key_field=self._primary_key_field,
        )
        cloned._empty_short_circuit = self._empty_short_circuit
        return cloned

    def where(self: AS, **filters: Any) -> AS:
        merged = dict(self._where)
        for k, v in filters.items():
            if v is not None:
                merged[k] = v
        return self._clone(where=merged)

    def filter(self: AS, expr: FilterExpr) -> AS:
        return self._clone(filters=[*self._filters, expr])

    def order_by(self: AS, field: Union[str, SortSpec], direction: str = "ASC") -> AS:
        if isinstance(field, SortSpec):
            sort_wire = field.to_wire()
        else:
            dir_upper = direction.strip().upper()
            if dir_upper not in ("ASC", "DESC"):
                raise ValueError(f"Sort direction must be 'ASC' or 'DESC', got {direction!r}")
            sort_wire = {"propertyApiName": field, "direction": dir_upper}
        return self._clone(sorts=[*self._sorts, sort_wire])

    def select(self: AS, *properties: str) -> AS:
        return self._clone(select=list(properties), replace_select=True)

    def limit(self: AS, n: int) -> AS:
        if n < 0:
            raise ValueError(f"limit must be >= 0, got {n}")
        return self._clone(limit=int(n), replace_limit=True)

    def offset(self: AS, n: int) -> AS:
        if n < 0:
            raise ValueError(f"offset must be >= 0, got {n}")
        return self._clone(offset=int(n), replace_offset=True)

    def primary_key(self: AS, pk: str) -> AS:
        return self._clone(primary_key_value=str(pk), replace_pk=True)

    def _combined_filter_expr(self) -> Optional[FilterExpr]:
        if len(self._filters) == 1:
            return self._filters[0]
        if len(self._filters) > 1:
            return FilterExpr.and_(*self._filters)
        return None

    def _build_query_body(
        self,
        *,
        page_spec: Optional[Dict[str, Any]] = None,
        primary_key_override: Optional[str] = None,
        use_projection: bool = True,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"objectName": self._object_name}
        effective_pk = primary_key_override if primary_key_override is not None else self._primary_key_value
        if effective_pk is not None:
            body["primaryKeyValue"] = str(effective_pk)

        combined = self._combined_filter_expr()
        if combined is not None:
            if self._where:
                where_compiled = _compile_where_to_filters(self._where)
                where_conds = (
                    list(where_compiled["conditions"])
                    if str(where_compiled.get("logicOperator") or "").upper() == "AND"
                    and isinstance(where_compiled.get("conditions"), list)
                    else [where_compiled]
                )
                combined_wire = combined.to_wire()
                if combined.is_group and combined.logic_operator == "AND":
                    body["filters"] = {
                        "logicOperator": "AND",
                        "conditions": [*where_conds, *combined_wire["conditions"]],
                    }
                else:
                    body["filters"] = {
                        "logicOperator": "AND",
                        "conditions": [*where_conds, combined_wire],
                    }
            else:
                body["filters"] = combined.to_root_wire()
        elif self._where:
            body["filters"] = _compile_where_to_filters(self._where)

        if self._sorts:
            body["sorts"] = [dict(s) for s in self._sorts]
        if self._select:
            body["projection"] = {"propertyApiNames": list(self._select)}
        if page_spec is not None:
            body["page"] = page_spec
        return body

    def _hydrate(self, row: Any) -> T:
        obj = self._model_cls.model_validate(row)
        return _bind_client(obj, self._client)

    async def fetch(self, page: Optional[int] = None, page_size: Optional[int] = None) -> List[T]:
        if self._empty_short_circuit:
            return []
        resolved_size = page_size if page_size is not None else (self._limit if self._limit is not None else 100)
        if page is not None:
            resolved_page = page
        elif self._offset is not None and resolved_size > 0:
            resolved_page = (self._offset // resolved_size) + 1
        else:
            resolved_page = 1

        rows = await self._client.query_object(
            self._object_name,
            select=self._select,
            where=self._where or None,
            page=resolved_page,
            page_size=resolved_size,
            filters=self._combined_filter_expr(),
            sorts=self._sorts or None,
            primary_key_value=self._primary_key_value,
        )
        return [self._hydrate(r) for r in rows]

    async def fetch_page(
        self,
        page: Optional[int] = None,
        page_size: Optional[int] = None,
    ) -> PageResult[T]:
        resolved_size = page_size if page_size is not None else (self._limit if self._limit is not None else 20)
        if page is not None:
            resolved_page = page
        elif self._offset is not None and resolved_size > 0:
            resolved_page = (self._offset // resolved_size) + 1
        else:
            resolved_page = 1

        if self._empty_short_circuit:
            return PageResult[T](
                records=[],
                total=0,
                current=resolved_page,
                size=resolved_size,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )

        body = self._build_query_body(page_spec={"current": resolved_page, "size": resolved_size})
        raw = await self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        if raw_records is None:
            raw_records = data.get("items")
        record_list = list(raw_records) if isinstance(raw_records, list) else []
        validated = [self._hydrate(r) for r in record_list]
        meta = ObjectSet._parse_page_meta(data, len(validated), resolved_page, resolved_size)
        return PageResult[T](
            records=validated,
            total=meta.total,
            current=meta.current,
            size=meta.size,
            has_exact_total=meta.has_exact_total,
            has_more=meta.has_more,
            next_cursor=meta.next_cursor,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    async def iter_records(self, page_size: int = 200) -> AsyncIterator[T]:
        """Lazily iterate over matching records page-by-page using ``async for``."""
        if page_size <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if self._empty_short_circuit:
            return
        current_page = (self._offset // page_size) + 1 if (self._offset is not None and self._offset > 0) else 1
        yielded = 0
        while True:
            if self._limit is not None:
                remaining = self._limit - yielded
                if remaining <= 0:
                    return
                req_size = min(page_size, remaining)
            else:
                req_size = page_size

            page_res = await self.fetch_page(page=current_page, page_size=req_size)
            if not page_res.records:
                return
            for record in page_res.records:
                yield record
                yielded += 1
                if self._limit is not None and yielded >= self._limit:
                    return
            if page_res.has_more is False or len(page_res.records) < req_size:
                return
            if page_res.has_exact_total and page_res.total is not None:
                if page_res.size > 0 and (page_res.current * page_res.size) >= page_res.total:
                    return
            current_page += 1

    async def get(self, pk: str) -> Optional[T]:
        if self._empty_short_circuit:
            return None
        page = await self.primary_key(str(pk)).fetch_page(page=1, page_size=1)
        return page.records[0] if page.records else None

    async def first(self) -> Optional[T]:
        if self._empty_short_circuit:
            return None
        page = await self.limit(1).fetch_page(page=1, page_size=1)
        return page.records[0] if page.records else None

    async def count(self) -> int:
        if self._empty_short_circuit:
            return 0
        body = self._build_query_body(page_spec={"current": 1, "size": 1, "countTotal": True})
        raw = await self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        records = data.get("records")
        rec_len = len(records) if isinstance(records, list) else 0
        meta = ObjectSet._parse_page_meta(data, rec_len, 1, 1)
        return meta.total if meta.total is not None else rec_len

    @overload
    async def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: Type[R],
    ) -> PageResult[R]: ...

    @overload
    async def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: None = None,
    ) -> PageResult[Dict[str, Any]]: ...

    async def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: Optional[Type[R]] = None,
    ) -> PageResult[Any]:
        agg_wire = [
            spec.to_wire() if isinstance(spec, AggregateSpec) else dict(spec)
            for spec in aggregates
        ]
        if not agg_wire:
            raise ValueError("aggregates must not be empty")
        if self._empty_short_circuit:
            return PageResult(
                records=[],
                total=0,
                current=1,
                size=20,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )

        body = self._build_query_body()
        body["aggregations"] = agg_wire
        body["aggregates"] = agg_wire
        if group_by:
            gb_wire = []
            for item in group_by:
                if isinstance(item, str) and item.strip():
                    gb_wire.append({"propertyApiName": item.strip()})
                elif isinstance(item, Mapping):
                    gb_wire.append(dict(item))
            if gb_wire:
                body["groupBy"] = gb_wire

        raw = await self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_rows = data.get("aggregations")
        if not isinstance(raw_rows, list) or len(raw_rows) == 0:
            raw_rows = data.get("records")
        row_dicts = [dict(r) for r in raw_rows if isinstance(r, Mapping)] if isinstance(raw_rows, list) else []
        parsed_rows: List[Any] = (
            [row_model.model_validate(r) for r in row_dicts] if row_model is not None else row_dicts
        )
        meta = ObjectSet._parse_page_meta(
            data, len(parsed_rows), 1, len(parsed_rows) or 20
        )
        return PageResult(
            records=parsed_rows,
            total=meta.total,
            current=meta.current,
            size=meta.size,
            has_exact_total=meta.has_exact_total,
            has_more=meta.has_more,
            next_cursor=meta.next_cursor,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    @overload
    async def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: Type[R],
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[R]: ...

    @overload
    async def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: None = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[Dict[str, Any]]: ...

    async def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: Optional[Type[R]] = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[Any]:
        if not (link_name or "").strip():
            raise ValueError("link_name must not be empty")
        if self._empty_short_circuit:
            return PageResult(
                records=[],
                total=0,
                current=1,
                size=limit or 0,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )
        join_spec: Dict[str, Any] = {
            "linkName": link_name,
            "alias": link_name,
            "projection": {"all": True},
        }
        if target_filter is not None:
            join_spec["filters"] = target_filter.to_root_wire()
        if limit is not None or offset is not None:
            j_size = limit if limit is not None else 20
            j_current = (offset // j_size) + 1 if (offset is not None and j_size > 0) else 1
            join_spec["page"] = {"current": j_current, "size": j_size}

        body = self._build_query_body(
            primary_key_override=str(primary_key) if primary_key is not None else None
        )
        body["joins"] = [join_spec]

        raw = await self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        joined_dicts: List[Dict[str, Any]] = []
        if isinstance(raw_records, list):
            for rec in raw_records:
                if not isinstance(rec, Mapping):
                    continue
                joined = rec.get(link_name)
                if isinstance(joined, list):
                    for item in joined:
                        if isinstance(item, Mapping):
                            joined_dicts.append(dict(item))
                elif isinstance(joined, Mapping):
                    joined_dicts.append(dict(joined))

        parsed: List[Any] = (
            [_bind_client(target_model.model_validate(item), self._client) for item in joined_dicts]
            if target_model is not None
            else joined_dicts
        )
        meta = ObjectSet._parse_page_meta(data, len(parsed), 1, limit or len(parsed))
        return PageResult(
            records=parsed,
            total=len(parsed),
            current=1,
            size=limit if limit is not None else len(parsed),
            has_exact_total=True,
            has_more=False,
            next_cursor=None,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    @overload
    async def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: Type[TASet],
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> TASet: ...

    @overload
    async def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: None = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> AsyncObjectSet[R]: ...

    async def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: Optional[Type[TASet]] = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> Any:
        set_factory: Any = target_set_cls or AsyncObjectSet
        if self._empty_short_circuit:
            empty_set = set_factory(
                self._client,
                target_object_name,
                target_model,
                primary_key_field=target_pk_field,
            )
            empty_set._empty_short_circuit = True
            return empty_set

        trav = await self.traverse(
            link_name,
            target_filter=target_filter,
            limit=limit,
        )
        seen: set[str] = set()
        target_pks: List[str] = []
        for item in trav.records:
            if not isinstance(item, Mapping):
                continue
            pk_val = item.get(target_pk_field)
            if pk_val is not None:
                pk_str = str(pk_val)
                if pk_str not in seen:
                    seen.add(pk_str)
                    target_pks.append(pk_str)

        if not target_pks:
            empty_set = set_factory(
                self._client,
                target_object_name,
                target_model,
                primary_key_field=target_pk_field,
            )
            empty_set._empty_short_circuit = True
            return empty_set

        return set_factory(
            self._client,
            target_object_name,
            target_model,
            filters=[FilterExpr.in_(target_pk_field, target_pks)],
            primary_key_field=target_pk_field,
        )

    def _resolve_pk_from_payload(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        serialized: Dict[str, Any],
        explicit_pk: Optional[str] = None,
    ) -> Optional[str]:
        if explicit_pk is not None and str(explicit_pk) != "":
            return str(explicit_pk)
        if self._primary_key_field:
            if self._primary_key_field in serialized and serialized[self._primary_key_field] is not None:
                return str(serialized[self._primary_key_field])
            if isinstance(payload, BaseModel) and hasattr(payload, self._primary_key_field):
                val = getattr(payload, self._primary_key_field)
                if val is not None:
                    return str(val)
        return None

    async def create(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        *,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        props = serialize_create_payload(payload)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = await self._client._request_json(
            "POST",
            path,
            {
                "objectName": self._object_name,
                "propertiesByPropertyApiName": props,
            },
            per_request_headers=headers,
        )
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    async def update(
        self,
        primary_key: str,
        patch: Union[BaseModel, Mapping[str, Any]],
        *,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        updates = serialize_patch_payload(patch)
        pk_str = str(primary_key)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/{quote(pk_str, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = await self._client._request_json(
            "PUT",
            path,
            {
                "objectName": self._object_name,
                "primaryKeyValue": pk_str,
                "updatesByPropertyApiName": updates,
            },
            per_request_headers=headers,
        )
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    async def upsert(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        *,
        primary_key: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        props = serialize_create_payload(payload)
        resolved_pk = self._resolve_pk_from_payload(payload, props, explicit_pk=primary_key)
        body: Dict[str, Any] = {
            "objectName": self._object_name,
            "propertiesByPropertyApiName": props,
        }
        if resolved_pk is not None:
            body["primaryKeyValue"] = resolved_pk
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/upsert"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = await self._client._request_json("POST", path, body, per_request_headers=headers)
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    async def delete(
        self,
        primary_key: str,
        *,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        pk_str = str(primary_key)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/{quote(pk_str, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        body: Optional[Dict[str, Any]] = None
        if hard_delete is not None:
            body = {
                "objectName": self._object_name,
                "primaryKeyValue": pk_str,
                "hardDelete": bool(hard_delete),
            }
        raw = await self._client._request_json("DELETE", path, body, per_request_headers=headers)
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    async def batch_write(
        self,
        mode: BatchWriteMode,
        items: Sequence[Union[BatchWriteItem, Mapping[str, Any]]],
        *,
        atomic: bool = True,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        mode_upper = str(mode).strip().upper()
        if mode_upper not in ("CREATE", "UPSERT", "UPDATE", "DELETE"):
            raise ValueError(f"Unsupported batch_write mode: {mode!r}")

        wire_items: List[Dict[str, Any]] = []
        for raw_item in items:
            item = raw_item if isinstance(raw_item, BatchWriteItem) else BatchWriteItem.model_validate(raw_item)
            wire_item: Dict[str, Any] = {}
            pk_val = item.primary_key_value
            if item.properties is not None:
                if mode_upper == "UPDATE":
                    props = serialize_patch_payload(item.properties)
                else:
                    props = serialize_create_payload(item.properties)
                if mode_upper == "UPSERT" and pk_val is None:
                    pk_val = self._resolve_pk_from_payload(item.properties, props)
                wire_item["propertiesByPropertyApiName"] = props
            if pk_val is not None:
                wire_item["primaryKeyValue"] = str(pk_val)
            wire_items.append(wire_item)

        body: Dict[str, Any] = {
            "objectName": self._object_name,
            "mode": mode_upper,
            "atomic": bool(atomic),
            "items": wire_items,
        }
        if hard_delete is not None:
            body["hardDelete"] = bool(hard_delete)

        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}:batch-write"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = await self._client._request_json("POST", path, body, per_request_headers=headers)
        return _bind_batch_result(
            BatchWriteResult[T].from_wire(
                self._object_name,
                raw,
                self._model_cls,
                default_mode=mode_upper,
                default_atomic=atomic,
            ),
            self._client,
        )

    async def batch_create(
        self,
        items: Sequence[Union[BaseModel, Dict[str, Any], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [
            item if isinstance(item, BatchWriteItem) else BatchWriteItem(properties=item)
            for item in items
        ]
        return await self.batch_write("CREATE", normalized, atomic=atomic, idempotency_key=idempotency_key)

    async def batch_upsert(
        self,
        items: Sequence[Union[BaseModel, Dict[str, Any], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [
            item if isinstance(item, BatchWriteItem) else BatchWriteItem(properties=item)
            for item in items
        ]
        return await self.batch_write("UPSERT", normalized, atomic=atomic, idempotency_key=idempotency_key)

    async def batch_update(
        self,
        items: Sequence[Union[Tuple[str, Union[BaseModel, Dict[str, Any]]], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized: List[BatchWriteItem] = []
        for item in items:
            if isinstance(item, BatchWriteItem):
                normalized.append(item)
            else:
                pk, patch = item
                normalized.append(BatchWriteItem(primary_key_value=str(pk), properties=patch))
        return await self.batch_write("UPDATE", normalized, atomic=atomic, idempotency_key=idempotency_key)

    async def batch_delete(
        self,
        primary_keys: Sequence[str],
        *,
        atomic: bool = True,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [BatchWriteItem(primary_key_value=str(pk)) for pk in primary_keys]
        return await self.batch_write(
            "DELETE",
            normalized,
            atomic=atomic,
            hard_delete=hard_delete,
            idempotency_key=idempotency_key,
        )

    async def link(
        self,
        source_primary_key: str,
        link_name: str,
        target_primary_key: str,
    ) -> MutationResult[Dict[str, Any]]:
        path = (
            f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
            f"/{quote(str(source_primary_key), safe='')}"
            f"/links/{quote(link_name, safe='')}"
        )
        raw = await self._client._request_json(
            "POST",
            path,
            {"targetPrimaryKey": str(target_primary_key)},
        )
        return MutationResult[Dict[str, Any]].from_wire(self._object_name, raw)

    async def unlink(
        self,
        source_primary_key: str,
        link_name: str,
        target_primary_key: str,
    ) -> MutationResult[Dict[str, Any]]:
        path = (
            f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
            f"/{quote(str(source_primary_key), safe='')}"
            f"/links/{quote(link_name, safe='')}"
        )
        raw = await self._client._request_json(
            "DELETE",
            path,
            {"targetPrimaryKey": str(target_primary_key)},
        )
        return MutationResult[Dict[str, Any]].from_wire(self._object_name, raw)

    def timeseries(self, property_api_name: str) -> AsyncTimeSeriesAccessor:
        return AsyncTimeSeriesAccessor(self._client, self._object_name, property_api_name)

    def geo(self, property_api_name: str) -> AsyncGeoAccessor[T]:
        return AsyncGeoAccessor(self._client, self._object_name, property_api_name, model_cls=self._model_cls)


# ==================== AsyncLoambaseClient ====================


class AsyncLoambaseClient:
    """
    Native ``asyncio`` governed Python runtime client for LoamBase Foundry,
    backed by ``httpx.AsyncClient`` with safe retries, observability hooks,
    W3C ``traceparent`` propagation, and full Tier 1 + Tier 2 parity.
    """

    _DEFAULT_WORKSPACE_ID: ClassVar[str] = ""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        tenant_id: str = "tenant-1",
        workspace_id: str = "",
        timeout: float = 60.0,
        http_client: Optional[httpx.AsyncClient] = None,
        analytics_url: Optional[str] = None,
        analytics_token: Optional[str] = None,
        *,
        token_provider: Optional[Union[AsyncTokenProvider, TokenProvider]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        retry_config: Optional[RetryConfig] = None,
        hooks: Optional[RequestHooks] = None,
        traceparent_provider: Optional[Callable[[], Optional[str]]] = None,
        trace_id_provider: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        if token_provider is not None:
            self._token_provider: Optional[Union[AsyncTokenProvider, TokenProvider]] = token_provider
        elif token is not None and token.strip():
            self._token_provider = AsyncPatTokenProvider(token)
        else:
            self._token_provider = None
        self.tenant_id = tenant_id
        self.workspace_id = workspace_id
        self.timeout = timeout
        self._external_client = http_client
        self._owned_client: Optional[httpx.AsyncClient] = None
        self._analytics_url = analytics_url
        self._analytics_token = analytics_token
        self.extra_headers: Dict[str, str] = dict(extra_headers or {})
        self._retry_config: RetryConfig = retry_config if retry_config is not None else RetryConfig()
        self._hooks: Optional[RequestHooks] = hooks
        self._traceparent_provider = traceparent_provider
        self._trace_id_provider = trace_id_provider

        self._actions = AsyncActionClient(self)
        self._metrics = AsyncMetricClient(self)
        self._decision = AsyncDecisionClient(self)
        self._workflow = AsyncWorkflowClient(self)
        self._media = AsyncMediaClient(self)
        self._permissions = AsyncPermissionsClient(self)
        self.functions: Any = AsyncFunctionClient(self)

    @classmethod
    def from_env(
        cls: Type[AC],
        *,
        env: Optional[Mapping[str, str]] = None,
        **overrides: Any,
    ) -> AC:
        """Construct an async client from ``LOAMBASE_*`` environment variables."""
        environ: Mapping[str, str] = env if env is not None else os.environ
        kw = dict(overrides)

        base_url = kw.pop("base_url", None)
        if not base_url:
            base_url = (environ.get("LOAMBASE_BASE_URL") or "").strip()
        if not base_url:
            raise ValueError(
                "LOAMBASE_BASE_URL environment variable (or base_url override) is required"
            )

        if "workspace_id" in kw and kw["workspace_id"] is not None:
            workspace_id = str(kw.pop("workspace_id"))
        else:
            kw.pop("workspace_id", None)
            env_ws = (environ.get("LOAMBASE_WORKSPACE_ID") or "").strip()
            workspace_id = env_ws if env_ws else cls._DEFAULT_WORKSPACE_ID

        if "tenant_id" in kw and kw["tenant_id"] is not None:
            tenant_id = str(kw.pop("tenant_id"))
        else:
            kw.pop("tenant_id", None)
            tenant_id = (environ.get("LOAMBASE_TENANT_ID") or "").strip() or "tenant-1"

        token = kw.pop("token", None)
        token_provider = kw.pop("token_provider", None)
        if token_provider is None and token is None:
            client_id = (environ.get("LOAMBASE_CLIENT_ID") or "").strip()
            client_secret = (environ.get("LOAMBASE_CLIENT_SECRET") or "").strip()
            if client_id and client_secret:
                token_url = (environ.get("LOAMBASE_TOKEN_URL") or "").strip() or (
                    f"{str(base_url).rstrip('/')}/api/v1/iam/oauth/token"
                )
                scope = (
                    (environ.get("LOAMBASE_OAUTH_SCOPE") or "").strip()
                    or (environ.get("LOAMBASE_SCOPE") or "").strip()
                    or None
                )
                token_provider = AsyncServicePrincipalTokenProvider(
                    token_url=token_url,
                    client_id=client_id,
                    client_secret=client_secret,
                    scope=scope,
                    tenant_id=tenant_id,
                    http_client=kw.get("http_client"),
                )
            else:
                env_tok = (environ.get("LOAMBASE_TOKEN") or "").strip()
                if env_tok:
                    token = env_tok

        if "analytics_url" not in kw:
            ana_url = (environ.get("FOUNDRY_ANALYTICS_ENGINE_BASE_URL") or "").strip()
            if ana_url:
                kw["analytics_url"] = ana_url
        if "analytics_token" not in kw:
            ana_tok = (environ.get("FOUNDRY_ANALYTICS_ENGINE_INTERNAL_TOKEN") or "").strip()
            if ana_tok:
                kw["analytics_token"] = ana_tok

        return cls(
            base_url=str(base_url),
            token=token,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            token_provider=token_provider,
            **kw,
        )

    async def aclose(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def __aenter__(self: AC) -> AC:
        if self._external_client is None and self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    @property
    def actions(self) -> AsyncActionClient:
        return self._actions

    @property
    def metrics(self) -> AsyncMetricClient:
        return self._metrics

    @property
    def decision(self) -> AsyncDecisionClient:
        return self._decision

    @property
    def workflow(self) -> AsyncWorkflowClient:
        return self._workflow

    @property
    def media(self) -> AsyncMediaClient:
        return self._media

    @property
    def permissions(self) -> AsyncPermissionsClient:
        return self._permissions

    def object_set(
        self,
        object_name: str,
        model_cls: Type[R],
        *,
        primary_key_field: Optional[str] = None,
    ) -> AsyncObjectSet[R]:
        return AsyncObjectSet(self, object_name, model_cls, primary_key_field=primary_key_field)

    async def _headers(self, per_request_headers: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        tok: Optional[str] = None
        if self._token_provider is not None:
            maybe_tok = self._token_provider.get_token()
            tok = await maybe_tok if inspect.isawaitable(maybe_tok) else maybe_tok
        elif self.token:
            tok = self.token
        if tok:
            cleaned_tok = tok.strip()
            if cleaned_tok:
                hdrs["Authorization"] = (
                    cleaned_tok if cleaned_tok.lower().startswith("bearer ") else f"Bearer {cleaned_tok}"
                )
        if self.tenant_id:
            hdrs["X-Tenant-Id"] = self.tenant_id
        if self.workspace_id:
            hdrs["X-Workspace-Id"] = self.workspace_id
        if self.extra_headers:
            hdrs.update(self.extra_headers)
        if per_request_headers:
            hdrs.update({str(k): str(v) for k, v in per_request_headers.items()})

        if self._traceparent_provider is not None and _header_get_ci(hdrs, "traceparent") is None:
            tp = self._traceparent_provider()
            if tp and str(tp).strip():
                hdrs["traceparent"] = str(tp).strip()
        if self._trace_id_provider is not None and _header_get_ci(hdrs, "X-Trace-Id") is None:
            tid = self._trace_id_provider()
            if tid and str(tid).strip():
                hdrs["X-Trace-Id"] = str(tid).strip()
        return hdrs

    async def _send_once(
        self,
        method: str,
        url: str,
        req_kwargs: Dict[str, Any],
    ) -> httpx.Response:
        active_client = self._external_client or self._owned_client
        if active_client is not None:
            return await active_client.request(method, url, timeout=self.timeout, **req_kwargs)
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
            return await client.request(method, url, **req_kwargs)

    async def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        params: Optional[Mapping[str, Any]] = None,
        per_request_headers: Optional[Mapping[str, str]] = None,
    ) -> Any:
        normalized_path = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{normalized_path}"
        headers = await self._headers(per_request_headers=per_request_headers)
        req_kwargs: Dict[str, Any] = {"headers": headers}
        if payload is not None:
            req_kwargs["json"] = payload
        if params is not None:
            req_kwargs["params"] = dict(params)

        retry_cfg = self._retry_config
        can_retry = retry_cfg.max_retries > 0 and is_retry_safe(method, normalized_path, headers)
        max_retries = retry_cfg.max_retries if can_retry else 0
        hooks = self._hooks
        req_trace_id = _header_get_ci(headers, "X-Trace-Id")
        req_traceparent = _header_get_ci(headers, "traceparent")

        for attempt in range(max_retries + 1):
            if hooks and hooks.on_request is not None:
                await _invoke_hook(
                    hooks.on_request,
                    RequestContext(
                        method=method,
                        url=url,
                        path=normalized_path,
                        headers=dict(headers),
                        attempt=attempt,
                        trace_id=req_trace_id,
                        traceparent=req_traceparent,
                    ),
                )

            t0 = time.monotonic()
            try:
                resp = await self._send_once(method, url, req_kwargs)
            except httpx.TransportError as exc:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                will_retry = attempt < max_retries
                if hooks and hooks.on_error is not None:
                    await _invoke_hook(
                        hooks.on_error,
                        ErrorContext(
                            method=method,
                            url=url,
                            path=normalized_path,
                            error=exc,
                            elapsed_ms=elapsed_ms,
                            attempt=attempt,
                            will_retry=will_retry,
                            status_code=None,
                            trace_id=req_trace_id,
                            traceparent=req_traceparent,
                        ),
                    )
                if will_retry:
                    await asyncio.sleep(compute_retry_delay(attempt, retry_cfg))
                    continue
                raise

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            resp_trace_id = resp.headers.get("X-Trace-Id") or resp.headers.get("x-trace-id") or req_trace_id

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                err = _parse_api_error(resp)
                if hooks and hooks.on_error is not None:
                    await _invoke_hook(
                        hooks.on_error,
                        ErrorContext(
                            method=method,
                            url=url,
                            path=normalized_path,
                            error=err,
                            elapsed_ms=elapsed_ms,
                            attempt=attempt,
                            will_retry=True,
                            status_code=resp.status_code,
                            trace_id=err.trace_id or resp_trace_id,
                            traceparent=req_traceparent,
                        ),
                    )
                delay = compute_retry_delay(
                    attempt,
                    retry_cfg,
                    retry_after_header=resp.headers.get("Retry-After"),
                )
                await asyncio.sleep(delay)
                continue

            if resp.status_code < 200 or resp.status_code >= 300:
                err = _parse_api_error(resp)
                if hooks and hooks.on_error is not None:
                    await _invoke_hook(
                        hooks.on_error,
                        ErrorContext(
                            method=method,
                            url=url,
                            path=normalized_path,
                            error=err,
                            elapsed_ms=elapsed_ms,
                            attempt=attempt,
                            will_retry=False,
                            status_code=resp.status_code,
                            trace_id=err.trace_id or resp_trace_id,
                            traceparent=req_traceparent,
                        ),
                    )
                raise err

            if not resp.content or not resp.content.strip():
                if hooks and hooks.on_response is not None:
                    await _invoke_hook(
                        hooks.on_response,
                        ResponseContext(
                            method=method,
                            url=url,
                            path=normalized_path,
                            status_code=resp.status_code,
                            elapsed_ms=elapsed_ms,
                            attempt=attempt,
                            trace_id=resp_trace_id,
                            traceparent=req_traceparent,
                            headers=dict(resp.headers),
                        ),
                    )
                return None

            body = resp.json()
            if isinstance(body, dict) and "code" in body:
                if not _is_success_code(body.get("code")):
                    err = _parse_api_error(resp, parsed=body)
                    if hooks and hooks.on_error is not None:
                        await _invoke_hook(
                            hooks.on_error,
                            ErrorContext(
                                method=method,
                                url=url,
                                path=normalized_path,
                                error=err,
                                elapsed_ms=elapsed_ms,
                                attempt=attempt,
                                will_retry=False,
                                status_code=resp.status_code,
                                trace_id=err.trace_id or resp_trace_id,
                                traceparent=req_traceparent,
                            ),
                        )
                    raise err
                result = body["data"] if "data" in body else body
            elif (
                isinstance(body, dict)
                and "data" in body
                and "records" not in body
                and "results" not in body
                and "series" not in body
            ):
                result = body["data"]
            else:
                result = body

            if hooks and hooks.on_response is not None:
                await _invoke_hook(
                    hooks.on_response,
                    ResponseContext(
                        method=method,
                        url=url,
                        path=normalized_path,
                        status_code=resp.status_code,
                        elapsed_ms=elapsed_ms,
                        attempt=attempt,
                        trace_id=resp_trace_id,
                        traceparent=req_traceparent,
                        headers=dict(resp.headers),
                    ),
                )
            return result

        raise RuntimeError("Unreachable retry loop termination")

    async def verify_schema(
        self,
        expected_fingerprint: str,
        *,
        include_functions: bool = True,
        raise_on_mismatch: bool = False,
    ) -> SchemaVerificationResult:
        """Compare a local SDK schema fingerprint against the live server schema."""
        expected = (expected_fingerprint or "").strip().lower()

        object_types: Optional[List[Dict[str, Any]]] = None
        functions: List[Dict[str, Any]] = []

        # 1. Prefer unified SDK schema endpoint (`GET /api/v1/ontology/sdk/schema`)
        try:
            sdk_schema = await self._request_json("GET", "/api/v1/ontology/sdk/schema")
            if isinstance(sdk_schema, Mapping) and (
                isinstance(sdk_schema.get("objectTypes"), list)
                or isinstance(sdk_schema.get("objects"), list)
            ):
                object_types = _extract_object_schemas(sdk_schema)
                functions = _extract_function_schemas(sdk_schema) if include_functions else []
        except LoambaseApiError as exc:
            if exc.status_code not in (404, 405, 501):
                raise

        # 2. Fallback for older backends/mocks without `/api/v1/ontology/sdk/schema`
        if object_types is None:
            raw_objects = await self._request_json(
                "GET",
                "/api/v1/ontology/object-types/schemas",
                params={"includeComputed": "true", "includeActions": "true"},
            )
            object_types = _extract_object_schemas(raw_objects)

            if include_functions:
                if isinstance(raw_objects, Mapping) and isinstance(raw_objects.get("functions"), list):
                    functions = _extract_function_schemas(raw_objects)
                else:
                    try:
                        raw_fns = await self._request_json(
                            "GET",
                            "/api/v1/ontology/functions",
                            params={"current": 1, "size": 200},
                        )
                        functions = _extract_function_schemas(raw_fns)
                    except LoambaseApiError as exc:
                        if exc.status_code not in (404, 405):
                            raise

        actual = compute_schema_fingerprint({"objectTypes": object_types, "functions": functions})
        matched = bool(expected) and actual.lower() == expected
        msg = (
            f"Schema fingerprint verified ({actual})."
            if matched
            else (
                f"Schema drift detected: expected '{expected}', server returned '{actual}'. "
                "Re-run `osdk generate --lang python` to synchronize."
            )
        )
        result = SchemaVerificationResult(
            matched=matched,
            expected_fingerprint=expected,
            actual_fingerprint=actual,
            object_count=len(object_types),
            function_count=len(functions),
            message=msg,
        )
        if raise_on_mismatch and not matched:
            raise LoambaseApiError(409, msg, code="SCHEMA_DRIFT")
        return result

    async def query_object(
        self,
        object_name: str,
        select: Optional[Sequence[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Union[FilterExpr, Dict[str, Any]]] = None,
        sorts: Optional[Sequence[Dict[str, str]]] = None,
        primary_key_value: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        body: Dict[str, Any] = {
            "objectName": object_name,
            "page": {"current": page, "size": page_size},
        }
        if primary_key_value is not None:
            body["primaryKeyValue"] = str(primary_key_value)
        if select:
            body["projection"] = {"propertyApiNames": list(select)}
        if filters is not None:
            if where:
                where_compiled = _compile_where_to_filters(where)
                where_conds = (
                    list(where_compiled["conditions"])
                    if str(where_compiled.get("logicOperator") or "").upper() == "AND"
                    and isinstance(where_compiled.get("conditions"), list)
                    else [where_compiled]
                )
                if isinstance(filters, FilterExpr):
                    filters_wire = filters.to_wire()
                    if filters.is_group and filters.logic_operator == "AND":
                        body["filters"] = {
                            "logicOperator": "AND",
                            "conditions": [*where_conds, *filters_wire["conditions"]],
                        }
                    else:
                        body["filters"] = {
                            "logicOperator": "AND",
                            "conditions": [*where_conds, filters_wire],
                        }
                else:
                    if (
                        isinstance(filters, dict)
                        and str(filters.get("logicOperator") or "").upper() == "AND"
                        and isinstance(filters.get("conditions"), list)
                    ):
                        body["filters"] = {
                            "logicOperator": "AND",
                            "conditions": [*where_conds, *filters["conditions"]],
                        }
                    else:
                        body["filters"] = {
                            "logicOperator": "AND",
                            "conditions": [*where_conds, dict(filters)],
                        }
            elif isinstance(filters, FilterExpr):
                body["filters"] = filters.to_root_wire()
            else:
                body["filters"] = dict(filters)
        elif where:
            body["filters"] = _compile_where_to_filters(where)
        if sorts:
            body["sorts"] = [dict(s) for s in sorts]
        data = await self._request_json("POST", "/api/v1/ontology/query", body)
        if isinstance(data, dict):
            return list(data.get("records") or data.get("items") or [])
        return list(data or [])

    async def batch_query(
        self,
        queries: Mapping[str, Mapping[str, Any]],
        fail_fast: bool = False,
    ) -> Dict[str, Any]:
        raw = await self._request_json(
            "POST",
            "/api/v1/ontology/query:batch",
            {
                "queries": {str(k): dict(v) for k, v in queries.items()},
                "failFast": bool(fail_fast),
            },
        )
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def facets(
        self,
        object_name: str,
        body: Mapping[str, Any],
    ) -> Dict[str, Any]:
        payload = _normalize_facets_payload(object_name, body)
        raw = await self._request_json("POST", "/api/v1/ontology/query:facets", payload)
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def explain(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        raw = await self._request_json("POST", "/api/v1/ontology/query/explain", dict(spec))
        return dict(raw) if isinstance(raw, Mapping) else {}

    async def query_timeseries(
        self,
        object_name: str,
        property_api_name: str,
        primary_keys: Optional[Sequence[str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        include_extra_columns: bool = True,
        max_points: int = 10_000,
    ) -> TimeSeriesResult:
        req: Dict[str, Any] = {
            "includeExtraColumns": include_extra_columns,
            "maxPoints": max_points,
        }
        if primary_keys:
            req["primaryKeys"] = list(primary_keys)
        if start_time:
            req["startTime"] = start_time
        if end_time:
            req["endTime"] = end_time
        if filters:
            req["filters"] = dict(filters)
        path = f"/api/v1/ontology/objects/{quote(object_name, safe='')}/timeseries/{quote(property_api_name, safe='')}:query"
        raw = await self._request_json("POST", path, req)
        return TimeSeriesResult.model_validate(raw if isinstance(raw, dict) else {})

    async def query_geo(
        self,
        object_name: str,
        property_api_name: str,
        operation: str,
        bbox: Optional[Sequence[float]] = None,
        center_lat: Optional[float] = None,
        center_lon: Optional[float] = None,
        radius_meters: Optional[float] = None,
        point_lat: Optional[float] = None,
        point_lon: Optional[float] = None,
        geometry: Optional[Dict[str, Any]] = None,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[Dict[str, Any]]:
        req: Dict[str, Any] = {"operation": operation, "limit": limit}
        if bbox is not None:
            req["bbox"] = list(bbox)
        if center_lat is not None:
            req["centerLat"] = center_lat
        if center_lon is not None:
            req["centerLon"] = center_lon
        if radius_meters is not None:
            req["radiusMeters"] = radius_meters
        if point_lat is not None:
            req["pointLat"] = point_lat
        if point_lon is not None:
            req["pointLon"] = point_lon
        if geometry is not None:
            req["geometry"] = dict(geometry)
        if filters:
            req["filters"] = dict(filters)
        path = f"/api/v1/ontology/objects/{quote(object_name, safe='')}/geo/{quote(property_api_name, safe='')}:query"
        raw = await self._request_json("POST", path, req)
        return GeoQueryResult[Dict[str, Any]].model_validate(raw if isinstance(raw, dict) else {})

    async def list_value_types(self) -> List[ValueTypeInfo]:
        raw = await self._request_json("GET", "/api/v1/ontology/value-types")
        if isinstance(raw, Mapping) and isinstance(raw.get("records"), list):
            items = raw["records"]
        elif isinstance(raw, list):
            items = raw
        else:
            items = []
        return [ValueTypeInfo.model_validate(item) for item in items if isinstance(item, Mapping)]

    async def convert_unit(self, from_value_type: str, to_value_type: str, value: float) -> UnitConversionResult:
        raw = await self._request_json(
            "POST",
            "/api/v1/ontology/value-types:convert-unit",
            {"fromValueType": from_value_type, "toValueType": to_value_type, "value": value},
        )
        return UnitConversionResult.model_validate(raw if isinstance(raw, dict) else {})

    async def execute_operator(
        self,
        operator_id: str,
        params: Optional[Dict[str, Any]] = None,
        evaluate_counterfactual_dmn: bool = True,
        decision_model_api_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "operatorId": operator_id,
            "params": dict(params or {}),
            "evaluateCounterfactualDmn": evaluate_counterfactual_dmn,
        }
        if decision_model_api_name:
            body["decisionModelApiName"] = decision_model_api_name
        return await self._request_json("POST", "/api/v1/reasoning/simulations/operator", body)

    @overload
    async def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    async def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    async def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        path = f"/api/v1/functions/{quote(api_name, safe='')}/execute"
        raw = await self._request_json("POST", path, _serialize_payload(payload))
        return _decode_function_response(raw, response_model=response_model)

    @overload
    async def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    async def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    async def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}"
            f"/functions/{quote(api_name, safe='')}:execute"
        )
        raw = await self._request_json("POST", path, _serialize_payload(payload))
        return _decode_function_response(raw, response_model=response_model)

    execute_object_function = execute_function_on_object

    async def execute_function_on_object_async(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}"
            f"/functions/{quote(api_name, safe='')}:execute-async"
        )
        raw = await self._request_json("POST", path, _serialize_payload(payload))
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    async def execute_function_async(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        path = f"/api/v1/functions/{quote(api_name, safe='')}:execute-async"
        raw = await self._request_json("POST", path, _serialize_payload(payload))
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    async def get_function_run(self, run_id: str) -> FunctionRunResult:
        path = f"/api/v1/ontology/functions/runs/{quote(run_id, safe='')}"
        raw = await self._request_json("GET", path)
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    async def wait_for_function_run(
        self,
        run_id: str,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.3,
        *,
        raise_on_failure: bool = False,
    ) -> FunctionRunResult:
        """Asynchronously poll an async function run until it reaches a terminal status."""
        return await AsyncFunctionClient(self).wait_for_run(
            run_id,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            raise_on_failure=raise_on_failure,
        )

    async def simulate_function(
        self,
        api_name: str,
        params: Union[BaseModel, Dict[str, Any], None] = None,
        binding_config: Optional[Dict[str, str]] = None,
        field_binding_config: Optional[Dict[str, str]] = None,
        evaluate_counterfactual_dmn: bool = True,
        decision_model_api_name: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "params": _serialize_payload(params),
            "evaluateCounterfactualDmn": evaluate_counterfactual_dmn,
        }
        if binding_config:
            body["bindingConfig"] = dict(binding_config)
        if field_binding_config:
            body["fieldBindingConfig"] = dict(field_binding_config)
        if decision_model_api_name:
            body["decisionModelApiName"] = decision_model_api_name
        if as_of:
            body["asOf"] = as_of
        path = f"/api/v1/functions/{quote(api_name, safe='')}:simulate"
        return await self._request_json("POST", path, body)


__all__ = [
    "AsyncTokenProvider",
    "AsyncPatTokenProvider",
    "AsyncServicePrincipalTokenProvider",
    "AsyncFunctionClient",
    "AsyncMetricClient",
    "AsyncActionClient",
    "AsyncDecisionClient",
    "AsyncWorkflowClient",
    "AsyncMediaClient",
    "AsyncPermissionsClient",
    "AsyncTimeSeriesAccessor",
    "AsyncGeoAccessor",
    "AsyncObjectSet",
    "AsyncLoambaseClient",
]
