from __future__ import annotations

import gzip
import io
import json
import os
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Type,
    TypeVar,
    Union,
    overload,
)
from urllib.parse import quote, urlparse, urlunparse

import httpx
from pydantic import BaseModel

from loambase_osdk.actions import ActionClient
from loambase_osdk.auth import PatTokenProvider, ServicePrincipalTokenProvider, TokenProvider
from loambase_osdk.enterprise import (
    DecisionClient,
    FunctionClient,
    MediaClient,
    PermissionsClient,
    WorkflowClient,
)
from loambase_osdk.errors import LoambaseApiError
from loambase_osdk.filters import FilterExpr
from loambase_osdk.metrics import MetricClient
from loambase_osdk.models import (
    FunctionRunResult,
    GeoQueryResult,
    TimeSeriesResult,
    UnitConversionResult,
    ValueTypeInfo,
)
from loambase_osdk.mutations import serialize_create_payload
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

if TYPE_CHECKING:
    from loambase_osdk.object_set import ObjectSet

R = TypeVar("R", bound=BaseModel)
C = TypeVar("C", bound="LoambaseClient")

_SUCCESS_CODES = frozenset({"", "0", "200", "201", "202", "OK", "SUCCESS"})


def _serialize_payload(payload: Union[BaseModel, Dict[str, Any], None]) -> Dict[str, Any]:
    return serialize_create_payload(payload)


def _is_success_code(code: Any) -> bool:
    if code is None:
        return True
    if isinstance(code, bool):
        return False
    if isinstance(code, int):
        return code in (0, 200, 201, 202)
    return str(code).strip().upper() in _SUCCESS_CODES


def _compile_where_to_filters(where: Mapping[str, Any]) -> Dict[str, Any]:
    """Compile a convenience ``where`` mapping into a canonical ``QuerySpec.filters`` tree."""
    if "logicOperator" in where and "conditions" in where:
        return dict(where)
    if "propertyApiName" in where and "operator" in where:
        return {"logicOperator": "AND", "conditions": [dict(where)]}
    return {
        "logicOperator": "AND",
        "conditions": [FilterExpr.eq(str(k), v).to_wire() for k, v in where.items()],
    }


def _normalize_facets_payload(object_name: str, body: Mapping[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"objectName": object_name, **dict(body)}
    raw_facets = payload.get("facets")
    if isinstance(raw_facets, list):
        payload["facets"] = [
            {"propertyApiName": f} if isinstance(f, str) else f
            for f in raw_facets
        ]
    elif isinstance(payload.get("fields"), list):
        payload["facets"] = [
            {"propertyApiName": f} if isinstance(f, str) else f
            for f in payload.pop("fields")
        ]
    return payload


def _parse_api_error(resp: httpx.Response, parsed: Any = None) -> LoambaseApiError:
    trace_id = resp.headers.get("X-Trace-Id") or resp.headers.get("x-trace-id")
    if parsed is None:
        try:
            parsed = resp.json()
        except Exception:
            parsed = None
    if isinstance(parsed, dict):
        nested_err = parsed.get("error") if isinstance(parsed.get("error"), dict) else None
        raw_code: Any = None
        if nested_err is not None and isinstance(nested_err.get("code"), str) and nested_err["code"].strip():
            raw_code = nested_err["code"].strip()
        elif isinstance(parsed.get("code"), str) and parsed["code"].strip():
            raw_code = parsed["code"].strip()
        elif nested_err is not None and nested_err.get("code") is not None:
            raw_code = nested_err["code"]
        elif parsed.get("code") is not None:
            raw_code = parsed["code"]
        elif isinstance(parsed.get("error"), str) and parsed["error"].strip():
            raw_code = parsed["error"].strip()

        msg = (
            (nested_err.get("message") if nested_err else None)
            or parsed.get("message")
            or parsed.get("error_description")
            or (parsed.get("error") if isinstance(parsed.get("error"), str) else None)
            or resp.text[:400]
            or f"HTTP {resp.status_code}"
        )
        trace_id = parsed.get("traceId") or parsed.get("trace_id") or trace_id
        raw_details = (
            nested_err.get("details")
            if (nested_err is not None and "details" in nested_err)
            else parsed.get("details")
        )
        details = raw_details if isinstance(raw_details, (dict, list)) else None
        return LoambaseApiError(
            resp.status_code,
            str(msg),
            body=parsed,
            code=str(raw_code) if raw_code is not None else f"HTTP_{resp.status_code}",
            trace_id=str(trace_id) if trace_id is not None else None,
            details=details,
        )
    return LoambaseApiError(
        resp.status_code,
        resp.text[:400] or f"HTTP {resp.status_code}",
        body=resp.text,
        code=f"HTTP_{resp.status_code}",
        trace_id=trace_id,
    )


class LoambaseClient:
    """
    Governed Python runtime client for LoamBase Foundry.

    Supports:
    - Unified Ontology queries, pagination, aggregations, traversal, batch queries, facets, explain
    - Direct CRUD, atomic/partial-success batch writes, and link/unlink mutations
    - Governed Ontology Actions (validate / dry-run / stage / execute / commit / rollback + ActionPlan)
    - Ontology Metrics (BASE / DERIVED / ad-hoc property aggregations)
    - Governed Analytics Slices (`POST /api/v1/ontology/slices`, Tier 1 Inline + Tier 2 Presigned Parquet)
    - Platform Time-Series Properties & Geospatial queries
    - Hosted Ontology Functions (global & Functions-on-Objects), Simulation Operators & Math Primitives
    - Safe automatic retries, observability hooks, W3C ``traceparent``, ``from_env()``, and ``verify_schema()``
    - Enterprise Tier 2 Governance: DMN Decision, Workflow, Media upload/unbind, RBAC Permissions
    """

    _DEFAULT_WORKSPACE_ID: ClassVar[str] = ""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        tenant_id: str = "tenant-1",
        workspace_id: str = "",
        timeout: float = 60.0,
        http_client: Optional[httpx.Client] = None,
        analytics_url: Optional[str] = None,
        analytics_token: Optional[str] = None,
        *,
        token_provider: Optional[TokenProvider] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        retry_config: Optional[RetryConfig] = None,
        hooks: Optional[RequestHooks] = None,
        traceparent_provider: Optional[Callable[[], Optional[str]]] = None,
        trace_id_provider: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        if token_provider is not None:
            self._token_provider: Optional[TokenProvider] = token_provider
        elif token is not None and token.strip():
            self._token_provider = PatTokenProvider(token)
        else:
            self._token_provider = None
        self.tenant_id = tenant_id
        self.workspace_id = workspace_id
        self.timeout = timeout
        self._external_client = http_client
        self._owned_client: Optional[httpx.Client] = None
        self._analytics_url = analytics_url
        self._analytics_token = analytics_token
        self.extra_headers: Dict[str, str] = dict(extra_headers or {})
        self._retry_config: RetryConfig = retry_config if retry_config is not None else RetryConfig()
        self._hooks: Optional[RequestHooks] = hooks
        self._traceparent_provider = traceparent_provider
        self._trace_id_provider = trace_id_provider

        self._primitives: Optional[Any] = None
        self._actions = ActionClient(self)
        self._metrics = MetricClient(self)
        self._decision = DecisionClient(self)
        self._workflow = WorkflowClient(self)
        self._media = MediaClient(self)
        self._permissions = PermissionsClient(self)
        self.functions: Any = FunctionClient(self)

    @classmethod
    def from_env(
        cls: Type[C],
        *,
        env: Optional[Mapping[str, str]] = None,
        **overrides: Any,
    ) -> C:
        """Construct a client from standard ``LOAMBASE_*`` environment variables.

        Reads ``LOAMBASE_BASE_URL``, ``LOAMBASE_WORKSPACE_ID``, ``LOAMBASE_TENANT_ID``,
        prefers ``LOAMBASE_CLIENT_ID`` + ``LOAMBASE_CLIENT_SECRET`` (constructing a
        ``ServicePrincipalTokenProvider`` targeting ``LOAMBASE_TOKEN_URL`` or
        ``f"{base_url}/api/v1/iam/oauth/token"``), and falls back to ``LOAMBASE_TOKEN``.
        """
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
                token_provider = ServicePrincipalTokenProvider(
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

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def __enter__(self: C) -> C:
        if self._external_client is None and self._owned_client is None:
            self._owned_client = httpx.Client(timeout=self.timeout, trust_env=False)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def actions(self) -> ActionClient:
        return self._actions

    @property
    def metrics(self) -> MetricClient:
        return self._metrics

    @property
    def decision(self) -> DecisionClient:
        return self._decision

    @property
    def workflow(self) -> WorkflowClient:
        return self._workflow

    @property
    def media(self) -> MediaClient:
        return self._media

    @property
    def permissions(self) -> PermissionsClient:
        return self._permissions

    @property
    def primitives(self) -> Any:
        if self._primitives is None:
            from loambase_osdk.primitives import PrimitivesClient

            self._primitives = PrimitivesClient(
                base_url=self._analytics_url,
                internal_token=self._analytics_token,
                timeout=self.timeout,
                http_client=self._external_client or self._owned_client,
            )
        return self._primitives

    def object_set(
        self,
        object_name: str,
        model_cls: Type[R],
        *,
        primary_key_field: Optional[str] = None,
    ) -> ObjectSet[R]:
        from loambase_osdk.object_set import ObjectSet

        return ObjectSet(self, object_name, model_cls, primary_key_field=primary_key_field)

    def _headers(self, per_request_headers: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        tok: Optional[str] = None
        if self._token_provider is not None:
            tok = self._token_provider.get_token()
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

    def _send_once(
        self,
        method: str,
        url: str,
        req_kwargs: Dict[str, Any],
    ) -> httpx.Response:
        active_client = self._external_client or self._owned_client
        if active_client is not None:
            return active_client.request(method, url, timeout=self.timeout, **req_kwargs)
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            return client.request(method, url, **req_kwargs)

    def _request_json(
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
        headers = self._headers(per_request_headers=per_request_headers)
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
                hooks.on_request(
                    RequestContext(
                        method=method,
                        url=url,
                        path=normalized_path,
                        headers=dict(headers),
                        attempt=attempt,
                        trace_id=req_trace_id,
                        traceparent=req_traceparent,
                    )
                )

            t0 = time.monotonic()
            try:
                resp = self._send_once(method, url, req_kwargs)
            except httpx.TransportError as exc:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                will_retry = attempt < max_retries
                if hooks and hooks.on_error is not None:
                    hooks.on_error(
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
                        )
                    )
                if will_retry:
                    time.sleep(compute_retry_delay(attempt, retry_cfg))
                    continue
                raise

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            resp_trace_id = resp.headers.get("X-Trace-Id") or resp.headers.get("x-trace-id") or req_trace_id

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                err = _parse_api_error(resp)
                if hooks and hooks.on_error is not None:
                    hooks.on_error(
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
                        )
                    )
                delay = compute_retry_delay(
                    attempt,
                    retry_cfg,
                    retry_after_header=resp.headers.get("Retry-After"),
                )
                time.sleep(delay)
                continue

            if resp.status_code < 200 or resp.status_code >= 300:
                err = _parse_api_error(resp)
                if hooks and hooks.on_error is not None:
                    hooks.on_error(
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
                        )
                    )
                raise err

            if not resp.content or not resp.content.strip():
                if hooks and hooks.on_response is not None:
                    hooks.on_response(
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
                        )
                    )
                return None

            body = resp.json()
            if isinstance(body, dict) and "code" in body:
                if not _is_success_code(body.get("code")):
                    err = _parse_api_error(resp, parsed=body)
                    if hooks and hooks.on_error is not None:
                        hooks.on_error(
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
                            )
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
                hooks.on_response(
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
                    )
                )
            return result

        raise RuntimeError("Unreachable retry loop termination")

    def verify_schema(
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
            sdk_schema = self._request_json("GET", "/api/v1/ontology/sdk/schema")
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
            raw_objects = self._request_json(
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
                        raw_fns = self._request_json(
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

    def query_object(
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
        data = self._request_json("POST", "/api/v1/ontology/query", body)
        if isinstance(data, dict):
            return list(data.get("records") or data.get("items") or [])
        return list(data or [])

    def batch_query(
        self,
        queries: Mapping[str, Mapping[str, Any]],
        fail_fast: bool = False,
    ) -> Dict[str, Any]:
        """Execute multiple named QuerySpecs concurrently via ``POST /api/v1/ontology/query:batch``."""
        raw = self._request_json(
            "POST",
            "/api/v1/ontology/query:batch",
            {
                "queries": {str(k): dict(v) for k, v in queries.items()},
                "failFast": bool(fail_fast),
            },
        )
        return dict(raw) if isinstance(raw, Mapping) else {}

    def facets(
        self,
        object_name: str,
        body: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Execute multi-dimensional facet counts via ``POST /api/v1/ontology/query:facets``."""
        payload = _normalize_facets_payload(object_name, body)
        raw = self._request_json("POST", "/api/v1/ontology/query:facets", payload)
        return dict(raw) if isinstance(raw, Mapping) else {}

    def explain(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        """Explain a QuerySpec execution plan via ``POST /api/v1/ontology/query/explain``."""
        raw = self._request_json("POST", "/api/v1/ontology/query/explain", dict(spec))
        return dict(raw) if isinstance(raw, Mapping) else {}

    def export_slice(
        self,
        object_name: str,
        select_properties: Optional[Sequence[str]] = None,
        exact_filters: Optional[Dict[str, Any]] = None,
        time_series_property: Optional[str] = None,
        max_rows: int = 50_000,
        inline_row_threshold: int = 10_000,
        prefer_presigned_parquet: bool = False,
        alias: Optional[str] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "alias": alias or object_name,
            "objectName": object_name,
            "maxRows": max_rows,
            "inlineRowThreshold": inline_row_threshold if prefer_presigned_parquet else max(inline_row_threshold, max_rows),
            "preferPresignedParquet": prefer_presigned_parquet,
        }
        if time_series_property:
            req["timeSeriesProperty"] = time_series_property
        if select_properties:
            req["selectProperties"] = list(select_properties)
        if exact_filters:
            req["exactFilters"] = dict(exact_filters)
        return self._request_json("POST", "/api/v1/ontology/slices", req)

    def slice_to_polars(self, slice_vo: Dict[str, Any]) -> Any:
        """Convert an AnalyticsSliceVO (INLINE_COLUMNAR or PRESIGNED_PARQUET / NDJSON_GZ) into a Polars DataFrame."""
        import polars as pl

        mode = str(slice_vo.get("transportMode") or "INLINE_COLUMNAR").upper()
        cols = list(slice_vo.get("columns") or [])
        if mode == "INLINE_COLUMNAR":
            inline = slice_vo.get("inlineColumns") or {}
            if not inline:
                return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()
            return pl.DataFrame(inline, strict=False)

        urls = list(slice_vo.get("presignedUrls") or [])
        if not urls:
            return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()

        frames = []
        client = self._external_client or self._owned_client
        own_client = client is None
        if own_client:
            client = httpx.Client(timeout=self.timeout, trust_env=False)
        try:
            for url in urls:
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                except httpx.HTTPError:
                    parsed = urlparse(url)
                    if parsed.hostname == "minio" and self._external_client is None:
                        # Local dev host fallback: dial 127.0.0.1 while keeping original Host header for SigV4
                        port = parsed.port or 9000
                        rewritten = urlunparse(parsed._replace(netloc=f"127.0.0.1:{port}"))
                        resp = client.get(rewritten, headers={"Host": parsed.netloc})
                        resp.raise_for_status()
                    else:
                        raise
                raw = resp.content
                if "PARQUET" in mode:
                    frames.append(pl.read_parquet(io.BytesIO(raw)))
                elif "NDJSON" in mode:
                    text = gzip.decompress(raw).decode("utf-8") if raw[:2] == b"\x1f\x8b" else raw.decode("utf-8")
                    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                    frames.append(pl.DataFrame(rows, strict=False) if rows else pl.DataFrame())
                else:
                    frames.append(pl.read_parquet(io.BytesIO(raw)))
        finally:
            if own_client and client is not None:
                client.close()

        non_empty = [f for f in frames if f.width > 0]
        if not non_empty:
            return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()
        return pl.concat(non_empty, how="diagonal_relaxed") if len(non_empty) > 1 else non_empty[0]

    def query_timeseries(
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
        raw = self._request_json("POST", path, req)
        return TimeSeriesResult.model_validate(raw if isinstance(raw, dict) else {})

    def query_geo(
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
        raw = self._request_json("POST", path, req)
        return GeoQueryResult[Dict[str, Any]].model_validate(raw if isinstance(raw, dict) else {})

    def list_value_types(self) -> List[ValueTypeInfo]:
        raw = self._request_json("GET", "/api/v1/ontology/value-types")
        if isinstance(raw, Mapping) and isinstance(raw.get("records"), list):
            items = raw["records"]
        elif isinstance(raw, list):
            items = raw
        else:
            items = []
        return [ValueTypeInfo.model_validate(item) for item in items if isinstance(item, Mapping)]

    def convert_unit(self, from_value_type: str, to_value_type: str, value: float) -> UnitConversionResult:
        raw = self._request_json(
            "POST",
            "/api/v1/ontology/value-types:convert-unit",
            {"fromValueType": from_value_type, "toValueType": to_value_type, "value": value},
        )
        return UnitConversionResult.model_validate(raw if isinstance(raw, dict) else {})

    def execute_operator(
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
        return self._request_json("POST", "/api/v1/reasoning/simulations/operator", body)

    @overload
    def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    def execute_function(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        path = f"/api/v1/functions/{quote(api_name, safe='')}/execute"
        raw = self._request_json("POST", path, _serialize_payload(payload))
        return _decode_function_response(raw, response_model=response_model)

    @overload
    def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    def execute_function_on_object(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        """Execute an OBJECT-scoped Function bound to a specific object instance."""
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}"
            f"/functions/{quote(api_name, safe='')}:execute"
        )
        raw = self._request_json("POST", path, _serialize_payload(payload))
        return _decode_function_response(raw, response_model=response_model)

    execute_object_function = execute_function_on_object

    def execute_function_on_object_async(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        """Submit an asynchronous execution of an OBJECT-scoped Function."""
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}"
            f"/functions/{quote(api_name, safe='')}:execute-async"
        )
        raw = self._request_json("POST", path, _serialize_payload(payload))
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    def execute_function_async(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        path = f"/api/v1/functions/{quote(api_name, safe='')}:execute-async"
        raw = self._request_json("POST", path, _serialize_payload(payload))
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    def get_function_run(self, run_id: str) -> FunctionRunResult:
        path = f"/api/v1/ontology/functions/runs/{quote(run_id, safe='')}"
        raw = self._request_json("GET", path)
        return FunctionRunResult.model_validate(raw if isinstance(raw, dict) else {})

    def wait_for_function_run(
        self,
        run_id: str,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.3,
        *,
        raise_on_failure: bool = False,
    ) -> FunctionRunResult:
        """Poll an async function run until it reaches a terminal status."""
        return FunctionClient(self).wait_for_run(
            run_id,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            raise_on_failure=raise_on_failure,
        )

    def simulate_function(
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
        return self._request_json("POST", path, body)


__all__ = ["LoambaseApiError", "LoambaseClient"]
