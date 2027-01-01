from __future__ import annotations

import hashlib
import json
import random
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Type, TypeVar, Union

from pydantic import BaseModel

from loambase_osdk.models import FunctionRunResult

R = TypeVar("R", bound=BaseModel)

RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})

_READ_ONLY_POST_SUFFIXES = (
    "/query",
    "/query:batch",
    "/query:facets",
    ":query",
    ":evaluate",
    ":evaluate-batch",
    "/explain",
    "/dashboard/query",
    "/slices",
)


@dataclass(frozen=True)
class RetryConfig:
    """Safe automatic retry configuration for transient network/server errors.

    Retries ONLY occur on HTTP ``429`` (honoring ``Retry-After``), ``502``, ``503``,
    ``504``, or transient ``httpx.TransportError`` — and ONLY when the request is
    provably safe (``GET`` / ``HEAD`` / ``OPTIONS``, read-only query POST endpoints,
    or requests carrying an ``Idempotency-Key`` header).
    """

    max_retries: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 5.0
    jitter: bool = True

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.base_delay_seconds < 0:
            raise ValueError(f"base_delay_seconds must be >= 0, got {self.base_delay_seconds}")
        if self.max_delay_seconds < 0:
            raise ValueError(f"max_delay_seconds must be >= 0, got {self.max_delay_seconds}")


@dataclass(frozen=True)
class RequestContext:
    """Structured context passed to ``RequestHooks.on_request``."""

    method: str
    url: str
    path: str
    headers: Dict[str, str]
    attempt: int = 0
    trace_id: Optional[str] = None
    traceparent: Optional[str] = None


@dataclass(frozen=True)
class ResponseContext:
    """Structured context passed to ``RequestHooks.on_response``."""

    method: str
    url: str
    path: str
    status_code: int
    elapsed_ms: float
    attempt: int = 0
    trace_id: Optional[str] = None
    traceparent: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ErrorContext:
    """Structured context passed to ``RequestHooks.on_error``."""

    method: str
    url: str
    path: str
    error: Exception
    elapsed_ms: float
    attempt: int = 0
    will_retry: bool = False
    status_code: Optional[int] = None
    trace_id: Optional[str] = None
    traceparent: Optional[str] = None


@dataclass(frozen=True)
class RequestHooks:
    """Observability lifecycle hooks for HTTP calls made by LoamBase clients."""

    on_request: Optional[Callable[[RequestContext], Any]] = None
    on_response: Optional[Callable[[ResponseContext], Any]] = None
    on_error: Optional[Callable[[ErrorContext], Any]] = None


@dataclass(frozen=True)
class SchemaVerificationResult:
    """Result of verifying local generated SDK fingerprint against live server schema."""

    matched: bool
    expected_fingerprint: str
    actual_fingerprint: str
    object_count: int = 0
    function_count: int = 0
    message: str = ""


def generate_traceparent(*, sampled: bool = True) -> str:
    """Generate a valid W3C Trace Context ``traceparent`` header value."""
    trace_id = secrets.token_hex(16)
    span_id = secrets.token_hex(8)
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def _has_idempotency_key(headers: Optional[Mapping[str, str]]) -> bool:
    if not headers:
        return False
    for k, v in headers.items():
        if k.lower() == "idempotency-key" and str(v or "").strip():
            return True
    return False


def is_retry_safe(
    method: str,
    path: str,
    headers: Optional[Mapping[str, str]] = None,
) -> bool:
    """Return True iff retrying ``(method, path, headers)`` cannot duplicate side effects."""
    m = (method or "").strip().upper()
    if m in ("GET", "HEAD", "OPTIONS"):
        return True
    if _has_idempotency_key(headers):
        return True
    if m == "POST":
        clean_path = (path or "").split("?", 1)[0].rstrip("/").lower()
        return clean_path.endswith(_READ_ONLY_POST_SUFFIXES)
    return False


def parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    """Parse HTTP ``Retry-After`` header (delta-seconds or HTTP-date) into non-negative seconds."""
    if header_value is None:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def compute_retry_delay(
    attempt: int,
    retry_config: RetryConfig,
    retry_after_header: Optional[str] = None,
) -> float:
    """Compute delay in seconds before retry attempt ``attempt`` (0-indexed)."""
    parsed_ra = parse_retry_after(retry_after_header)
    if parsed_ra is not None:
        return min(retry_config.max_delay_seconds, max(0.0, parsed_ra))
    exp = retry_config.base_delay_seconds * (2 ** max(0, attempt))
    capped = min(retry_config.max_delay_seconds, exp)
    if retry_config.jitter and capped > 0:
        return capped * (0.5 + 0.5 * random.random())
    return capped


def _header_get_ci(headers: Mapping[str, str], name: str) -> Optional[str]:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _first_non_none(*values: Any, default: Any = "") -> Any:
    for v in values:
        if v is not None:
            return v
    return default


def compute_schema_fingerprint(
    schema_dict: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
) -> str:
    """
    Compute the deterministic 12-char lowercase hex SHA-256 fingerprint of an Ontology schema.

    Matches the canonical OSDK ``computeSchemaFingerprint`` algorithm bit-for-bit.
    Accepts ``{"objectTypes": [...], "functions": [...]}``, ``{"objects": [...], ...}``,
    ``{"records": [...]}``, or a raw sequence of object schema dicts.
    """
    if isinstance(schema_dict, Mapping):
        raw_objects = (
            schema_dict.get("objectTypes")
            if schema_dict.get("objectTypes") is not None
            else (
                schema_dict.get("objects")
                if schema_dict.get("objects") is not None
                else schema_dict.get("records")
            )
        )
        raw_functions = schema_dict.get("functions")
    else:
        raw_objects = schema_dict
        raw_functions = None

    objects_list: List[Dict[str, Any]] = []
    if isinstance(raw_objects, Sequence) and not isinstance(raw_objects, (str, bytes)):
        for ot in raw_objects:
            if not isinstance(ot, Mapping):
                continue
            name = str(
                _first_non_none(ot.get("name"), ot.get("objectName"), ot.get("apiName"), ot.get("id"), default="")
            ).strip()
            if not name:
                continue
            pk = str(
                _first_non_none(ot.get("primaryKeyProperty"), ot.get("primaryKey"), default="")
            ).strip()

            raw_props = ot.get("properties")
            props: List[str] = []
            if isinstance(raw_props, Sequence) and not isinstance(raw_props, (str, bytes)):
                for p in raw_props:
                    if not isinstance(p, Mapping):
                        continue
                    api_name = str(
                        _first_non_none(p.get("propertyApiName"), p.get("apiName"), default="")
                    ).strip()
                    if not pk and (p.get("primaryKey") is True or p.get("isPrimaryKey") is True) and api_name:
                        pk = api_name
                    dt = str(_first_non_none(p.get("dataType"), default="STRING")).strip().upper()
                    vt = str(
                        _first_non_none(p.get("valueTypeRef"), p.get("valueTypeName"), default="")
                    ).strip()
                    prop_kind = str(_first_non_none(p.get("propertyKind"), default="")).upper()
                    writable = "ro" if (p.get("writable") is False or prop_kind == "DERIVED") else "rw"
                    entry = f"{api_name}:{dt}:{vt}:{writable}"
                    if entry:
                        props.append(entry)
            props.sort()

            raw_links = ot.get("links")
            links: List[str] = []
            if isinstance(raw_links, Sequence) and not isinstance(raw_links, (str, bytes)):
                for l in raw_links:
                    if not isinstance(l, Mapping):
                        continue
                    link_name = str(
                        _first_non_none(l.get("linkName"), l.get("apiName"), default="")
                    ).strip()
                    target = str(
                        _first_non_none(l.get("targetObjectName"), l.get("relatedObjectName"), default="")
                    ).strip()
                    entry = f"{link_name}->{target}"
                    if entry:
                        links.append(entry)
            links.sort()

            raw_metrics = ot.get("metrics")
            metrics: List[str] = []
            if isinstance(raw_metrics, Sequence) and not isinstance(raw_metrics, (str, bytes)):
                for m in raw_metrics:
                    if not isinstance(m, Mapping):
                        continue
                    m_name = str(
                        _first_non_none(m.get("metricApiName"), m.get("apiName"), default="")
                    ).strip()
                    m_type = str(_first_non_none(m.get("metricType"), default="BASE")).strip().upper()
                    entry = f"{m_name}:{m_type}"
                    if entry:
                        metrics.append(entry)
            metrics.sort()

            raw_actions = ot.get("actions")
            actions: List[str] = []
            if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes)):
                for a in raw_actions:
                    if not isinstance(a, Mapping):
                        continue
                    a_name = str(
                        _first_non_none(a.get("apiName"), a.get("name"), default="")
                    ).strip()
                    binding = str(
                        _first_non_none(
                            a.get("bindingType"),
                            a.get("bindingMode"),
                            default="SINGLE_INSTANCE",
                        )
                    ).strip().upper()
                    entry = f"{a_name}:{binding}"
                    if entry:
                        actions.append(entry)
            actions.sort()

            objects_list.append(
                {
                    "name": name,
                    "pk": pk,
                    "props": props,
                    "links": links,
                    "metrics": metrics,
                    "actions": actions,
                }
            )

    objects_list.sort(key=lambda o: o["name"])

    functions_list: List[str] = []
    if isinstance(raw_functions, Sequence) and not isinstance(raw_functions, (str, bytes)):
        for f in raw_functions:
            if not isinstance(f, Mapping):
                continue
            api_name = str(_first_non_none(f.get("apiName"), f.get("name"), default="")).strip()
            scope = str(_first_non_none(f.get("scopeType"), default="GLOBAL")).strip().upper()
            target = str(_first_non_none(f.get("targetObjectName"), default="")).strip()
            entry = f"{api_name}:{scope}:{target}"
            if entry:
                functions_list.append(entry)
    functions_list.sort()

    canonical = json.dumps(
        {"objects": objects_list, "functions": functions_list},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _extract_object_schemas(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if isinstance(raw, Mapping):
        for key in ("objectTypes", "objects", "records", "items"):
            val = raw.get(key)
            if isinstance(val, list):
                return [dict(item) for item in val if isinstance(item, Mapping)]
    return []


def _extract_function_schemas(raw: Any) -> List[Dict[str, Any]]:
    items: List[Any] = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, Mapping):
        for key in ("functions", "records", "items"):
            val = raw.get(key)
            if isinstance(val, list):
                items = val
                break
    out: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        status = str(item.get("status") or "").strip().upper()
        if status in ("DELETED", "DISABLED"):
            continue
        out.append(dict(item))
    return out


def _decode_function_response(raw: Any, response_model: Optional[Type[R]] = None) -> Any:
    if response_model is not None:
        if isinstance(raw, response_model):
            return raw
        if isinstance(raw, dict):
            is_envelope = ("status" in raw or "runId" in raw or "id" in raw) and (
                raw.get("output") is not None or raw.get("resultJson") is not None
            )
            model_fields = set(response_model.model_fields.keys())
            if is_envelope and "output" not in model_fields and "result_json" not in model_fields:
                inner = raw.get("output") if raw.get("output") is not None else raw.get("resultJson")
                if isinstance(inner, str):
                    return response_model.model_validate_json(inner)
                return response_model.model_validate(inner)
            return response_model.model_validate(raw)
        if isinstance(raw, str):
            return response_model.model_validate_json(raw)
        return response_model.model_validate(raw)
    if isinstance(raw, dict):
        is_envelope = ("status" in raw or "runId" in raw or "id" in raw) and (
            "output" in raw or "resultJson" in raw
        )
        if is_envelope:
            return FunctionRunResult.model_validate(raw)
        # Real backend sync execute returns raw JsonNode output directly (e.g. {"riskScore": 0.87, "level": "HIGH"}).
        # Preserve top-level keys for dict-compat access AND expose output=raw, status="SUCCEEDED".
        wrapped: Dict[str, Any] = dict(raw)
        wrapped.setdefault("status", "SUCCEEDED")
        wrapped["output"] = dict(raw)
        return FunctionRunResult.model_validate(wrapped)
    return raw


__all__ = [
    "RETRYABLE_STATUS_CODES",
    "RetryConfig",
    "RequestContext",
    "ResponseContext",
    "ErrorContext",
    "RequestHooks",
    "SchemaVerificationResult",
    "generate_traceparent",
    "is_retry_safe",
    "parse_retry_after",
    "compute_retry_delay",
    "compute_schema_fingerprint",
]
