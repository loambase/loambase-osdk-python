from __future__ import annotations

import gzip
import io
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Set
from urllib.parse import urlparse, urlunparse

import httpx


def _default_allowed_hosts() -> Set[str]:
    raw = os.environ.get(
        "ANALYTICS_ENGINE_ALLOWED_PRESIGN_HOSTS",
        "minio:9000,localhost:9000,127.0.0.1:9000",
    )
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def _validate_slice_url(url: str, allowed_hosts: Optional[Set[str]] = None) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported slice URL scheme: {parsed.scheme}")
    host_port = parsed.netloc.strip().lower()
    if not host_port or "@" in host_port:
        raise ValueError(f"Invalid slice URL authority: {parsed.netloc}")
    hosts = allowed_hosts if allowed_hosts is not None else _default_allowed_hosts()
    if hosts and host_port not in hosts:
        raise ValueError(
            f"Slice presigned host '{host_port}' not in allowed hosts {sorted(hosts)}"
        )
    return url.strip()


def load_slice_from_payload(
    table_payload: Dict[str, Any],
    *,
    allowed_hosts: Optional[Set[str]] = None,
    http_client: Optional[httpx.Client] = None,
    timeout: float = 30.0,
) -> Any:
    """
    Zero-credential helper for hosted Python Ontology Functions.

    Converts a pre-sliced table entry from ``payload["tables"][alias]`` (exported by
    Java ``AnalyticsDataSliceApi`` under user RLS/CLS) into a Polars DataFrame.
    Supports ``INLINE_COLUMNAR``, ``PRESIGNED_PARQUET``, ``PRESIGNED_MANIFEST_PARQUET``,
    and ``PRESIGNED_NDJSON_GZ``.
    """
    import polars as pl

    if not isinstance(table_payload, dict):
        return pl.DataFrame()

    mode = str(table_payload.get("transportMode") or "INLINE_COLUMNAR").strip().upper()
    cols = list(table_payload.get("columns") or [])

    if mode == "INLINE_COLUMNAR":
        inline = table_payload.get("inlineColumns") or {}
        if not inline:
            return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()
        return pl.DataFrame(inline, strict=False)

    urls = list(table_payload.get("presignedUrls") or [])
    if not urls:
        return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)
    frames = []
    try:
        for url in urls:
            safe_url = _validate_slice_url(url, allowed_hosts=allowed_hosts)
            try:
                resp = client.get(safe_url)
                resp.raise_for_status()
            except httpx.HTTPError:
                parsed = urlparse(safe_url)
                if parsed.hostname == "minio" and own_client:
                    port = parsed.port or 9000
                    rewritten = urlunparse(parsed._replace(netloc=f"127.0.0.1:{port}"))
                    resp = client.get(rewritten, headers={"Host": parsed.netloc})
                    resp.raise_for_status()
                else:
                    raise
            raw = resp.content
            if "NDJSON" in mode:
                text = (
                    gzip.decompress(raw).decode("utf-8")
                    if raw[:2] == b"\x1f\x8b"
                    else raw.decode("utf-8")
                )
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                part = pl.DataFrame(rows, strict=False) if rows else pl.DataFrame()
            else:
                part = pl.read_parquet(io.BytesIO(raw), columns=cols if cols else None)
            if part.width > 0:
                frames.append(part)
    finally:
        if own_client:
            client.close()

    if not frames:
        return pl.DataFrame({c: [] for c in cols}) if cols else pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]


class PrimitivesClient:
    """
    Client for the 7 domain-agnostic mathematical & OR-Tools primitives exposed by
    ``sidecar/analytics-engine`` (``POST /v1/primitives/{primitive_id}:execute``).
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        internal_token: Optional[str] = None,
        timeout: float = 60.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("FOUNDRY_ANALYTICS_ENGINE_BASE_URL")
            or "http://analytics-engine:8094"
        ).rstrip("/")
        self.internal_token = (
            internal_token
            if internal_token is not None
            else os.environ.get("FOUNDRY_ANALYTICS_ENGINE_INTERNAL_TOKEN", "")
        )
        self.timeout = timeout
        self._external_client = http_client

    def execute(
        self,
        primitive_id: str,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "primitiveId": primitive_id,
            "tables": dict(tables),
            "params": dict(params or {}),
            "columnRoles": dict(column_roles or {}),
        }
        headers = {"Content-Type": "application/json"}
        if self.internal_token:
            headers["X-Internal-Token"] = self.internal_token
        url = f"{self.base_url}/v1/primitives/{primitive_id}:execute"
        if self._external_client is not None:
            resp = self._external_client.post(url, json=payload, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                resp = client.post(url, json=payload, headers=headers)
        if resp.status_code < 200 or resp.status_code >= 300:
            raise RuntimeError(
                f"Analytics primitive '{primitive_id}' failed (HTTP {resp.status_code}): {resp.text[:400]}"
            )
        return resp.json()

    def subgroup_discovery(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_subgroup_discovery", tables, params, column_roles)

    def golden_window(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_golden_window", tables, params, column_roles)

    def waterfall_bridge(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_waterfall_bridge", tables, params, column_roles)

    def cascade_bottleneck(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_cascade_bottleneck", tables, params, column_roles)

    def sequence_setup_cpsat(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_sequence_setup_cpsat", tables, params, column_roles)

    def gmm_tail_decompose(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_gmm_tail_decompose", tables, params, column_roles)

    def workload_balance_cpsat(
        self,
        tables: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        column_roles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.execute("prim_workload_balance_cpsat", tables, params, column_roles)
