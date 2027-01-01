from __future__ import annotations

import hashlib
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Type, TypeVar, Union, overload
from urllib.parse import quote, urlparse, urlunparse

import httpx
from pydantic import BaseModel

from loambase_osdk.errors import LoambaseApiError
from loambase_osdk.models import DecisionVerdict, FunctionRunResult
from loambase_osdk.mutations import serialize_create_payload

if TYPE_CHECKING:
    from loambase_osdk.client import LoambaseClient

R = TypeVar("R", bound=BaseModel)

_TERMINAL_FUNCTION_STATUSES = frozenset({"SUCCEEDED", "COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "ERROR"})
_FAILED_FUNCTION_STATUSES = frozenset({"FAILED", "TIMEOUT", "CANCELLED", "ERROR"})


def _normalize_decision_eval_body(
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
) -> Dict[str, Any]:
    payload = serialize_create_payload(body) if body is not None else {}
    if object_id is not None:
        payload["objectId"] = str(object_id)
    if source_object is not None:
        payload["sourceObject"] = dict(source_object)
    if evidence_overrides is not None:
        payload["evidenceOverrides"] = dict(evidence_overrides)
    if parameters is not None:
        payload["parameters"] = dict(parameters)
    if thresholds is not None:
        payload["thresholds"] = dict(thresholds)
    if dimensions is not None:
        payload["dimensions"] = dict(dimensions)
    if version is not None:
        payload["version"] = int(version)
    if use_draft is not None:
        payload["useDraft"] = bool(use_draft)
    if "evidenceOverrides" not in payload:
        if input is not None:
            payload["evidenceOverrides"] = dict(input)
        elif isinstance(payload.get("input"), Mapping):
            payload["evidenceOverrides"] = dict(payload.pop("input"))
    return payload


def _normalize_decision_batch_body(
    body: Union[BaseModel, Mapping[str, Any]],
) -> Dict[str, Any]:
    payload = serialize_create_payload(body)
    raw_items = payload.get("items")
    if isinstance(raw_items, list):
        normalized_items: List[Any] = []
        for item in raw_items:
            if isinstance(item, Mapping):
                copy = dict(item)
                if "evidenceOverrides" not in copy and isinstance(copy.get("input"), Mapping):
                    copy["evidenceOverrides"] = dict(copy.pop("input"))
                normalized_items.append(copy)
            else:
                normalized_items.append(item)
        payload["items"] = normalized_items
    return payload


def _normalize_decision_batch_response(raw: Any) -> Dict[str, Any]:
    res = dict(raw) if isinstance(raw, Mapping) else {}
    raw_results = res.get("results")
    if isinstance(raw_results, list):
        normalized_results: List[Any] = []
        for row in raw_results:
            if isinstance(row, Mapping):
                row_copy = dict(row)
                if isinstance(row_copy.get("result"), Mapping):
                    row_copy["result"] = DecisionVerdict.model_validate(dict(row_copy["result"]))
                normalized_results.append(row_copy)
            else:
                normalized_results.append(row)
        res["results"] = normalized_results
        results_len = len(normalized_results)
    else:
        results_len = 0
    resolved_total = (
        int(res["total"])
        if isinstance(res.get("total"), (int, float))
        else int(res["totalCount"])
        if isinstance(res.get("totalCount"), (int, float))
        else results_len
    )
    res.setdefault("total", resolved_total)
    res.setdefault("totalCount", resolved_total)
    return res


def _normalize_workflow_start_payload(
    workflow_name: Union[str, Mapping[str, Any]],
    input: Union[BaseModel, Mapping[str, Any], None] = None,
    *,
    definition_id: Optional[str] = None,
    business_key: Optional[str] = None,
    context: Union[BaseModel, Mapping[str, Any], None] = None,
    version: Optional[int] = None,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    if isinstance(workflow_name, Mapping):
        def_id = (
            definition_id
            or workflow_name.get("definitionId")
            or workflow_name.get("definition_id")
            or workflow_name.get("workflowName")
            or workflow_name.get("workflow_name")
            or ""
        )
        ctx_raw = (
            context
            if context is not None
            else workflow_name.get("context")
            if workflow_name.get("context") is not None
            else workflow_name.get("input")
            if workflow_name.get("input") is not None
            else input
        )
        bk = business_key if business_key is not None else (workflow_name.get("businessKey") or workflow_name.get("business_key"))
        ver = version if version is not None else workflow_name.get("version")
        to = (
            timeout_seconds
            if timeout_seconds is not None
            else workflow_name.get("timeoutSeconds")
            if "timeoutSeconds" in workflow_name
            else workflow_name.get("timeout_seconds")
        )
    else:
        def_id = definition_id or str(workflow_name)
        ctx_raw = context if context is not None else input
        bk = business_key
        ver = version
        to = timeout_seconds

    payload: Dict[str, Any] = {
        "definitionId": str(def_id),
        "context": serialize_create_payload(ctx_raw),
    }
    if bk is not None:
        payload["businessKey"] = str(bk)
    if ver is not None:
        payload["version"] = int(ver)
    if to is not None:
        payload["timeoutSeconds"] = int(to)
    return payload


def _normalize_workflow_instance(raw: Any, fallback_instance_id: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(raw, str):
        return {"instanceId": raw, "id": raw, "status": "RUNNING"}
    res = dict(raw) if isinstance(raw, Mapping) else {}
    resolved_id = res.get("instanceId") or res.get("id") or fallback_instance_id
    if resolved_id is not None:
        res["instanceId"] = str(resolved_id)
        res["id"] = str(resolved_id)
    if "workflowName" not in res and isinstance(res.get("definitionId"), str):
        res["workflowName"] = res["definitionId"]
    active_nodes = res.get("activeNodes")
    if isinstance(active_nodes, list) and "activeNode" not in res and len(active_nodes) > 0:
        first = active_nodes[0]
        if isinstance(first, Mapping):
            node_name = first.get("nodeDefId") or first.get("nodeName") or first.get("id")
            if node_name is not None:
                res["activeNode"] = str(node_name)
    return res


def _normalize_workflow_task(raw: Mapping[str, Any]) -> Dict[str, Any]:
    task = dict(raw)
    resolved_id = task.get("taskId") or task.get("id")
    if resolved_id is not None:
        task["taskId"] = str(resolved_id)
        task["id"] = str(resolved_id)
    return task


def _normalize_workflow_complete_payload(
    output: Union[BaseModel, Mapping[str, Any], None] = None,
    *,
    outcome: Optional[str] = None,
    variables: Union[BaseModel, Mapping[str, Any], None] = None,
) -> tuple[Dict[str, Any], Optional[str]]:
    raw_out = serialize_create_payload(output) if output is not None else {}
    has_canonical = "outcome" in raw_out or "variables" in raw_out or outcome is not None or variables is not None
    if has_canonical:
        wire: Dict[str, Any] = {}
        eff_outcome = outcome if outcome is not None else raw_out.get("outcome")
        if eff_outcome is not None:
            wire["outcome"] = str(eff_outcome)
        eff_vars = (
            serialize_create_payload(variables)
            if variables is not None
            else (dict(raw_out["variables"]) if isinstance(raw_out.get("variables"), Mapping) else {})
        )
        wire["variables"] = eff_vars
        return wire, (str(eff_outcome) if eff_outcome is not None else None)
    return {"variables": raw_out}, None


def _normalize_workflow_complete_response(
    task_id: str,
    raw: Any,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:
    if isinstance(raw, bool):
        res: Dict[str, Any] = {
            "taskId": task_id,
            "id": task_id,
            "status": "COMPLETED" if raw else "FAILED",
            "ok": raw,
        }
        if outcome is not None:
            res["outcome"] = outcome
        return res
    res = dict(raw) if isinstance(raw, Mapping) else {}
    resolved_id = res.get("taskId") or res.get("id") or task_id
    res["taskId"] = str(resolved_id)
    res["id"] = str(resolved_id)
    if "outcome" not in res and outcome is not None:
        res["outcome"] = outcome
    res.setdefault("ok", True)
    return res


class FunctionClient:
    """Governed Hosted Ontology Function execution & async run polling client."""

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    @overload
    def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    def execute(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        return self._client.execute_function(api_name, payload, response_model=response_model)

    @overload
    def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Type[R],
    ) -> R: ...

    @overload
    def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: None = None,
    ) -> Any: ...

    def execute_object_function(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
        *,
        response_model: Optional[Type[R]] = None,
    ) -> Any:
        return self._client.execute_function_on_object(
            object_name, primary_key, api_name, payload, response_model=response_model
        )

    execute_on_object = execute_object_function

    def execute_async(
        self,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        return self._client.execute_function_async(api_name, payload)

    def execute_object_function_async(
        self,
        object_name: str,
        primary_key: str,
        api_name: str,
        payload: Union[BaseModel, Dict[str, Any], None] = None,
    ) -> FunctionRunResult:
        return self._client.execute_function_on_object_async(object_name, primary_key, api_name, payload)

    execute_on_object_async = execute_object_function_async

    def get_run(self, run_id: str) -> FunctionRunResult:
        return self._client.get_function_run(run_id)

    def wait_for_run(
        self,
        run_id: str,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.3,
        *,
        raise_on_failure: bool = False,
    ) -> FunctionRunResult:
        """Poll ``GET /api/v1/ontology/functions/runs/{run_id}`` until terminal status."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        interval = max(0.01, float(poll_interval_s))
        while True:
            run = self.get_run(run_id)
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
            time.sleep(min(interval, remaining))

    def simulate(
        self,
        api_name: str,
        params: Union[BaseModel, Dict[str, Any], None] = None,
        binding_config: Optional[Dict[str, str]] = None,
        field_binding_config: Optional[Dict[str, str]] = None,
        evaluate_counterfactual_dmn: bool = True,
        decision_model_api_name: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._client.simulate_function(
            api_name,
            params=params,
            binding_config=binding_config,
            field_binding_config=field_binding_config,
            evaluate_counterfactual_dmn=evaluate_counterfactual_dmn,
            decision_model_api_name=decision_model_api_name,
            as_of=as_of,
        )


class DecisionClient:
    """DMN Decision Model evaluation client."""

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    def evaluate(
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
        raw = self._client._request_json("POST", path, payload)
        return DecisionVerdict.model_validate(dict(raw) if isinstance(raw, Mapping) else {})

    def evaluate_batch(
        self,
        model_api_name: str,
        body: Union[BaseModel, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        path = f"/api/v1/ontology/decision-models/{quote(model_api_name, safe='')}:evaluate-batch"
        raw = self._client._request_json("POST", path, _normalize_decision_batch_body(body))
        return _normalize_decision_batch_response(raw)


class WorkflowClient:
    """Governed Workflow orchestration & human-task client."""

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    def start(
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
        raw = self._client._request_json("POST", "/api/v1/workflows/instances", payload)
        return _normalize_workflow_instance(raw)

    def get_instance(self, instance_id: str) -> Dict[str, Any]:
        path = f"/api/v1/workflows/instances/{quote(instance_id, safe='')}"
        raw = self._client._request_json("GET", path)
        return _normalize_workflow_instance(raw, fallback_instance_id=instance_id)

    def list_tasks(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        params = {str(k): v for k, v in (filters or {}).items() if v is not None}
        raw = self._client._request_json("GET", "/api/v1/workflows/tasks", params=params or None)
        if isinstance(raw, list):
            return [_normalize_workflow_task(item) for item in raw if isinstance(item, Mapping)]
        if isinstance(raw, Mapping) and isinstance(raw.get("records"), list):
            return [_normalize_workflow_task(item) for item in raw["records"] if isinstance(item, Mapping)]
        return []

    def complete_task(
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
        raw = self._client._request_json("POST", path, wire_payload)
        return _normalize_workflow_complete_response(task_id, raw, outcome=eff_outcome)


class MediaClient:
    """Ontology-bound unstructured Media Asset client (list, stream URL, prepare/upload/commit, unbind)."""

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    def list(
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
        raw = self._client._request_json("GET", path, params=params)
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, Mapping)]
        return []

    def get_stream_url(self, asset_id: str) -> Dict[str, Any]:
        path = f"/api/v1/media/{quote(asset_id, safe='')}/stream-url"
        raw = self._client._request_json("GET", path)
        return dict(raw) if isinstance(raw, Mapping) else {}

    def prepare_upload(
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
        raw = self._client._request_json("POST", "/api/v1/media/upload:prepare", body)
        return dict(raw) if isinstance(raw, Mapping) else {}

    def commit_upload(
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
        raw = self._client._request_json("POST", path, body)
        return dict(raw) if isinstance(raw, Mapping) else {}

    def upload(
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
        """
        End-to-end governed media upload:
        1. Computes SHA-256 hex digest of ``content``
        2. Calls ``POST /api/v1/media/upload:prepare``
        3. If deduplicated (instant-hit), returns the prepare result directly
        4. Otherwise PUTs ``content`` to ``uploadUrl`` with ``requiredHeaders``
        5. Calls ``POST /api/v1/media/{assetId}:commit``
        """
        sha256 = hashlib.sha256(content).hexdigest()
        prep = self.prepare_upload(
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

        ext_client = self._client._external_client
        own_client = ext_client is None
        http_client = ext_client or httpx.Client(timeout=self._client.timeout, trust_env=False)
        try:
            try:
                resp = http_client.put(resolved_url, content=content, headers=put_headers)
            except httpx.HTTPError:
                parsed = urlparse(resolved_url)
                if parsed.hostname == "minio" and self._client._external_client is None:
                    port = parsed.port or 9000
                    rewritten = urlunparse(parsed._replace(netloc=f"127.0.0.1:{port}"))
                    fallback_headers = dict(put_headers)
                    fallback_headers["Host"] = parsed.netloc
                    resp = http_client.put(rewritten, content=content, headers=fallback_headers)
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
                http_client.close()

        return self.commit_upload(
            str(asset_id),
            object_name,
            object_pk,
            property_api_name,
            caption=caption,
            source_channel=source_channel,
            sync_index=sync_index,
        )

    def unbind(self, object_name: str, primary_key: str, binding_id: str) -> None:
        path = (
            f"/api/v1/ontology/objects/{quote(object_name, safe='')}"
            f"/instances/{quote(str(primary_key), safe='')}/media/{quote(binding_id, safe='')}"
        )
        self._client._request_json("DELETE", path)


class PermissionsClient:
    """Thread-safe RBAC & resource permission client with TTL caching."""

    _ADMIN_ROLES = frozenset({"ADMIN", "WS_ADMIN", "PLATFORM_ADMIN", "*"})

    def __init__(
        self,
        client: LoambaseClient,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._client = client
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.RLock()
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at: float = 0.0

    def get_my_permissions(
        self,
        force: bool = False,
        ttl_seconds: float = 60.0,
    ) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            if not force and self._cached is not None and (now - self._cached_at) < ttl_seconds:
                return self._cached
            raw = self._client._request_json("GET", "/api/v1/access-control/my-permissions")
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

    def can(self, resource_type: str, resource_key: str, permission: str) -> bool:
        perms_doc = self.get_my_permissions()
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
        with self._lock:
            self._cached = None
            self._cached_at = 0.0


__all__ = [
    "FunctionClient",
    "DecisionClient",
    "WorkflowClient",
    "MediaClient",
    "PermissionsClient",
]
