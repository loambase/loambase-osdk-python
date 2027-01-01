from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Type, TypeVar, Union
from urllib.parse import quote

from pydantic import BaseModel, Field

from loambase_osdk.models import _DictCompatModel
from loambase_osdk.mutations import PageResult, serialize_create_payload

if TYPE_CHECKING:
    from loambase_osdk.client import LoambaseClient

R = TypeVar("R", bound=BaseModel)


def _normalize_warnings(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if item is not None and str(item)]


class ActionResult(_DictCompatModel):
    """Typed outcome of a LoamBase Action 2PC lifecycle operation."""

    success: bool = False
    staged: bool = False
    dry_run: bool = Field(default=False, alias="dryRun")
    run_id: Optional[str] = Field(default=None, alias="runId")
    status: Optional[str] = None
    stage_id: Optional[str] = Field(default=None, alias="stageId")
    diff_preview: Any = Field(default=None, alias="diffPreview")
    data: Any = None
    error: Any = None
    warnings: List[str] = Field(default_factory=list)
    trace_id: Optional[str] = Field(default=None, alias="traceId")
    raw: Dict[str, Any] = Field(default_factory=dict)

    def decode_result(self, model_cls: Type[R]) -> R:
        """Decode ``self.data`` (or ``diff_preview`` / ``raw`` fallback) into a typed Pydantic model."""
        payload = self.data
        if payload is None:
            payload = self.diff_preview if self.diff_preview is not None else self.raw
        if isinstance(payload, model_cls):
            return payload
        if isinstance(payload, str):
            return model_cls.model_validate_json(payload)
        return model_cls.model_validate(payload)

    @classmethod
    def from_wire(
        cls,
        raw: Any,
        *,
        fallback_run_id: Optional[str] = None,
        is_validate: bool = False,
    ) -> ActionResult:
        payload: Dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
        status_raw = payload.get("status")
        status = str(status_raw) if status_raw is not None else None
        status_upper = (status or "").upper()

        if is_validate:
            success = status_upper in ("PENDING", "SUCCESS", "COMPLETED", "DRY_RUN", "VALID")
            staged = False
        else:
            success = status_upper in ("SUCCESS", "COMPLETED", "COMMITTED", "DRY_RUN", "ROLLED_BACK")
            staged = status_upper in ("STAGED", "PENDING")

        dry_run_raw = payload.get("dry_run") if "dry_run" in payload else payload.get("dryRun", False)
        run_id = (
            payload.get("action_run_id")
            or payload.get("actionRunId")
            or payload.get("runId")
            or payload.get("run_id")
            or fallback_run_id
        )
        stage_id = payload.get("stage_id") or payload.get("stageId")
        trace_id = payload.get("trace_id") or payload.get("traceId")

        diff_preview = (
            payload.get("dry_run_result")
            if "dry_run_result" in payload
            else payload.get("dryRunResult")
        )
        if "result_json" in payload and payload["result_json"] is not None:
            data = payload["result_json"]
        elif "resultJson" in payload and payload["resultJson"] is not None:
            data = payload["resultJson"]
        elif "result" in payload and payload["result"] is not None:
            data = payload["result"]
        else:
            data = diff_preview

        if "error_message" in payload and payload["error_message"] is not None:
            error = payload["error_message"]
        elif "errorMessage" in payload and payload["errorMessage"] is not None:
            error = payload["errorMessage"]
        else:
            error = payload.get("error")

        return cls(
            success=success,
            staged=staged,
            dry_run=bool(dry_run_raw),
            run_id=str(run_id) if run_id is not None else None,
            status=status,
            stage_id=str(stage_id) if stage_id is not None else None,
            diff_preview=diff_preview,
            data=data,
            error=error,
            warnings=_normalize_warnings(payload.get("warnings")),
            trace_id=str(trace_id) if trace_id is not None else None,
            raw=payload,
        )


class ActionStagePlanResult(_DictCompatModel):
    """Typed outcome of a bundled ActionPlan stage / commit / rollback call."""

    stage_id: Optional[str] = Field(default=None, alias="stageId")
    plan_name: Optional[str] = Field(default=None, alias="planName")
    status: Optional[str] = None
    action_count: int = Field(default=0, alias="actionCount")
    run_ids: List[str] = Field(default_factory=list, alias="runIds")
    runs: List[ActionResult] = Field(default_factory=list)
    combined_diff_preview: Any = Field(default=None, alias="combinedDiffPreview")
    impact_preview: Optional[Dict[str, Any]] = Field(default=None, alias="impactPreview")
    warnings: List[str] = Field(default_factory=list)
    raw: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_wire(cls, raw: Any, *, fallback_stage_id: Optional[str] = None) -> ActionStagePlanResult:
        payload: Dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
        stage_id = payload.get("stageId") or payload.get("stage_id") or fallback_stage_id
        plan_name = payload.get("planName") or payload.get("plan_name")
        status_raw = payload.get("status")
        raw_runs = payload.get("runs")
        parsed_runs = [
            ActionResult.from_wire(item)
            for item in (raw_runs if isinstance(raw_runs, list) else [])
        ]
        raw_run_ids = payload.get("runIds") if "runIds" in payload else payload.get("run_ids")
        run_ids = [str(r) for r in raw_run_ids] if isinstance(raw_run_ids, list) else [
            r.run_id for r in parsed_runs if r.run_id
        ]
        action_count_raw = (
            payload.get("actionCount")
            if "actionCount" in payload
            else payload.get("action_count", len(parsed_runs) or len(run_ids))
        )
        combined_diff = (
            payload.get("combinedDiffPreview")
            if "combinedDiffPreview" in payload
            else payload.get("combined_diff_preview")
        )
        impact = (
            payload.get("impactPreview")
            if "impactPreview" in payload
            else payload.get("impact_preview")
        )
        return cls(
            stage_id=str(stage_id) if stage_id is not None else None,
            plan_name=str(plan_name) if plan_name is not None else None,
            status=str(status_raw) if status_raw is not None else None,
            action_count=int(action_count_raw or 0),
            run_ids=run_ids,
            runs=parsed_runs,
            combined_diff_preview=combined_diff,
            impact_preview=dict(impact) if isinstance(impact, Mapping) else None,
            warnings=_normalize_warnings(payload.get("warnings")),
            raw=payload,
        )


class ActionClient:
    """
    Client for governed Ontology Action 2PC lifecycle endpoints:
    ``validate``, ``dry_run``, ``stage``, ``execute``/``run``, ``commit``, ``rollback``,
    run status/history inspection, and bundled ``stage_plan`` / ``commit_plan`` / ``rollback_plan``.
    """

    def __init__(self, client: LoambaseClient) -> None:
        self._client = client

    def _invoke(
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
        raw = self._client._request_json(
            "POST",
            path,
            body,
            per_request_headers={"Idempotency-Key": idem},
        )
        return ActionResult.from_wire(raw, is_validate=is_validate)

    def validate(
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
        return self._invoke(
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

    def dry_run(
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
        return self._invoke(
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

    def stage(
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
        return self._invoke(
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

    def execute(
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
        return self._invoke(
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

    def run(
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
        return self.execute(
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

    def commit(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}/commit"
        raw = self._client._request_json("POST", path, {})
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    def rollback(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}/rollback"
        raw = self._client._request_json("POST", path, {})
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    def get_run_status(self, run_id: str) -> ActionResult:
        path = f"/api/v1/actions/runs/{quote(run_id, safe='')}"
        raw = self._client._request_json("GET", path)
        return ActionResult.from_wire(raw, fallback_run_id=run_id)

    def list_runs(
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
        raw = self._client._request_json("GET", "/api/v1/actions/runs", params=params)
        data = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        records = [dict(r) for r in raw_records if isinstance(r, Mapping)] if isinstance(raw_records, list) else []
        return PageResult[Dict[str, Any]](
            records=records,
            total=int(data.get("total", len(records))),
            current=int(data.get("current", current)),
            size=int(data.get("size", size)),
        )

    def stage_plan(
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

        raw = self._client._request_json(
            "POST",
            "/api/v1/actions/stage-plan",
            body,
            per_request_headers={"Idempotency-Key": idem},
        )
        return ActionStagePlanResult.from_wire(raw)

    def commit_plan(self, stage_id: str) -> ActionStagePlanResult:
        path = f"/api/v1/actions/stage-plan/{quote(stage_id, safe='')}/commit"
        raw = self._client._request_json("POST", path, {})
        return ActionStagePlanResult.from_wire(raw, fallback_stage_id=stage_id)

    def rollback_plan(self, stage_id: str, reason: Optional[str] = None) -> ActionStagePlanResult:
        path = f"/api/v1/actions/stage-plan/{quote(stage_id, safe='')}/rollback"
        params = {"reason": reason} if reason is not None else None
        raw = self._client._request_json("POST", path, {}, params=params)
        return ActionStagePlanResult.from_wire(raw, fallback_stage_id=stage_id)


__all__ = ["ActionResult", "ActionStagePlanResult", "ActionClient"]
