from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from pydantic import BaseModel, Field

from loambase_osdk import (
    AsyncFunctionClient,
    AsyncLoambaseClient,
    AsyncServicePrincipalTokenProvider,
    DecisionVerdict,
    FunctionClient,
    FunctionRunResult,
    LoambaseApiError,
    LoambaseClient,
    ServicePrincipalTokenProvider,
    ValueTypeInfo,
    ValueTypeMeta,
    compute_schema_fingerprint,
)


class EquipModel(BaseModel):
    equip_id: str
    status: Optional[str] = None
    oee_pct: Optional[float] = None


class RiskResultModel(BaseModel):
    risk_score: float = Field(alias="riskScore")
    level: str


# ==================== 1. OAuth2 default token_url & headers ====================


def test_from_env_default_iam_oauth_token_url_and_headers():
    captured_token_reqs: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/iam/oauth/token":
            captured_token_reqs.append(
                {
                    "url": str(request.url),
                    "content_type": request.headers.get("content-type"),
                    "tenant_id": request.headers.get("x-tenant-id"),
                    "body": request.content.decode("utf-8"),
                }
            )
            return httpx.Response(200, json={"access_token": "tok-real-1", "expires_in": 600})
        if request.url.path == "/api/v1/ontology/value-types":
            return httpx.Response(200, json={"code": 200, "data": []})
        return httpx.Response(404)

    hc = httpx.Client(transport=httpx.MockTransport(handler))
    c = LoambaseClient.from_env(
        env={
            "LOAMBASE_BASE_URL": "http://real.foundry.local",
            "LOAMBASE_TENANT_ID": "tenant-real",
            "LOAMBASE_WORKSPACE_ID": "ws-real",
            "LOAMBASE_CLIENT_ID": "sp-cid",
            "LOAMBASE_CLIENT_SECRET": "sp-sec",
        },
        http_client=hc,
    )
    assert isinstance(c._token_provider, ServicePrincipalTokenProvider)
    assert c._token_provider.token_url == "http://real.foundry.local/api/v1/iam/oauth/token"
    assert c.list_value_types() == []
    assert len(captured_token_reqs) == 1
    assert "application/x-www-form-urlencoded" in (captured_token_reqs[0]["content_type"] or "")
    assert captured_token_reqs[0]["tenant_id"] == "tenant-real"
    assert "grant_type=client_credentials" in captured_token_reqs[0]["body"]

    ac = AsyncLoambaseClient.from_env(
        env={
            "LOAMBASE_BASE_URL": "http://real.foundry.local/",
            "LOAMBASE_TENANT_ID": "tenant-real",
            "LOAMBASE_CLIENT_ID": "sp-cid",
            "LOAMBASE_CLIENT_SECRET": "sp-sec",
        }
    )
    assert isinstance(ac._token_provider, AsyncServicePrincipalTokenProvider)
    assert ac._token_provider.token_url == "http://real.foundry.local/api/v1/iam/oauth/token"


# ==================== 2. Real ApiErrorResponse Parsing (sync + async) ====================


def test_real_api_error_response_parsing_sync_and_async():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/list-details"):
            return httpx.Response(
                403,
                json={
                    "code": 403,
                    "message": "Access denied",
                    "error": {
                        "code": "POLICY_DENIED",
                        "message": "RLS denied for plant P02",
                        "details": [{"field": "plant", "reason": "forbidden"}],
                        "retryable": False,
                    },
                    "traceId": "tr_err_403",
                },
            )
        return httpx.Response(
            400,
            json={
                "code": 400,
                "message": "Invalid input",
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "threshold must be > 0",
                    "details": {"field": "threshold"},
                },
                "traceId": "tr_err_400",
            },
        )

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LoambaseApiError) as exc1:
        client._request_json("GET", "/api/v1/list-details")
    assert exc1.value.status_code == 403
    assert exc1.value.code == "POLICY_DENIED"
    assert exc1.value.message == "RLS denied for plant P02"
    assert exc1.value.details == [{"field": "plant", "reason": "forbidden"}]
    assert exc1.value.trace_id == "tr_err_403"

    with pytest.raises(LoambaseApiError) as exc2:
        client._request_json("GET", "/api/v1/dict-details")
    assert exc2.value.status_code == 400
    assert exc2.value.code == "VALIDATION_ERROR"
    assert exc2.value.details == {"field": "threshold"}

    async def check_async() -> None:
        ahc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        aclient = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc)
        with pytest.raises(LoambaseApiError) as aexc:
            await aclient._request_json("GET", "/api/v1/list-details")
        assert aexc.value.code == "POLICY_DENIED"
        assert aexc.value.details == [{"field": "plant", "reason": "forbidden"}]
        await ahc.aclose()

    asyncio.run(check_async())


# ==================== 3. verify_schema() sdk/schema + 404 fallback (sync + async) ====================


def test_verify_schema_sdk_schema_and_404_fallback_sync_and_async():
    sdk_schema_data = {
        "workspaceId": "ws_real",
        "objectTypes": [
            {
                "name": "Equipment",
                "primaryKeyProperty": "equip_id",
                "properties": [{"propertyApiName": "equip_id", "dataType": "STRING"}],
                "links": [],
                "metrics": [],
                "actions": [{"apiName": "dispatch", "bindingType": "SINGLE_INSTANCE"}],
            }
        ],
        "functions": [
            {"apiName": "score_risk", "scopeType": "OBJECT", "targetObjectName": "Equipment", "status": "PUBLISHED"},
            {"apiName": "retired_fn", "scopeType": "GLOBAL", "status": "DISABLED"},
        ],
    }
    expected_fp = compute_schema_fingerprint(
        {"objectTypes": sdk_schema_data["objectTypes"], "functions": [sdk_schema_data["functions"][0]]}
    )

    seen_unified: List[str] = []

    def unified_handler(request: httpx.Request) -> httpx.Response:
        seen_unified.append(str(request.url))
        if request.url.path == "/api/v1/ontology/sdk/schema":
            return httpx.Response(200, json={"code": 200, "data": sdk_schema_data})
        return httpx.Response(404)

    c_uni = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(unified_handler)))
    ver = c_uni.verify_schema(expected_fp)
    assert ver.matched is True
    assert ver.object_count == 1
    assert ver.function_count == 1
    assert seen_unified == ["http://test.local/api/v1/ontology/sdk/schema"]

    seen_fallback: List[str] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        seen_fallback.append(str(request.url))
        if request.url.path == "/api/v1/ontology/sdk/schema":
            return httpx.Response(404, json={"code": 404, "message": "Not Found"})
        if request.url.path == "/api/v1/ontology/object-types/schemas":
            return httpx.Response(200, json={"code": 200, "data": sdk_schema_data["objectTypes"]})
        if request.url.path == "/api/v1/ontology/functions":
            return httpx.Response(200, json={"code": 200, "data": {"records": sdk_schema_data["functions"]}})
        return httpx.Response(404)

    c_fb = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(fallback_handler)))
    ver_fb = c_fb.verify_schema(expected_fp)
    assert ver_fb.matched is True
    assert seen_fallback[0] == "http://test.local/api/v1/ontology/sdk/schema"
    assert "includeComputed=true" in seen_fallback[1]
    assert "includeActions=true" in seen_fallback[1]
    assert "/api/v1/ontology/functions" in seen_fallback[2]

    async def check_async() -> None:
        ahc1 = httpx.AsyncClient(transport=httpx.MockTransport(unified_handler))
        ac1 = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc1)
        aver = await ac1.verify_schema(expected_fp)
        assert aver.matched is True and aver.function_count == 1
        await ahc1.aclose()

        ahc2 = httpx.AsyncClient(transport=httpx.MockTransport(fallback_handler))
        ac2 = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc2)
        aver_fb = await ac2.verify_schema(expected_fp)
        assert aver_fb.matched is True
        await ahc2.aclose()

    asyncio.run(check_async())


# ==================== 4. Query .where() and .select() compilation (SDK-06) ====================


def test_query_where_and_select_compilation_sync_and_async():
    bodies: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        bodies.append(body)
        return httpx.Response(
            200,
            json={"code": 200, "data": {"records": [{"equip_id": "EQ-1", "status": "RUNNING"}], "page": {"total": 1, "current": 1, "size": 20}}},
        )

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # 1. Direct client.query_object with where dict + select list
    client.query_object("Equipment", select=["equip_id", "status"], where={"status": "RUNNING"})
    assert "where" not in bodies[-1]
    assert "select" not in bodies[-1]
    assert bodies[-1]["projection"] == {"propertyApiNames": ["equip_id", "status"]}
    assert bodies[-1]["filters"] == {
        "logicOperator": "AND",
        "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}],
    }

    # 2. Direct client.query_object with pre-structured FilterSpec passed in where
    pre_spec = {"logicOperator": "OR", "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "FAULT"}]}
    client.query_object("Equipment", where=pre_spec)
    assert bodies[-1]["filters"] == pre_spec

    # 3. ObjectSet .where().select().fetch() and .fetch_page()
    eq_set = client.object_set("Equipment", EquipModel)
    eq_set.where(status="RUNNING").select("equip_id", "status").fetch()
    assert "where" not in bodies[-1] and "select" not in bodies[-1]
    assert bodies[-1]["projection"] == {"propertyApiNames": ["equip_id", "status"]}
    assert bodies[-1]["filters"] == {
        "logicOperator": "AND",
        "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}],
    }

    eq_set.where(status="RUNNING").select("equip_id").fetch_page()
    assert "where" not in bodies[-1] and "select" not in bodies[-1]
    assert bodies[-1]["projection"] == {"propertyApiNames": ["equip_id"]}
    assert bodies[-1]["filters"] == {
        "logicOperator": "AND",
        "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}],
    }

    # 4. AsyncLoambaseClient & AsyncObjectSet
    async def check_async() -> None:
        ahc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        aclient = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc)
        await aclient.query_object("Equipment", select=["equip_id"], where={"status": "IDLE"})
        assert "where" not in bodies[-1] and "select" not in bodies[-1]
        assert bodies[-1]["projection"] == {"propertyApiNames": ["equip_id"]}
        assert bodies[-1]["filters"] == {
            "logicOperator": "AND",
            "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "IDLE"}],
        }

        aeq_set = aclient.object_set("Equipment", EquipModel)
        await aeq_set.where(status="IDLE").select("equip_id", "status").fetch_page()
        assert "where" not in bodies[-1] and "select" not in bodies[-1]
        assert bodies[-1]["projection"] == {"propertyApiNames": ["equip_id", "status"]}
        assert bodies[-1]["filters"] == {
            "logicOperator": "AND",
            "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "IDLE"}],
        }
        await ahc.aclose()

    asyncio.run(check_async())


# ==================== 5. Sync Function raw output + wait_for_run (sync + async) ====================


def test_sync_function_raw_output_and_wait_for_run_sync_and_async():
    poll_count = {"sync": 0, "async": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p == "/api/v1/functions/score_risk/execute":
            return httpx.Response(200, json={"code": 200, "data": {"riskScore": 0.87, "level": "HIGH"}})
        if p == "/api/v1/ontology/objects/Equipment/instances/EQ-1/functions/score_risk:execute":
            return httpx.Response(200, json={"code": 200, "data": {"riskScore": 0.92, "level": "CRITICAL"}})
        if p == "/api/v1/ontology/functions/runs/run-sync-1":
            poll_count["sync"] += 1
            if poll_count["sync"] < 2:
                return httpx.Response(200, json={"code": 200, "data": {"id": "run-sync-1", "status": "RUNNING"}})
            return httpx.Response(
                200,
                json={"code": 200, "data": {"id": "run-sync-1", "status": "SUCCEEDED", "resultJson": {"riskScore": 0.5, "level": "LOW"}}},
            )
        if p == "/api/v1/ontology/functions/runs/run-async-1":
            poll_count["async"] += 1
            if poll_count["async"] < 2:
                return httpx.Response(200, json={"code": 200, "data": {"id": "run-async-1", "status": "RUNNING"}})
            return httpx.Response(
                200,
                json={"code": 200, "data": {"id": "run-async-1", "status": "SUCCEEDED", "resultJson": {"riskScore": 0.3, "level": "LOW"}}},
            )
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert isinstance(client.functions, FunctionClient)

    raw_res = client.functions.execute("score_risk", {"equipId": "EQ-1"})
    assert isinstance(raw_res, FunctionRunResult)
    assert raw_res.status == "SUCCEEDED"
    assert raw_res.output == {"riskScore": 0.87, "level": "HIGH"}
    assert raw_res["riskScore"] == 0.87
    assert raw_res.output_as(RiskResultModel).level == "HIGH"

    obj_res = client.functions.execute_object_function("Equipment", "EQ-1", "score_risk", {"windowHours": 24})
    assert obj_res.status == "SUCCEEDED"
    assert obj_res.output == {"riskScore": 0.92, "level": "CRITICAL"}

    waited = client.functions.wait_for_run("run-sync-1", timeout_s=5.0, poll_interval_s=0.01)
    assert waited.status == "SUCCEEDED"
    assert waited.output_as(RiskResultModel).risk_score == 0.5
    assert poll_count["sync"] == 2

    async def check_async() -> None:
        ahc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        aclient = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc)
        assert isinstance(aclient.functions, AsyncFunctionClient)

        araw = await aclient.functions.execute("score_risk", {"equipId": "EQ-1"})
        assert araw.status == "SUCCEEDED"
        assert araw.output == {"riskScore": 0.87, "level": "HIGH"}

        aobj = await aclient.functions.execute_object_function("Equipment", "EQ-1", "score_risk", {})
        assert aobj.status == "SUCCEEDED"
        assert aobj.output == {"riskScore": 0.92, "level": "CRITICAL"}

        awaited = await aclient.functions.wait_for_run("run-async-1", timeout_s=5.0, poll_interval_s=0.01)
        assert awaited.status == "SUCCEEDED"
        assert awaited.output_as(RiskResultModel).risk_score == 0.3
        assert poll_count["async"] == 2
        await ahc.aclose()

    asyncio.run(check_async())


# ==================== 6. Workflow, Decision (DMN), ValueTypeSpecDTO, Media (sync + async) ====================


def test_workflow_decision_valuetype_and_media_real_backend_shapes():
    captured: List[Dict[str, Any]] = []
    put_calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and "localhost:9000" in str(request.url):
            put_calls.append({"url": str(request.url), "headers": dict(request.headers), "len": len(request.content)})
            return httpx.Response(200)

        body = json.loads(request.content.decode()) if request.content else None
        captured.append({"method": request.method, "path": request.url.path, "body": body})
        p = request.url.path

        if p == "/api/v1/workflows/instances":
            return httpx.Response(200, json={"code": 200, "data": "wf_inst_raw_1"})
        if p == "/api/v1/workflows/instances/wf_inst_raw_1":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "id": "wf_inst_raw_1",
                        "definitionId": "maint_8d",
                        "status": "RUNNING",
                        "activeNodes": [{"id": "ni-1", "nodeDefId": "review_step"}],
                    },
                },
            )
        if p == "/api/v1/workflows/tasks":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"records": [{"id": "task_real_1", "instanceId": "wf_inst_raw_1", "status": "TODO"}]}},
            )
        if p == "/api/v1/workflows/tasks/task_real_1/complete":
            return httpx.Response(200, json={"code": 200, "data": True})
        if p == "/api/v1/ontology/decision-models/overheat_guard:evaluate":
            if (body or {}).get("objectId") == "EQ-HOT":
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "modelApiName": "overheat_guard",
                            "status": "GATE_SHORT_CIRCUIT",
                            "gateTriggered": {"id": "g1", "label": "Overtemp > 120C"},
                            "hits": [],
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "modelApiName": "overheat_guard",
                        "status": "DECIDED",
                        "primary": {"ruleId": "r1", "output": {"action": "CONTINUE"}},
                        "hits": [{"ruleId": "r1", "output": {"action": "CONTINUE"}}],
                    },
                },
            )
        if p == "/api/v1/ontology/decision-models/overheat_guard:evaluate-batch":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "modelApiName": "overheat_guard",
                        "total": 1,
                        "results": [{"itemKey": "EQ-1", "status": "OK", "result": {"status": "DECIDED", "primary": {"ruleId": "r1"}}}],
                    },
                },
            )
        if p == "/api/v1/ontology/value-types":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": [
                        {
                            "apiName": "mfg_torque_nm",
                            "displayName": "Torque",
                            "baseType": "DOUBLE",
                            "unit": {"symbol": "N·m", "dimension": "TORQUE"},
                            "semantics": {"polarity": "TARGET_BAND"},
                            "validation": {"min": 10.0, "max": 80.0},
                        }
                    ],
                },
            )
        if p == "/api/v1/media/upload:prepare":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "assetId": "asset-local-1",
                        "deduplicated": False,
                        "uploadUrl": "http://localhost:9000/loambase-media/asset-local-1?X-Amz-Signature=abc",
                        "requiredHeaders": {"Content-Type": "text/plain"},
                    },
                },
            )
        if p == "/api/v1/media/asset-local-1:commit":
            return httpx.Response(200, json={"code": 200, "data": {"assetId": "asset-local-1", "ingestionStatus": "INDEXED"}})
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # Workflow raw string & bool normalization
    wf = client.workflow.start("maint_8d", {"equipId": "EQ-1"}, business_key="EQ-1")
    assert wf == {"instanceId": "wf_inst_raw_1", "id": "wf_inst_raw_1", "status": "RUNNING"}
    assert captured[0]["body"] == {"definitionId": "maint_8d", "context": {"equipId": "EQ-1"}, "businessKey": "EQ-1"}

    inst = client.workflow.get_instance("wf_inst_raw_1")
    assert inst["instanceId"] == "wf_inst_raw_1" and inst["activeNode"] == "review_step"

    tasks = client.workflow.list_tasks({"status": "TODO"})
    assert tasks[0]["id"] == "task_real_1" and tasks[0]["taskId"] == "task_real_1"

    comp = client.workflow.complete_task("task_real_1", {"outcome": "APPROVED", "variables": {"ok": True}})
    assert comp == {"taskId": "task_real_1", "id": "task_real_1", "status": "COMPLETED", "outcome": "APPROVED", "ok": True}

    # DMN DecisionVerdictDTO + legacy input -> evidenceOverrides
    v_block = client.decision.evaluate("overheat_guard", {"objectId": "EQ-HOT", "input": {"temp": 135}})
    assert isinstance(v_block, DecisionVerdict)
    assert v_block.status == "GATE_SHORT_CIRCUIT"
    assert v_block.gate_triggered == {"id": "g1", "label": "Overtemp > 120C"}
    assert v_block.verdict == "BLOCK"
    assert v_block["verdict"] == "BLOCK"
    dmn_req = [c for c in captured if c["path"].endswith(":evaluate")][0]
    assert dmn_req["body"] == {"objectId": "EQ-HOT", "evidenceOverrides": {"temp": 135}}

    v_decided = client.decision.evaluate("overheat_guard", object_id="EQ-OK", evidence_overrides={"temp": 55})
    assert v_decided.status == "DECIDED"
    assert v_decided.verdict == {"action": "CONTINUE"}

    v_batch = client.decision.evaluate_batch("overheat_guard", {"items": [{"objectId": "EQ-1", "input": {"temp": 45}}]})
    assert v_batch["total"] == 1 and v_batch["totalCount"] == 1
    assert v_batch["results"][0]["result"].verdict == "PASS"

    # ValueTypeSpecDTO & ValueTypeMeta.from_spec
    vts = client.list_value_types()
    assert len(vts) == 1 and isinstance(vts[0], ValueTypeInfo)
    vt_meta = ValueTypeMeta.from_spec(vts[0])
    assert vt_meta == ValueTypeMeta(api_name="mfg_torque_nm", unit="N·m", dimension="TORQUE", polarity="TARGET_BAND", min_val=10.0, max_val=80.0)

    # Media upload to http://localhost:9000 without Authorization header leakage
    up = client.media.upload("Equipment", "EQ-1", "manual_doc", "note.txt", b"hello-minio", "text/plain")
    assert up["assetId"] == "asset-local-1"
    assert len(put_calls) == 1
    assert "authorization" not in put_calls[0]["headers"]

    # Async parity for Workflow, Decision, Media
    async def check_async() -> None:
        ahc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        aclient = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc)

        awf = await aclient.workflow.start("maint_8d", {"equipId": "EQ-1"})
        assert awf["instanceId"] == "wf_inst_raw_1"
        acomp = await aclient.workflow.complete_task("task_real_1", outcome="APPROVED")
        assert acomp == {"taskId": "task_real_1", "id": "task_real_1", "status": "COMPLETED", "outcome": "APPROVED", "ok": True}

        av = await aclient.decision.evaluate("overheat_guard", {"objectId": "EQ-HOT", "input": {"temp": 135}})
        assert isinstance(av, DecisionVerdict) and av.verdict == "BLOCK"

        aup = await aclient.media.upload("Equipment", "EQ-1", "manual_doc", "note.txt", b"hello-minio-async", "text/plain")
        assert aup["assetId"] == "asset-local-1"
        await ahc.aclose()

    asyncio.run(check_async())


# ==================== 7. Plan A + Plan B Pagination Metadata (sync + async) ====================


def test_plan_a_plan_b_pagination_metadata_sync_and_async():
    state = {"mode": "exact"}
    iter_pages_sync: List[int] = []
    iter_pages_async: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        mode = state["mode"]
        if mode == "exact":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1", "status": "RUNNING"}, {"equip_id": "EQ-2", "status": "FAULT"}],
                        "page": {
                            "total": 5,
                            "current": 1,
                            "size": 2,
                            "nextCursor": None,
                            "hasMore": True,
                            "hasExactTotal": True,
                        },
                    },
                },
            )
        if mode == "pk_hit":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1", "status": "RUNNING"}],
                        "page": {
                            "total": 1,
                            "current": 1,
                            "size": 1,
                            "nextCursor": None,
                            "hasMore": False,
                            "hasExactTotal": True,
                        },
                    },
                },
            )
        if mode == "pk_miss":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [],
                        "page": {
                            "total": 0,
                            "current": 1,
                            "size": 1,
                            "nextCursor": None,
                            "hasMore": False,
                            "hasExactTotal": True,
                        },
                    },
                },
            )
        if mode == "cursor_unknown":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1", "status": "RUNNING"}, {"equip_id": "EQ-2", "status": "FAULT"}],
                        "page": {
                            "total": None,
                            "current": 1,
                            "size": 2,
                            "nextCursor": "cur_2",
                            "hasMore": True,
                            "hasExactTotal": False,
                        },
                    },
                },
            )
        if mode == "legacy_neg1":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1", "status": "RUNNING"}],
                        "page": {"total": -1, "current": 1, "size": 1},
                    },
                },
            )

        # iterate_unknown: 2 full pages with total=None, hasExactTotal=False; page 2 has hasMore=False
        cur = int((body.get("page") or {}).get("current") or 1)
        if mode == "iterate_sync":
            iter_pages_sync.append(cur)
        else:
            iter_pages_async.append(cur)
        if cur == 1:
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1"}, {"equip_id": "EQ-2"}],
                        "page": {
                            "total": None,
                            "current": 1,
                            "size": 2,
                            "nextCursor": "cur_2",
                            "hasMore": True,
                            "hasExactTotal": False,
                        },
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "records": [{"equip_id": "EQ-3"}, {"equip_id": "EQ-4"}],
                    "page": {
                        "total": None,
                        "current": 2,
                        "size": 2,
                        "nextCursor": None,
                        "hasMore": False,
                        "hasExactTotal": False,
                    },
                },
            },
        )

    client = LoambaseClient(
        "http://test.local",
        token="tok",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    eq_set = client.object_set("Equipment", EquipModel)

    # 1. Exact total
    state["mode"] = "exact"
    p_exact = eq_set.fetch_page(page=1, page_size=2)
    assert p_exact.total == 5
    assert p_exact.has_exact_total is True
    assert p_exact.total_known is True
    assert p_exact.has_more is True
    assert p_exact.has_next_page is True
    assert p_exact.next_cursor is None

    # 2. PK hit (1) & PK miss (0)
    state["mode"] = "pk_hit"
    p_hit = eq_set.primary_key("EQ-1").fetch_page(page=1, page_size=1)
    assert p_hit.total == 1 and p_hit.has_exact_total is True and p_hit.total_known is True
    assert p_hit.has_more is False and p_hit.has_next_page is False

    state["mode"] = "pk_miss"
    p_miss = eq_set.primary_key("EQ-404").fetch_page(page=1, page_size=1)
    assert p_miss.total == 0 and p_miss.has_exact_total is True and p_miss.total_known is True
    assert p_miss.has_more is False and p_miss.has_next_page is False

    # 3. Unknown total with cursor metadata
    state["mode"] = "cursor_unknown"
    p_cur = eq_set.fetch_page(page=1, page_size=2)
    assert p_cur.total is None
    assert p_cur.has_exact_total is False
    assert p_cur.total_known is False
    assert p_cur.has_more is True
    assert p_cur.has_next_page is True
    assert p_cur.next_cursor == "cur_2"

    # 4. Legacy -1 sentinel is normalized to None + has_exact_total=False
    state["mode"] = "legacy_neg1"
    p_neg = eq_set.fetch_page(page=1, page_size=1)
    assert p_neg.total is None
    assert p_neg.has_exact_total is False
    assert p_neg.total_known is False

    # 5. iter_records() does not stop early when has_exact_total=False and stops on has_more=False
    state["mode"] = "iterate_sync"
    items = [r.equip_id for r in eq_set.iter_records(page_size=2)]
    assert items == ["EQ-1", "EQ-2", "EQ-3", "EQ-4"]
    assert iter_pages_sync == [1, 2]

    # 6. Async parity
    async def check_async() -> None:
        ahc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        aclient = AsyncLoambaseClient("http://test.local", token="tok", http_client=ahc)
        aeq_set = aclient.object_set("Equipment", EquipModel)

        state["mode"] = "cursor_unknown"
        ap_cur = await aeq_set.fetch_page(page=1, page_size=2)
        assert ap_cur.total is None and ap_cur.has_exact_total is False and ap_cur.total_known is False
        assert ap_cur.has_more is True and ap_cur.next_cursor == "cur_2"

        state["mode"] = "iterate_async"
        aitems = [r.equip_id async for r in aeq_set.iter_records(page_size=2)]
        assert aitems == ["EQ-1", "EQ-2", "EQ-3", "EQ-4"]
        assert iter_pages_async == [1, 2]
        await ahc.aclose()

    asyncio.run(check_async())
