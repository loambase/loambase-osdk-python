from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any, ClassVar, Dict, List, Optional

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from loambase_osdk import (
    ActionResult,
    ActionStagePlanResult,
    AggregateSpec,
    BatchWriteItem,
    BatchWriteResult,
    FilterExpr,
    LoambaseApiError,
    LoambaseClient,
    MetricResult,
    MutationResult,
    ObjectSet,
    PageResult,
    PatTokenProvider,
    ServicePrincipalTokenProvider,
    TokenProvider,
)


class Equipment(BaseModel):
    PRIMARY_KEY: ClassVar[str] = "equip_id"

    equip_id: str
    equip_name: Optional[str] = None
    status: Optional[str] = None
    oee_pct: Optional[float] = None
    unit_cost_cny: Optional[Decimal] = None
    owner_phone: Optional[str] = None
    operator_id_card: Optional[str] = None


class EquipmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    equip_id: str
    equip_name: str
    status: Optional[str] = None
    oee_pct: Optional[float] = None
    unit_cost_cny: Optional[Decimal] = None


class EquipmentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    equip_name: Optional[str] = None
    status: Optional[str] = None
    oee_pct: Optional[float] = None
    unit_cost_cny: Optional[Decimal] = None


class WorkOrder(BaseModel):
    wo_id: str
    equip_id: str
    severity: Optional[str] = None


class AggStatusRow(BaseModel):
    status: str
    total_asset_value: Decimal
    equip_count: int


class DispatchResult(BaseModel):
    dispatched: bool
    work_order_id: str = Field(alias="workOrderId")


class DispatchInput(BaseModel):
    priority: str
    reason: str
    budget_limit_cny: Optional[Decimal] = None


# ==================== 1. Auth / TokenProvider ====================


def test_pat_and_service_principal_token_provider_cache_refresh_and_concurrency():
    with pytest.raises(ValueError):
        PatTokenProvider("")

    pat = PatTokenProvider("  pat-secret-123  ")
    assert isinstance(pat, TokenProvider)
    assert pat.get_token() == "pat-secret-123"

    now_box = [1000.0]
    token_calls: List[Dict[str, Any]] = []

    def oauth_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://auth.local/oauth/token":
            token_calls.append(
                {
                    "content_type": request.headers.get("content-type"),
                    "tenant_id": request.headers.get("x-tenant-id"),
                    "body": request.content.decode("utf-8"),
                }
            )
            idx = len(token_calls)
            if idx == 1:
                return httpx.Response(
                    200,
                    json={"access_token": "sp-tok-1", "token_type": "Bearer", "expires_in": 120},
                )
            return httpx.Response(
                200,
                json={"code": 200, "data": {"access_token": f"sp-tok-{idx}", "expires_in": 120}},
            )
        if request.url.path == "/api/v1/ontology/query":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [{"equip_id": "EQ-1", "status": "RUNNING"}],
                        "page": {"total": 1, "current": 1, "size": 20},
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(oauth_handler))
    sp = ServicePrincipalTokenProvider(
        "http://auth.local/oauth/token",
        "svc-client-1",
        "svc-secret-xyz",
        scope="ontology:read ontology:write",
        tenant_id="tenant-9",
        refresh_skew_seconds=30.0,
        http_client=http_client,
        clock=lambda: now_box[0],
    )
    assert isinstance(sp, TokenProvider)

    # Concurrent calls only trigger a single token fetch
    with ThreadPoolExecutor(max_workers=8) as pool:
        tokens = list(pool.map(lambda _: sp.get_token(), range(16)))
    assert all(t == "sp-tok-1" for t in tokens)
    assert len(token_calls) == 1
    assert "application/x-www-form-urlencoded" in (token_calls[0]["content_type"] or "")
    assert "grant_type=client_credentials" in token_calls[0]["body"]
    assert "client_id=svc-client-1" in token_calls[0]["body"]
    assert "client_secret=svc-secret-xyz" in token_calls[0]["body"]
    assert "scope=ontology%3Aread+ontology%3Awrite" in token_calls[0]["body"]
    assert token_calls[0]["tenant_id"] == "tenant-9"

    # Still cached before expiry - skew (1000 + 90 = 1090)
    now_box[0] = 1089.0
    assert sp.get_token() == "sp-tok-1"
    assert len(token_calls) == 1

    # Auto-refreshes at expiry - skew
    now_box[0] = 1090.0
    assert sp.get_token() == "sp-tok-2"
    assert len(token_calls) == 2

    # Manual invalidate forces refresh immediately
    sp.invalidate()
    assert sp.get_token() == "sp-tok-3"
    assert len(token_calls) == 3

    # LoambaseClient works with token_provider + extra_headers + per_request_headers
    seen_headers: List[Dict[str, str]] = []

    def api_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json={"code": 200, "data": {"ok": True}})

    api_client = LoambaseClient(
        "http://api.local",
        tenant_id="tenant-9",
        workspace_id="ws-9",
        token_provider=sp,
        extra_headers={"X-App-Source": "py-test", "X-Override": "default"},
        http_client=httpx.Client(transport=httpx.MockTransport(api_handler)),
    )
    res = api_client._request_json(
        "GET",
        "/api/v1/ping",
        per_request_headers={"X-Override": "custom", "Idempotency-Key": "idem-1"},
    )
    assert res == {"ok": True}
    assert seen_headers[0]["authorization"] == "Bearer sp-tok-3"
    assert seen_headers[0]["x-app-source"] == "py-test"
    assert seen_headers[0]["x-override"] == "custom"
    assert seen_headers[0]["idempotency-key"] == "idem-1"


def test_service_principal_error_handling():
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"code": "UNAUTHORIZED", "message": "Invalid client credentials", "traceId": "tr-auth-401"},
        )

    sp = ServicePrincipalTokenProvider(
        "http://auth.local/oauth/token",
        "bad-id",
        "bad-secret",
        http_client=httpx.Client(transport=httpx.MockTransport(err_handler)),
    )
    with pytest.raises(LoambaseApiError) as exc_info:
        sp.get_token()
    assert exc_info.value.status_code == 401
    assert exc_info.value.code == "UNAUTHORIZED"
    assert exc_info.value.trace_id == "tr-auth-401"


# ==================== 2. ObjectSet Pagination, CLS, Count, Aggregate, Traverse ====================


def test_object_set_fetch_page_cls_formatting_get_first_count():
    captured: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured.append(body)
        if body.get("primaryKeyValue") == "EQ-MISSING":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"records": [], "page": {"total": 0, "current": 1, "size": 1}}},
            )
        if body.get("page", {}).get("countTotal") is True:
            return httpx.Response(
                200,
                json={"code": 200, "data": {"records": [], "page": {"total": 42, "current": 1, "size": 1}}},
            )
        return httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "records": [
                        {
                            "equip_id": "EQ-001",
                            "equip_name": "CNC-1",
                            "status": "RUNNING",
                            "owner_phone": "***",
                            "operator_id_card": None,
                        }
                    ],
                    "page": {"total": 25, "current": 1, "size": 10},
                    "maskedProperties": {
                        "owner_phone": "MASK",
                        "operator_id_card": "REDACT",
                        "owner_email": "HASH",
                    },
                    "warnings": ["PII columns masked by CLS policy"],
                },
            },
        )

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    equip_set = ObjectSet(client, "tck_equipment", Equipment)

    page = equip_set.filter(FilterExpr.eq("status", "RUNNING")).select("equip_id", "owner_phone").limit(10).offset(0).fetch_page()
    assert isinstance(page, PageResult)
    assert len(page.records) == 1
    assert page.records[0].equip_id == "EQ-001"
    assert page.total == 25
    assert page.current == 1
    assert page.size == 10
    assert page.has_next_page is True
    assert page.masked_properties["owner_phone"] == "MASK"
    assert page.warnings == ["PII columns masked by CLS policy"]
    assert captured[0]["projection"] == {"propertyApiNames": ["equip_id", "owner_phone"]}

    # CLS-safe format_field
    assert page.format_field("***", "owner_phone") == "•••"
    assert page.format_field("13800138001", "owner_phone") == "•••"
    assert page.format_field(None, "operator_id_card") == "•••"
    assert page.format_field("sha256:abcdef", "owner_email") == "sha256:abcdef"
    assert page.format_field(None, "equip_name") == "—"
    assert page.format_field(float("nan"), "oee_pct") == "—"
    assert page.format_field("***", "unlisted_masked_col") == "•••"
    assert page.format_field("CNC-1", "equip_name") == "CNC-1"

    # get / first / count
    found = equip_set.get("EQ-001")
    assert found is not None and found.equip_id == "EQ-001"
    assert captured[1]["primaryKeyValue"] == "EQ-001"

    missing = equip_set.get("EQ-MISSING")
    assert missing is None

    first_item = equip_set.first()
    assert first_item is not None and first_item.equip_id == "EQ-001"

    total = equip_set.filter(FilterExpr.eq("status", "RUNNING")).count()
    assert total == 42


def test_object_set_aggregate_and_traverse():
    captured: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured.append(body)
        if "aggregations" in body:
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [
                            {"status": "RUNNING", "total_asset_value": "1250000.75", "equip_count": 3},
                            {"status": "FAULT", "total_asset_value": "860000.25", "equip_count": 1},
                        ],
                        "page": {"total": 2, "current": 1, "size": 20},
                    },
                },
            )
        if "joins" in body:
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [
                            {
                                "equip_id": "EQ-001",
                                "inspection_photos": ["photo-1", "photo-2"],
                                "equipment_work_orders": [
                                    {"wo_id": "WO-1001", "equip_id": "EQ-001", "severity": "HIGH"},
                                    {"wo_id": "WO-1002", "equip_id": "EQ-001", "severity": "LOW"},
                                ],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    equip_set = ObjectSet(client, "tck_equipment", Equipment)

    # Test all AggregateSpec factories
    all_specs = [
        AggregateSpec.count("equip_id", "equip_count"),
        AggregateSpec.sum("unit_cost_cny", "total_asset_value"),
        AggregateSpec.avg("oee_pct", "avg_oee"),
        AggregateSpec.min("oee_pct", "min_oee"),
        AggregateSpec.max("oee_pct", "max_oee"),
        AggregateSpec.count_distinct("line_no", "lines"),
        AggregateSpec.p50("oee_pct", "p50_oee"),
        AggregateSpec.p90("oee_pct", "p90_oee"),
        AggregateSpec.p95("oee_pct", "p95_oee"),
        AggregateSpec.stddev("oee_pct", "std_oee"),
        AggregateSpec.metric("total_asset_value"),
    ]
    assert [s.to_wire().get("operator") for s in all_specs[:10]] == [
        "COUNT", "SUM", "AVG", "MIN", "MAX", "COUNT_DISTINCT", "P50", "P90", "P95", "STDDEV"
    ]
    assert all_specs[10].to_wire() == {"metricApiName": "total_asset_value", "alias": "total_asset_value"}

    agg_res = equip_set.aggregate(
        [
            AggregateSpec.sum("unit_cost_cny", "total_asset_value"),
            AggregateSpec.count("equip_id", "equip_count"),
        ],
        group_by=["status"],
        row_model=AggStatusRow,
    )
    assert len(agg_res.records) == 2
    assert isinstance(agg_res.records[0], AggStatusRow)
    assert agg_res.records[0].total_asset_value == Decimal("1250000.75")
    assert captured[0]["groupBy"] == [{"propertyApiName": "status"}]
    assert captured[0]["aggregations"] == captured[0]["aggregates"]

    # Traverse with target_model + target_filter + pagination
    trav_res = equip_set.traverse(
        "equipment_work_orders",
        "EQ-001",
        target_model=WorkOrder,
        target_filter=FilterExpr.eq("severity", "HIGH"),
        limit=10,
        offset=0,
    )
    assert len(trav_res.records) == 2
    assert isinstance(trav_res.records[0], WorkOrder)
    assert trav_res.records[0].wo_id == "WO-1001"
    assert captured[1]["primaryKeyValue"] == "EQ-001"
    assert captured[1]["joins"][0]["linkName"] == "equipment_work_orders"
    assert captured[1]["joins"][0]["filters"] == {
        "logicOperator": "AND",
        "conditions": [{"propertyApiName": "severity", "operator": "EQUALS", "value": "HIGH"}],
    }


# ==================== 3. Direct CRUD, BatchWrite & Link/Unlink ====================


def test_direct_crud_partial_patch_batch_write_and_links():
    captured: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        captured.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": body,
                "idem": request.headers.get("idempotency-key"),
            }
        )
        # Create -> nested {objectName: {...}} snapshot + ruleDecision
        if request.method == "POST" and request.url.path == "/api/v1/ontology/objects/tck_equipment":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "affectedRows": 1,
                        "snapshot": {
                            "tck_equipment": {
                                "equip_id": "EQ-NEW",
                                "equip_name": "New CNC",
                                "status": "RUNNING",
                                "unit_cost_cny": "500000.25",
                            }
                        },
                        "ruleDecision": {"outcome": "WARN", "rule": "budget_check"},
                    },
                },
            )
        # Update -> nested {"default": {...}} snapshot
        if request.method == "PUT" and request.url.path == "/api/v1/ontology/objects/tck_equipment/EQ-NEW":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "affectedRows": 1,
                        "snapshot": {"default": {"equip_id": "EQ-NEW", "status": "IDLE"}},
                    },
                },
            )
        # Upsert -> flat snapshot
        if request.method == "POST" and request.url.path == "/api/v1/ontology/objects/tck_equipment/upsert":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "affectedRows": 1,
                        "snapshot": {"equip_id": "EQ-UP", "equip_name": "Upserted"},
                    },
                },
            )
        # Delete
        if request.method == "DELETE" and request.url.path == "/api/v1/ontology/objects/tck_equipment/EQ-DEL":
            return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1}})
        # Batch write
        if request.method == "POST" and request.url.path == "/api/v1/ontology/objects/tck_equipment:batch-write":
            mode = body["mode"]
            if body["atomic"] is False:
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "mode": mode,
                            "atomic": False,
                            "totalCount": 2,
                            "succeededCount": 1,
                            "failedCount": 1,
                            "results": [
                                {
                                    "index": 0,
                                    "primaryKey": "EQ-1",
                                    "ok": True,
                                    "affectedRows": 1,
                                    "snapshot": {"equip_id": "EQ-1", "status": "IDLE"},
                                },
                                {
                                    "index": 1,
                                    "primaryKey": "EQ-BAD",
                                    "ok": False,
                                    "affectedRows": 0,
                                    "errorCode": "NOT_FOUND",
                                    "errorMessage": "Object EQ-BAD not found",
                                },
                            ],
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "mode": mode,
                        "atomic": True,
                        "totalCount": len(body["items"]),
                        "succeededCount": len(body["items"]),
                        "failedCount": 0,
                        "results": [
                            {
                                "index": i,
                                "primaryKey": item.get("primaryKeyValue") or f"EQ-{i}",
                                "ok": True,
                                "affectedRows": 1,
                                "snapshot": item.get("propertiesByPropertyApiName") or {},
                            }
                            for i, item in enumerate(body["items"])
                        ],
                    },
                },
            )
        # Link / Unlink
        if request.url.path == "/api/v1/ontology/objects/tck_equipment/EQ-001/links/equipment_work_orders":
            return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1}})
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    equip_set = ObjectSet(client, "tck_equipment", Equipment)

    # 1. Create
    created = equip_set.create(
        EquipmentCreate(equip_id="EQ-NEW", equip_name="New CNC", unit_cost_cny=Decimal("500000.25")),
        idempotency_key="idem-create-1",
    )
    assert isinstance(created, MutationResult)
    assert created.affected_rows == 1
    assert isinstance(created.snapshot, Equipment)
    assert created.snapshot.equip_id == "EQ-NEW"
    assert created.snapshot.unit_cost_cny == Decimal("500000.25")
    assert created.rule_decision == {"outcome": "WARN", "rule": "budget_check"}
    assert captured[0]["idem"] == "idem-create-1"
    assert captured[0]["body"]["propertiesByPropertyApiName"] == {
        "equip_id": "EQ-NEW",
        "equip_name": "New CNC",
        "unit_cost_cny": "500000.25",
    }

    # 2. Partial Update — CRITICAL: unset fields MUST NOT be sent as null!
    patch = EquipmentUpdate(status="IDLE")
    updated = equip_set.update("EQ-NEW", patch, idempotency_key="idem-upd-1")
    assert updated.affected_rows == 1
    assert updated.snapshot is not None and updated.snapshot.status == "IDLE"
    assert captured[1]["body"] == {
        "objectName": "tck_equipment",
        "primaryKeyValue": "EQ-NEW",
        "updatesByPropertyApiName": {"status": "IDLE"},
    }
    assert "equip_name" not in captured[1]["body"]["updatesByPropertyApiName"]
    assert "oee_pct" not in captured[1]["body"]["updatesByPropertyApiName"]

    # 3. Upsert — auto-extracts primaryKeyValue from Equipment.PRIMARY_KEY ("equip_id")
    upserted = equip_set.upsert(EquipmentCreate(equip_id="EQ-UP", equip_name="Upserted"))
    assert upserted.snapshot is not None and upserted.snapshot.equip_id == "EQ-UP"
    assert captured[2]["body"]["primaryKeyValue"] == "EQ-UP"

    # 4. Delete (soft + hard)
    deleted_soft = equip_set.delete("EQ-DEL")
    assert deleted_soft.affected_rows == 1
    assert captured[3]["body"] is None

    deleted_hard = equip_set.delete("EQ-DEL", hard_delete=True, idempotency_key="idem-del-1")
    assert deleted_hard.affected_rows == 1
    assert captured[4]["body"] == {
        "objectName": "tck_equipment",
        "primaryKeyValue": "EQ-DEL",
        "hardDelete": True,
    }

    # 5. Batch create (atomic=True)
    b_create = equip_set.batch_create(
        [
            EquipmentCreate(equip_id="EQ-1", equip_name="A"),
            EquipmentCreate(equip_id="EQ-2", equip_name="B"),
        ]
    )
    assert isinstance(b_create, BatchWriteResult)
    assert b_create.mode == "CREATE"
    assert b_create.atomic is True
    assert b_create.total_count == 2
    assert b_create.succeeded_count == 2
    assert b_create.failed_count == 0

    # 6. Batch upsert auto-extracts PK
    b_upsert = equip_set.batch_upsert([EquipmentCreate(equip_id="EQ-U1", equip_name="U1")])
    assert captured[6]["body"]["items"][0]["primaryKeyValue"] == "EQ-U1"
    assert b_upsert.succeeded_count == 1

    # 7. Batch update (partial-success atomic=False + exclude_unset=True!)
    b_upd = equip_set.batch_update(
        [
            ("EQ-1", EquipmentUpdate(status="IDLE")),
            BatchWriteItem(primary_key_value="EQ-BAD", properties=EquipmentUpdate(oee_pct=91.5)),
        ],
        atomic=False,
        idempotency_key="idem-batch-upd",
    )
    assert captured[7]["body"]["atomic"] is False
    assert captured[7]["body"]["items"] == [
        {"primaryKeyValue": "EQ-1", "propertiesByPropertyApiName": {"status": "IDLE"}},
        {"primaryKeyValue": "EQ-BAD", "propertiesByPropertyApiName": {"oee_pct": 91.5}},
    ]
    assert b_upd.total_count == 2
    assert b_upd.succeeded_count == 1
    assert b_upd.failed_count == 1
    assert b_upd.results[0].ok is True and b_upd.results[0].snapshot is not None
    assert b_upd.results[1].ok is False
    assert b_upd.results[1].error_code == "NOT_FOUND"
    assert b_upd.results[1].error_message == "Object EQ-BAD not found"

    # 8. Batch delete
    b_del = equip_set.batch_delete(["EQ-1", "EQ-2"], hard_delete=True)
    assert captured[8]["body"] == {
        "objectName": "tck_equipment",
        "mode": "DELETE",
        "atomic": True,
        "hardDelete": True,
        "items": [{"primaryKeyValue": "EQ-1"}, {"primaryKeyValue": "EQ-2"}],
    }
    assert b_del.succeeded_count == 2

    # 9. Link & Unlink
    lnk = equip_set.link("EQ-001", "equipment_work_orders", "WO-1001")
    assert lnk.affected_rows == 1
    assert captured[9]["method"] == "POST"
    assert captured[9]["body"] == {"targetPrimaryKey": "WO-1001"}

    unlnk = equip_set.unlink("EQ-001", "equipment_work_orders", "WO-1001")
    assert unlnk.affected_rows == 1
    assert captured[10]["method"] == "DELETE"
    assert captured[10]["body"] == {"targetPrimaryKey": "WO-1001"}


# ==================== 4. Metrics ====================


def test_metrics_base_derived_fallback_and_property():
    captured: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/v1/ontology/query":
            aggs = body.get("aggregations") or []
            if aggs and aggs[0].get("metricApiName") == "auto_derived_metric":
                return httpx.Response(
                    400,
                    json={"code": "DERIVED_METRIC_UNSUPPORTED", "message": "Derived metric requires dashboard engine"},
                )
            if aggs and aggs[0].get("propertyApiName") == "oee_pct":
                return httpx.Response(
                    200,
                    json={"code": 200, "data": {"records": [{"p95_oee_pct": 92.4}]}},
                )
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [
                            {"status": "RUNNING", "total_asset_value": "1250000.75", "equip_count": 1},
                        ],
                        "maskedProperties": {"owner_phone": "MASK"},
                        "warnings": ["approx"],
                    },
                },
            )
        if request.url.path == "/api/v1/view-runtime/dashboard/query":
            mq = body["metricQueries"]["m"]
            if mq["metricApiName"] == "broken_metric":
                return httpx.Response(200, json={"code": 200, "data": {"errors": {"m": "Division by zero"}}})
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "results": {
                            "m": {
                                "value": 74.85,
                                "rows": [{"avg_oee_pct": 74.85}],
                            }
                        }
                    },
                },
            )
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # BASE metric
    base_res = client.metrics.evaluate_base(
        "tck_equipment",
        "total_asset_value",
        filters=FilterExpr.eq("status", "RUNNING"),
        group_by=["status"],
    )
    assert isinstance(base_res, MetricResult)
    assert base_res.float_value == 1250000.75
    assert base_res.decimal_value == Decimal("1250000.75")
    assert base_res.masked_properties == {"owner_phone": "MASK"}
    assert base_res.warnings == ["approx"]
    decoded = base_res.decode_rows(AggStatusRow)
    assert len(decoded) == 1 and decoded[0].status == "RUNNING"

    # Explicit DERIVED metric routes straight to dashboard engine
    derived_res = client.metrics.evaluate(
        "tck_equipment",
        "avg_oee_pct",
        metric_type="DERIVED",
        filters=FilterExpr.eq("status", "RUNNING") & FilterExpr.gte("oee_pct", 60),
        group_by=["status"],
        time_range={"targetPropertyApiName": "last_heartbeat_at", "start": "2026-01-01", "end": "2026-12-31"},
    )
    assert derived_res.float_value == 74.85
    assert captured[1]["path"] == "/api/v1/view-runtime/dashboard/query"
    mq = captured[1]["body"]["metricQueries"]["m"]
    assert mq["filters"] == [
        {"field": "status", "operator": "EQUALS", "value": "RUNNING"},
        {"field": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 60},
    ]
    assert mq["timeRange"] == {"field": "last_heartbeat_at", "start": "2026-01-01", "end": "2026-12-31"}

    # Auto-fallback when metric_type omitted and unified query rejects derived metric
    fb_res = client.metrics.evaluate("tck_equipment", "auto_derived_metric")
    assert fb_res.float_value == 74.85
    assert captured[2]["path"] == "/api/v1/ontology/query"
    assert captured[3]["path"] == "/api/v1/view-runtime/dashboard/query"

    # Ad-hoc property evaluation
    prop_res = client.metrics.evaluate_property("tck_equipment", "oee_pct", "p95")
    assert prop_res.float_value == 92.4

    # Dashboard errors map raises LoambaseApiError
    with pytest.raises(LoambaseApiError, match="Division by zero"):
        client.metrics.evaluate_derived("tck_equipment", "broken_metric")


# ==================== 5. Actions 2PC + ActionPlan ====================


def test_actions_2pc_lifecycle_runs_and_stage_plan():
    captured: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        captured.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.url.params),
                "body": body,
                "idem": request.headers.get("idempotency-key"),
            }
        )
        p = request.url.path
        if p.endswith("/validate"):
            return httpx.Response(200, json={"code": 200, "data": {"action_run_id": "run-val", "status": "PENDING", "trace_id": "tr-1"}})
        if p.endswith("/dry-run"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "action_run_id": "run-dry",
                        "status": "DRY_RUN",
                        "dry_run": True,
                        "dry_run_result": {"changes": [{"field": "status", "after": "IDLE"}]},
                    },
                },
            )
        if p.endswith("/stage"):
            return httpx.Response(200, json={"code": 200, "data": {"action_run_id": "run-stg", "status": "STAGED", "stage_id": "stg-1"}})
        if p.endswith("/run"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "action_run_id": "run-exec",
                        "status": "SUCCESS",
                        "result_json": {"dispatched": True, "workOrderId": "WO-99"},
                    },
                },
            )
        if p == "/api/v1/actions/runs/run-stg/commit":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"action_run_id": "run-stg", "status": "COMMITTED", "result_json": {"dispatched": True, "workOrderId": "WO-88"}}},
            )
        if p == "/api/v1/actions/runs/run-stg/rollback":
            return httpx.Response(200, json={"code": 200, "data": {"action_run_id": "run-stg", "status": "ROLLED_BACK"}})
        if p == "/api/v1/actions/runs/run-exec":
            return httpx.Response(200, json={"code": 200, "data": {"status": "SUCCESS", "result_json": {"dispatched": True, "workOrderId": "WO-99"}}})
        if p == "/api/v1/actions/runs":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"records": [{"action_run_id": "run-exec", "status": "SUCCESS"}], "total": 1, "current": 1, "size": 20}},
            )
        if p == "/api/v1/actions/stage-plan":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "stageId": "plan:abc",
                        "planName": "Rebalance Plan A",
                        "status": "STAGED",
                        "actionCount": 1,
                        "runIds": ["run-p1"],
                        "runs": [{"action_run_id": "run-p1", "status": "STAGED"}],
                        "combinedDiffPreview": [{"field": "status", "after": "IDLE"}],
                        "impactPreview": {"oeeDelta": 4.2},
                        "warnings": ["minor"],
                    },
                },
            )
        if p == "/api/v1/actions/stage-plan/plan:abc/commit":
            assert b"plan%3Aabc" in request.url.raw_path
            return httpx.Response(200, json={"code": 200, "data": {"stageId": "plan:abc", "status": "COMMITTED", "actionCount": 1, "runIds": ["run-p1"]}})
        if p == "/api/v1/actions/stage-plan/plan:abc/rollback":
            assert b"plan%3Aabc" in request.url.raw_path
            return httpx.Response(200, json={"code": 200, "data": {"stageId": "plan:abc", "status": "ROLLED_BACK", "actionCount": 1, "runIds": ["run-p1"]}})
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    inp = DispatchInput(priority="P1", reason="Overheat", budget_limit_cny=Decimal("5000.00"))
    v = client.actions.validate("tck_equipment", "dispatch_maintenance", inp, primary_key_value="EQ-001")
    assert isinstance(v, ActionResult) and v.success is True and v.staged is False and v.run_id == "run-val"
    assert captured[0]["idem"] == captured[0]["body"]["idempotencyKey"]
    assert captured[0]["body"]["input"] == {"priority": "P1", "reason": "Overheat", "budget_limit_cny": "5000.00"}

    d = client.actions.dry_run("tck_equipment", "dispatch_maintenance", inp, primary_key_value="EQ-001")
    assert d.dry_run is True and d.success is True and d.diff_preview == {"changes": [{"field": "status", "after": "IDLE"}]}
    assert captured[1]["body"]["dryRun"] is True

    s = client.actions.stage("tck_equipment", "dispatch_maintenance", inp, primary_key_value="EQ-001", purpose="Safety check")
    assert s.staged is True and s.stage_id == "stg-1" and captured[2]["body"]["purpose"] == "Safety check"

    e = client.actions.run("tck_equipment", "dispatch_maintenance", inp, primary_key_values=["EQ-001", "EQ-002"])
    assert e.success is True
    decoded = e.decode_result(DispatchResult)
    assert decoded.dispatched is True and decoded.work_order_id == "WO-99"
    assert captured[3]["body"]["primaryKeyValues"] == ["EQ-001", "EQ-002"]

    c = client.actions.commit("run-stg")
    assert c.success is True and c.status == "COMMITTED"
    assert c.decode_result(DispatchResult).work_order_id == "WO-88"

    rb = client.actions.rollback("run-stg")
    assert rb.status == "ROLLED_BACK"

    st = client.actions.get_run_status("run-exec")
    assert st.run_id == "run-exec" and st.status == "SUCCESS"

    runs_page = client.actions.list_runs(object_name="tck_equipment", status="SUCCESS")
    assert runs_page.total == 1 and runs_page.records[0]["action_run_id"] == "run-exec"
    assert captured[7]["query"]["objectName"] == "tck_equipment"

    plan = client.actions.stage_plan(
        [{"object_name": "tck_equipment", "action_name": "dispatch_maintenance", "primary_key_value": "EQ-001", "input": inp}],
        plan_name="Rebalance Plan A",
        impact_preview={"oeeDelta": 4.2},
    )
    assert isinstance(plan, ActionStagePlanResult)
    assert plan.stage_id == "plan:abc" and plan.action_count == 1 and plan.run_ids == ["run-p1"]
    assert plan.runs[0].staged is True and plan.impact_preview == {"oeeDelta": 4.2}

    committed_plan = client.actions.commit_plan("plan:abc")
    assert committed_plan.status == "COMMITTED"

    rolled_plan = client.actions.rollback_plan("plan:abc", reason="Superseded")
    assert rolled_plan.status == "ROLLED_BACK"
    assert captured[10]["query"] == {"reason": "Superseded"}


# ==================== 6. Enterprise Tier 2 Modules ====================


def test_tier2_decision_workflow_media_permissions_and_advanced_queries():
    captured: List[Dict[str, Any]] = []
    perm_calls = [0]
    put_received: List[Dict[str, Any]] = []

    file_bytes = b"hello-loambase-media-payload"
    expected_sha256 = hashlib.sha256(file_bytes).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://storage.local/upload/asset-1":
            put_received.append({"content": request.content, "headers": dict(request.headers)})
            return httpx.Response(200)

        body = json.loads(request.content.decode()) if request.content else None
        captured.append({"method": request.method, "path": request.url.path, "query": dict(request.url.params), "body": body})
        p = request.url.path

        if p == "/api/v1/ontology/decision-models/equip_overheat_guard:evaluate":
            return httpx.Response(200, json={"code": 200, "data": {"decision": "STOP", "score": 95}})
        if p == "/api/v1/ontology/decision-models/equip_overheat_guard:evaluate-batch":
            return httpx.Response(200, json={"code": 200, "data": {"results": [{"decision": "PASS"}]}})
        if p == "/api/v1/workflows/instances":
            return httpx.Response(200, json={"code": 200, "data": {"instanceId": "wf-1", "status": "RUNNING"}})
        if p == "/api/v1/workflows/instances/wf-1":
            return httpx.Response(200, json={"code": 200, "data": {"instanceId": "wf-1", "status": "WAITING_TASK"}})
        if p == "/api/v1/workflows/tasks":
            return httpx.Response(200, json={"code": 200, "data": {"records": [{"taskId": "t-1", "status": "OPEN"}]}})
        if p == "/api/v1/workflows/tasks/t-1/complete":
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "t-1", "status": "COMPLETED"}})
        if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-001/media":
            return httpx.Response(200, json={"code": 200, "data": [{"assetId": "asset-1", "fileName": "manual.pdf"}]})
        if p == "/api/v1/media/asset-1/stream-url":
            return httpx.Response(200, json={"code": 200, "data": {"assetId": "asset-1", "url": "http://storage.local/stream/asset-1"}})
        if p == "/api/v1/media/upload:prepare":
            if body.get("fileName") == "dup.pdf":
                return httpx.Response(200, json={"code": 200, "data": {"assetId": "asset-dup", "bindingId": "bind-dup", "deduplicated": True}})
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "assetId": "asset-1",
                        "deduplicated": False,
                        "uploadUrl": "http://storage.local/upload/asset-1",
                        "requiredHeaders": {"X-Amz-Meta-Tenant": "tenant-1"},
                    },
                },
            )
        if p == "/api/v1/media/asset-1:commit":
            return httpx.Response(200, json={"code": 200, "data": {"assetId": "asset-1", "ingestionStatus": "INDEXED"}})
        if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-001/media/bind-1":
            return httpx.Response(200, json={"code": 200, "data": None})
        if p == "/api/v1/access-control/my-permissions":
            perm_calls[0] += 1
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "workspaceId": "ws-1",
                        "permissions": {"OBJECT": {"tck_equipment": ["READ", "WRITE"]}},
                        "globalRoles": ["MEMBER"] if perm_calls[0] == 1 else ["WS_ADMIN"],
                    },
                },
            )
        if p == "/api/v1/ontology/query:batch":
            return httpx.Response(200, json={"code": 200, "data": {"results": {"q1": {"ok": True}}}})
        if p == "/api/v1/ontology/query:facets":
            return httpx.Response(200, json={"code": 200, "data": {"facets": {"status": [{"value": "RUNNING", "count": 5}]}}})
        if p == "/api/v1/ontology/query/explain":
            return httpx.Response(200, json={"code": 200, "data": {"pushdown": True, "maskedColumns": ["owner_phone"]}})
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", workspace_id="ws-1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # Decision
    assert client.decision.evaluate("equip_overheat_guard", {"temp": 95})["decision"] == "STOP"
    assert client.decision.evaluate_batch("equip_overheat_guard", {"items": [{"temp": 40}]})["results"][0]["decision"] == "PASS"

    # Workflow
    assert client.workflow.start("maint_8d", {"equipId": "EQ-001"})["instanceId"] == "wf-1"
    assert client.workflow.get_instance("wf-1")["status"] == "WAITING_TASK"
    assert client.workflow.list_tasks({"status": "OPEN"})[0]["taskId"] == "t-1"
    assert client.workflow.complete_task("t-1", {"approved": True})["status"] == "COMPLETED"

    # Media: list, stream_url, full 3-step upload, deduplicated upload, unbind
    assert client.media.list("tck_equipment", "EQ-001", property_api_name="manual_doc")[0]["assetId"] == "asset-1"
    assert client.media.get_stream_url("asset-1")["url"] == "http://storage.local/stream/asset-1"

    uploaded = client.media.upload(
        "tck_equipment",
        "EQ-001",
        "manual_doc",
        "manual.pdf",
        file_bytes,
        "application/pdf",
        caption="SOP v2",
        sync_index=True,
    )
    assert uploaded["assetId"] == "asset-1" and uploaded["ingestionStatus"] == "INDEXED"
    assert len(put_received) == 1
    assert put_received[0]["content"] == file_bytes
    assert put_received[0]["headers"]["x-amz-meta-tenant"] == "tenant-1"
    assert put_received[0]["headers"]["content-type"] == "application/pdf"
    prep_call = [c for c in captured if c["path"] == "/api/v1/media/upload:prepare"][0]
    assert prep_call["body"]["contentSha256"] == expected_sha256
    assert prep_call["body"]["sourceChannel"] == "SDK_PYTHON"

    # Deduplicated fast-path skips PUT and commit
    dedup = client.media.upload("tck_equipment", "EQ-001", "manual_doc", "dup.pdf", file_bytes, "application/pdf")
    assert dedup["deduplicated"] is True and dedup["bindingId"] == "bind-dup"
    assert len(put_received) == 1  # No second PUT

    client.media.unbind("tck_equipment", "EQ-001", "bind-1")

    # Permissions (TTL cached, invalidate, admin override)
    assert client.permissions.can("OBJECT", "tck_equipment", "READ") is True
    assert client.permissions.can("OBJECT", "tck_equipment", "DELETE") is False
    assert perm_calls[0] == 1  # cached!
    client.permissions.invalidate()
    assert client.permissions.can("OBJECT", "any_object", "DELETE") is True  # WS_ADMIN role!
    assert perm_calls[0] == 2

    # BatchQuery, Facets, Explain
    bq = client.batch_query({"q1": {"objectName": "tck_equipment"}}, fail_fast=True)
    assert bq["results"]["q1"]["ok"] is True
    fc = client.facets("tck_equipment", {"facets": [{"propertyApiName": "status"}]})
    assert fc["facets"]["status"][0]["value"] == "RUNNING"
    ex = client.explain({"objectName": "tck_equipment"})
    assert ex["pushdown"] is True
