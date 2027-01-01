from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, ClassVar, Dict, List, Literal, Optional

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from loambase_osdk import (
    ActionResult,
    AggregateSpec,
    ArrayField,
    AsyncLoambaseClient,
    AsyncObjectSet,
    AsyncPatTokenProvider,
    AsyncServicePrincipalTokenProvider,
    AsyncTokenProvider,
    BatchWriteItem,
    BooleanField,
    DateField,
    DecimalField,
    EnumField,
    ErrorContext,
    FilterExpr,
    FunctionRunResult,
    GeoPoint,
    GeoPointField,
    GeoShape,
    GeoShapeField,
    LoambaseApiError,
    LoambaseClient,
    MediaField,
    NumberField,
    ObjectSet,
    RequestContext,
    RequestHooks,
    ResponseContext,
    RetryConfig,
    SchemaVerificationResult,
    ServicePrincipalTokenProvider,
    SortSpec,
    StringField,
    StructField,
    TimeSeriesField,
    _DictCompatModel,
    compute_schema_fingerprint,
    generate_traceparent,
)


class StatusEnum(str, Enum):
    RUNNING = "RUNNING"
    IDLE = "IDLE"
    FAULT = "FAULT"


class PlainEnum(Enum):
    HIGH = "HIGH"
    LOW = "LOW"


class BoundEquipment(_DictCompatModel):
    OBJECT_NAME: ClassVar[str] = "tck_equipment"
    PRIMARY_KEY: ClassVar[str] = "equip_id"
    _client: Any = PrivateAttr(default=None)

    equip_id: str
    status: Optional[str] = None
    oee_pct: Optional[float] = None


class BoundWorkOrder(_DictCompatModel):
    OBJECT_NAME: ClassVar[str] = "tck_work_order"
    PRIMARY_KEY: ClassVar[str] = "wo_id"
    _client: Any = PrivateAttr(default=None)

    wo_id: str
    equip_id: Optional[str] = None
    severity: Optional[str] = None


class EquipmentCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equip_id: str
    status: Optional[str] = None


class EquipmentPatchPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Optional[str] = None
    oee_pct: Optional[float] = None


class RiskScoreOutput(_DictCompatModel):
    risk_score: float = Field(alias="riskScore")
    level: str


class BoundWorkOrderSet(ObjectSet[BoundWorkOrder]):
    pass


class AsyncBoundWorkOrderSet(AsyncObjectSet[BoundWorkOrder]):
    pass


# ==================== 1. Typed Property Predicates (fields.py) & &/|/~ ====================


def test_typed_property_predicates_all_11_descriptors_and_boolean_operators():
    name_f = StringField("equip_name")
    status_f: EnumField[Literal["RUNNING", "IDLE", "FAULT"]] = EnumField("status")
    oee_f = NumberField("oee_pct")
    cost_f = DecimalField("unit_cost_cny")
    crit_f = BooleanField("is_critical")
    date_f = DateField("commissioned_date")
    tags_f = ArrayField("tags")
    spec_f = StructField("spec_payload")
    loc_f = GeoPointField("location_point")
    zone_f = GeoShapeField("safety_zone")
    media_f = MediaField("manual_doc")
    ts_f = TimeSeriesField("spindle_temp_ts")

    # StringField
    assert (name_f == "CNC-1").to_wire() == {"propertyApiName": "equip_name", "operator": "EQUALS", "value": "CNC-1"}
    assert (name_f != "OLD").to_wire() == {"propertyApiName": "equip_name", "operator": "NOT_EQUALS", "value": "OLD"}
    assert name_f.eq("A").to_wire()["operator"] == "EQUALS"
    assert name_f.ne("B").to_wire()["operator"] == "NOT_EQUALS"
    assert name_f.in_(["A", "B"]).to_wire() == {"propertyApiName": "equip_name", "operator": "IN", "value": ["A", "B"]}
    assert name_f.not_in(["X"]).to_wire() == {"propertyApiName": "equip_name", "operator": "NOT_IN", "value": ["X"]}
    assert name_f.contains("CNC").to_wire()["operator"] == "CONTAINS"
    assert name_f.like("%CNC%").to_wire()["operator"] == "LIKE"
    assert name_f.ilike("%cnc%").to_wire()["operator"] == "ILIKE"
    assert name_f.starts_with("CNC").to_wire()["operator"] == "STARTS_WITH"
    assert name_f.ends_with("-1").to_wire()["operator"] == "ENDS_WITH"
    assert name_f.is_null().to_wire() == {"propertyApiName": "equip_name", "operator": "IS_NULL"}
    assert name_f.is_not_null().to_wire() == {"propertyApiName": "equip_name", "operator": "IS_NOT_NULL"}
    assert name_f.is_empty().to_wire() == {"propertyApiName": "equip_name", "operator": "IS_EMPTY"}
    assert name_f.is_not_empty().to_wire() == {"propertyApiName": "equip_name", "operator": "IS_NOT_EMPTY"}
    assert name_f.asc() == SortSpec("equip_name", "ASC")
    assert name_f.desc().to_wire() == {"propertyApiName": "equip_name", "direction": "DESC"}

    # EnumField unwraps both str-Enum and plain Enum
    assert (status_f == StatusEnum.RUNNING).to_wire() == {
        "propertyApiName": "status",
        "operator": "EQUALS",
        "value": "RUNNING",
    }
    assert (status_f != PlainEnum.LOW).to_wire() == {
        "propertyApiName": "status",
        "operator": "NOT_EQUALS",
        "value": "LOW",
    }
    assert status_f.in_([StatusEnum.RUNNING, StatusEnum.IDLE]).to_wire() == {
        "propertyApiName": "status",
        "operator": "IN",
        "value": ["RUNNING", "IDLE"],
    }
    assert status_f.not_in([StatusEnum.FAULT]).to_wire() == {
        "propertyApiName": "status",
        "operator": "NOT_IN",
        "value": ["FAULT"],
    }
    assert status_f.is_null().to_wire()["operator"] == "IS_NULL"
    assert status_f.is_not_null().to_wire()["operator"] == "IS_NOT_NULL"
    assert status_f.asc().to_wire() == {"propertyApiName": "status", "direction": "ASC"}

    # NumberField & DecimalField
    assert (oee_f == 80).to_wire()["operator"] == "EQUALS"
    assert (oee_f != 0).to_wire()["operator"] == "NOT_EQUALS"
    assert (oee_f > 75.5).to_wire() == {"propertyApiName": "oee_pct", "operator": "GREATER_THAN", "value": 75.5}
    assert (oee_f >= 80).to_wire() == {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 80}
    assert (oee_f < 95).to_wire()["operator"] == "LESS_THAN"
    assert (oee_f <= 100).to_wire()["operator"] == "LESS_OR_EQUALS"
    assert oee_f.in_([80, 90]).to_wire()["operator"] == "IN"
    assert oee_f.not_in([0]).to_wire()["operator"] == "NOT_IN"
    assert oee_f.desc().to_wire() == {"propertyApiName": "oee_pct", "direction": "DESC"}

    assert (cost_f >= Decimal("1000.50")).to_wire() == {
        "propertyApiName": "unit_cost_cny",
        "operator": "GREATER_OR_EQUALS",
        "value": "1000.50",
    }
    assert (cost_f < Decimal("5000.00")).to_wire()["value"] == "5000.00"
    assert cost_f.in_([Decimal("10.00"), "20.00"]).to_wire()["value"] == ["10.00", "20.00"]
    assert cost_f.not_in([Decimal("0")]).to_wire()["operator"] == "NOT_IN"
    assert cost_f.asc().to_wire() == {"propertyApiName": "unit_cost_cny", "direction": "ASC"}

    # BooleanField
    assert (crit_f == True).to_wire() == {"propertyApiName": "is_critical", "operator": "EQUALS", "value": True}  # noqa: E712
    assert (crit_f != False).to_wire() == {"propertyApiName": "is_critical", "operator": "NOT_EQUALS", "value": False}  # noqa: E712
    assert crit_f.is_null().to_wire()["operator"] == "IS_NULL"
    assert crit_f.is_not_null().to_wire()["operator"] == "IS_NOT_NULL"
    assert not hasattr(crit_f, "asc")

    # DateField accepts str, date, datetime
    assert (date_f >= date(2026, 1, 1)).to_wire() == {
        "propertyApiName": "commissioned_date",
        "operator": "GREATER_OR_EQUALS",
        "value": "2026-01-01",
    }
    dt = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    assert (date_f < dt).to_wire()["value"] == "2026-06-01T12:00:00+00:00"
    assert date_f.in_([date(2026, 1, 1), "2026-02-01"]).to_wire()["value"] == ["2026-01-01", "2026-02-01"]
    assert date_f.not_in(["2020-01-01"]).to_wire()["operator"] == "NOT_IN"
    assert date_f.desc().to_wire() == {"propertyApiName": "commissioned_date", "direction": "DESC"}

    # ArrayField & StructField
    assert tags_f.contains("bottleneck").to_wire() == {
        "propertyApiName": "tags",
        "operator": "CONTAINS",
        "value": "bottleneck",
    }
    assert tags_f.is_empty().to_wire()["operator"] == "IS_EMPTY"
    assert tags_f.is_not_empty().to_wire()["operator"] == "IS_NOT_EMPTY"
    assert spec_f.contains("spindle").to_wire()["operator"] == "CONTAINS"
    assert spec_f.like("%max%").to_wire()["operator"] == "LIKE"
    assert spec_f.ilike("%MAX%").to_wire()["operator"] == "ILIKE"
    assert spec_f.is_not_null().to_wire()["operator"] == "IS_NOT_NULL"

    # GeoPointField & GeoShapeField
    poly = GeoShape(type="Polygon", coordinates=[[[114.3, 30.5], [114.4, 30.5], [114.4, 30.6], [114.3, 30.5]]])
    assert loc_f.geo_bbox(114.2, 30.5, 114.4, 30.7).to_wire()["operator"] == "GEO_BBOX"
    assert loc_f.geo_within_distance(30.59, 114.30, 5000.0).to_wire()["operator"] == "GEO_WITHIN_DISTANCE"
    assert loc_f.geo_intersects(poly).to_wire()["operator"] == "GEO_INTERSECTS"
    assert zone_f.geo_bbox(114.2, 30.5, 114.4, 30.7).to_wire()["operator"] == "GEO_BBOX"
    assert zone_f.geo_contains_point(30.59, 114.30).to_wire()["operator"] == "GEO_CONTAINS_POINT"
    assert zone_f.geo_intersects(GeoPoint(coordinates=(114.3, 30.5))).to_wire()["operator"] == "GEO_INTERSECTS"

    # MediaField & TimeSeriesField
    assert media_f.is_null().to_wire()["operator"] == "IS_NULL"
    assert media_f.is_not_null().to_wire()["operator"] == "IS_NOT_NULL"
    assert media_f.is_empty().to_wire()["operator"] == "IS_EMPTY"
    assert media_f.is_not_empty().to_wire()["operator"] == "IS_NOT_EMPTY"

    assert ts_f.ts_has_data("24h").to_wire() == {
        "propertyApiName": "spindle_temp_ts",
        "operator": "TS_HAS_DATA",
        "value": {"window": "24h"},
    }
    assert ts_f.ts_no_data().to_wire() == {"propertyApiName": "spindle_temp_ts", "operator": "TS_NO_DATA"}
    assert ts_f.ts_agg_compare("p95", "gte", 52.0, window="24h").to_wire()["operator"] == "TS_AGG_COMPARE"
    assert ts_f.ts_latest_eq(50.0).to_wire()["operator"] == "TS_LATEST_EQ"
    assert ts_f.ts_any_match(["FAULT"]).to_wire()["operator"] == "TS_ANY_MATCH"
    assert ts_f.ts_match_count(["ALARM"], min_count=2).to_wire()["value"]["minCount"] == 2

    # Combine with Python &, |, ~ operators
    combined = ((status_f == "RUNNING") & (oee_f >= 80)) | ~(crit_f == False)  # noqa: E712
    assert combined.to_wire() == {
        "logicOperator": "OR",
        "conditions": [
            {
                "logicOperator": "AND",
                "conditions": [
                    {"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"},
                    {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 80},
                ],
            },
            {
                "logicOperator": "NOT",
                "conditions": [
                    {"propertyApiName": "is_critical", "operator": "EQUALS", "value": False},
                ],
            },
        ],
    }


# ==================== 2. ObjectSet SortSpec, _client binding, iter_records, search_around ====================


def test_object_set_sort_spec_client_binding_iter_records_and_search_around():
    calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        calls.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/v1/ontology/query":
            if body.get("objectName") == "tck_equipment":
                if "joins" in body:
                    conds = (body.get("filters") or {}).get("conditions") or []
                    if any(c.get("propertyApiName") == "status" and c.get("value") == "EMPTY" for c in conds):
                        return httpx.Response(200, json={"code": 200, "data": {"records": []}})
                    return httpx.Response(
                        200,
                        json={
                            "code": 200,
                            "data": {
                                "records": [
                                    {
                                        "equip_id": "EQ-1",
                                        "equipment_work_orders": [
                                            {"wo_id": "WO-1", "equip_id": "EQ-1", "severity": "HIGH"},
                                            {"wo_id": "WO-2", "equip_id": "EQ-1", "severity": "LOW"},
                                        ],
                                    },
                                    {
                                        "equip_id": "EQ-2",
                                        "equipment_work_orders": [
                                            {"wo_id": "WO-2", "equip_id": "EQ-2", "severity": "LOW"},
                                            {"wo_id": "WO-3", "equip_id": "EQ-2", "severity": "CRITICAL"},
                                        ],
                                    },
                                ]
                            },
                        },
                    )
                cur = body.get("page", {}).get("current", 1)
                size = body.get("page", {}).get("size", 20)
                all_rows = [
                    {"equip_id": f"EQ-{i}", "status": "RUNNING", "oee_pct": 80.0 + i}
                    for i in range(1, 6)
                ]
                start = (cur - 1) * size
                chunk = all_rows[start : start + size]
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "records": chunk,
                            "page": {"total": len(all_rows), "current": cur, "size": size},
                        },
                    },
                )
            if body.get("objectName") == "tck_work_order":
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "records": [
                                {"wo_id": "WO-1", "equip_id": "EQ-1", "severity": "HIGH"},
                                {"wo_id": "WO-3", "equip_id": "EQ-2", "severity": "CRITICAL"},
                            ],
                            "page": {"total": 2, "current": 1, "size": 100},
                        },
                    },
                )
        if request.method == "POST" and request.url.path == "/api/v1/ontology/objects/tck_equipment":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"affectedRows": 1, "snapshot": {"equip_id": "EQ-NEW", "status": "IDLE"}}},
            )
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    equip_set = client.object_set("tck_equipment", BoundEquipment)

    # SortSpec in order_by + _client binding (never leaked into model_dump!)
    oee_f = NumberField("oee_pct")
    items = equip_set.order_by(oee_f.desc()).fetch(page=1, page_size=2)
    assert len(items) == 2
    assert calls[0]["body"]["sorts"] == [{"propertyApiName": "oee_pct", "direction": "DESC"}]
    assert items[0]._client is client
    assert "_client" not in items[0].model_dump()
    assert "_client" not in items[0].keys()

    # Create also binds _client on snapshot
    created = equip_set.create(EquipmentCreatePayload(equip_id="EQ-NEW", status="IDLE"))
    assert created.snapshot is not None
    assert created.snapshot._client is client

    # Lazy iter_records() fetches pages lazily (stopping early stops HTTP calls!)
    before_iter = len(calls)
    gen = equip_set.iter_records(page_size=2)
    first_two = [next(gen), next(gen)]
    assert [r.equip_id for r in first_two] == ["EQ-1", "EQ-2"]
    assert len(calls) == before_iter + 1  # Only page 1 fetched so far!
    rest = list(gen)
    assert [r.equip_id for r in rest] == ["EQ-3", "EQ-4", "EQ-5"]
    assert len(calls) == before_iter + 3  # Pages 1, 2, 3 (total=5)
    assert all(r._client is client for r in rest)

    # search_around collects deduplicated PKs preserving order & returns target set
    wo_set = equip_set.search_around(
        "equipment_work_orders",
        "tck_work_order",
        BoundWorkOrder,
        "wo_id",
        target_set_cls=BoundWorkOrderSet,
    )
    assert isinstance(wo_set, BoundWorkOrderSet)
    wos = wo_set.filter(EnumField("severity") != "LOW").fetch()
    assert len(wos) == 2
    assert wos[0]._client is client
    last_body = calls[-1]["body"]
    assert last_body["objectName"] == "tck_work_order"
    assert last_body["filters"] == {
        "logicOperator": "AND",
        "conditions": [
            {"propertyApiName": "wo_id", "operator": "IN", "value": ["WO-1", "WO-2", "WO-3"]},
            {"propertyApiName": "severity", "operator": "NOT_EQUALS", "value": "LOW"},
        ],
    }

    # search_around empty short-circuit performs ZERO follow-up HTTP calls!
    empty_wo_set = equip_set.where(status="EMPTY").search_around(
        "equipment_work_orders",
        "tck_work_order",
        BoundWorkOrder,
        "wo_id",
    )
    count_before = len(calls)
    assert empty_wo_set.fetch() == []
    assert empty_wo_set.fetch_page().records == []
    assert empty_wo_set.count() == 0
    assert empty_wo_set.first() is None
    assert empty_wo_set.get("WO-1") is None
    assert list(empty_wo_set.iter_records()) == []
    assert len(calls) == count_before  # ZERO extra HTTP requests!


# ==================== 3. RetryConfig, RequestHooks, traceparent, from_env, FoO, verify_schema ====================


def test_retry_config_honors_retry_after_and_blocks_unsafe_post(monkeypatch: pytest.MonkeyPatch):
    sleeps: List[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    attempts = {"get": 0, "query": 0, "unsafe_post": 0, "idem_post": 0, "transport": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p == "/api/v1/ontology/value-types":
            attempts["get"] += 1
            if attempts["get"] == 1:
                return httpx.Response(429, headers={"Retry-After": "1.25"}, json={"message": "rate limited"})
            return httpx.Response(200, json={"code": 200, "data": []})
        if p == "/api/v1/ontology/query":
            attempts["query"] += 1
            if attempts["query"] == 1:
                return httpx.Response(503, json={"message": "temporarily unavailable"})
            return httpx.Response(200, json={"code": 200, "data": {"records": [{"equip_id": "EQ-1"}]}})
        if p == "/api/v1/ontology/objects/tck_equipment":
            if request.headers.get("idempotency-key"):
                attempts["idem_post"] += 1
                if attempts["idem_post"] == 1:
                    return httpx.Response(502, json={"message": "bad gateway"})
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1}})
            attempts["unsafe_post"] += 1
            return httpx.Response(503, json={"message": "service unavailable"})
        if p == "/api/v1/ontology/query/explain":
            attempts["transport"] += 1
            if attempts["transport"] == 1:
                raise httpx.ConnectError("transient socket reset", request=request)
            return httpx.Response(200, json={"code": 200, "data": {"pushdown": True}})
        return httpx.Response(404)

    req_events: List[RequestContext] = []
    resp_events: List[ResponseContext] = []
    err_events: List[ErrorContext] = []

    tp = generate_traceparent()
    assert tp.startswith("00-") and len(tp.split("-")) == 4

    client = LoambaseClient(
        "http://test.local",
        token="tok",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_config=RetryConfig(max_retries=2, base_delay_seconds=0.1, max_delay_seconds=5.0, jitter=False),
        hooks=RequestHooks(
            on_request=req_events.append,
            on_response=resp_events.append,
            on_error=err_events.append,
        ),
        traceparent_provider=lambda: tp,
        trace_id_provider=lambda: "trace-sync-1",
    )

    # 1. GET with 429 + Retry-After: 1.25 retries and honors Retry-After!
    assert client.list_value_types() == []
    assert attempts["get"] == 2
    assert sleeps[0] == pytest.approx(1.25)
    assert req_events[0].headers["traceparent"] == tp
    assert req_events[0].headers["X-Trace-Id"] == "trace-sync-1"
    assert err_events[0].will_retry is True and err_events[0].status_code == 429
    assert resp_events[-1].attempt == 1 and resp_events[-1].status_code == 200

    # 2. Read-only POST /api/v1/ontology/query retries on 503
    rows = client.query_object("tck_equipment")
    assert len(rows) == 1 and attempts["query"] == 2
    assert sleeps[1] == pytest.approx(0.1)

    # 3. Unsafe POST mutation WITHOUT Idempotency-Key MUST NOT retry on 503!
    with pytest.raises(LoambaseApiError) as exc_info:
        client.object_set("tck_equipment", BoundEquipment).create({"equip_id": "EQ-X"})
    assert exc_info.value.status_code == 503
    assert attempts["unsafe_post"] == 1
    assert err_events[-1].will_retry is False

    # 4. POST mutation WITH Idempotency-Key IS safe to retry on 502!
    res_idem = client.object_set("tck_equipment", BoundEquipment).create(
        {"equip_id": "EQ-Y"}, idempotency_key="idem-safe-1"
    )
    assert res_idem.affected_rows == 1
    assert attempts["idem_post"] == 2

    # 5. Transient httpx.TransportError on safe POST /explain retries cleanly
    exp = client.explain({"objectName": "tck_equipment"})
    assert exp["pushdown"] is True
    assert attempts["transport"] == 2


def test_from_env_pat_and_service_principal_precedence():
    # Missing LOAMBASE_BASE_URL raises ValueError
    with pytest.raises(ValueError, match="LOAMBASE_BASE_URL"):
        LoambaseClient.from_env(env={})

    # Falls back to LOAMBASE_TOKEN when client creds absent
    c_pat = LoambaseClient.from_env(
        env={
            "LOAMBASE_BASE_URL": "http://api.local/",
            "LOAMBASE_WORKSPACE_ID": "ws_env",
            "LOAMBASE_TENANT_ID": "tenant-env",
            "LOAMBASE_TOKEN": "pat-from-env",
        }
    )
    assert c_pat.base_url == "http://api.local"
    assert c_pat.workspace_id == "ws_env"
    assert c_pat.tenant_id == "tenant-env"
    assert c_pat._headers()["Authorization"] == "Bearer pat-from-env"

    # Prefers LOAMBASE_CLIENT_ID + LOAMBASE_CLIENT_SECRET over LOAMBASE_TOKEN
    c_sp = LoambaseClient.from_env(
        env={
            "LOAMBASE_BASE_URL": "http://api.local",
            "LOAMBASE_WORKSPACE_ID": "ws_env",
            "LOAMBASE_CLIENT_ID": "cid-1",
            "LOAMBASE_CLIENT_SECRET": "csec-1",
            "LOAMBASE_TOKEN": "ignored-pat",
        }
    )
    assert isinstance(c_sp._token_provider, ServicePrincipalTokenProvider)
    assert c_sp._token_provider.token_url == "http://api.local/api/v1/iam/oauth/token"

    # Custom LOAMBASE_TOKEN_URL & overrides win
    c_sp_custom = LoambaseClient.from_env(
        env={
            "LOAMBASE_BASE_URL": "http://api.local",
            "LOAMBASE_TOKEN_URL": "http://idp.local/token",
            "LOAMBASE_CLIENT_ID": "cid-2",
            "LOAMBASE_CLIENT_SECRET": "csec-2",
        },
        workspace_id="ws_override",
    )
    assert c_sp_custom.workspace_id == "ws_override"
    assert isinstance(c_sp_custom._token_provider, ServicePrincipalTokenProvider)
    assert c_sp_custom._token_provider.token_url == "http://idp.local/token"


def test_execute_function_on_object_and_verify_schema():
    captured: List[Dict[str, Any]] = []
    live_objects = [
        {
            "name": "tck_equipment",
            "primaryKeyProperty": "equip_id",
            "properties": [
                {"propertyApiName": "equip_id", "dataType": "STRING"},
                {"propertyApiName": "health_grade", "dataType": "STRING", "propertyKind": "DERIVED", "writable": False},
            ],
            "links": [{"linkName": "equipment_work_orders", "targetObjectName": "tck_work_order"}],
            "metrics": [{"metricApiName": "total_asset_value", "metricType": "BASE"}],
            "actions": [{"apiName": "dispatch_maintenance", "bindingType": "SINGLE_INSTANCE"}],
        }
    ]
    live_functions = [
        {"apiName": "calc_equipment_risk_score", "scopeType": "OBJECT", "targetObjectName": "tck_equipment"}
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        captured.append({"method": request.method, "path": request.url.path, "body": body})
        p = request.url.path
        if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-001/functions/calc_equipment_risk_score:execute":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "runId": "run-foo-1",
                        "status": "SUCCEEDED",
                        "output": {"riskScore": 0.91, "level": "HIGH"},
                    },
                },
            )
        if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-001/functions/calc_equipment_risk_score:execute-async":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"runId": "run-foo-async", "status": "RUNNING"}},
            )
        if p == "/api/v1/ontology/object-types/schemas":
            return httpx.Response(200, json={"code": 200, "data": live_objects})
        if p == "/api/v1/ontology/functions":
            return httpx.Response(200, json={"code": 200, "data": {"records": live_functions}})
        return httpx.Response(404)

    client = LoambaseClient("http://test.local", token="tok", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # execute_function_on_object with response_model unwraps envelope
    out = client.execute_function_on_object(
        "tck_equipment",
        "EQ-001",
        "calc_equipment_risk_score",
        {"windowHours": 24},
        response_model=RiskScoreOutput,
    )
    assert isinstance(out, RiskScoreOutput)
    assert out.risk_score == 0.91
    assert out.level == "HIGH"
    assert captured[0]["body"] == {"windowHours": 24}

    # execute_function_on_object_async
    run = client.execute_function_on_object_async("tck_equipment", "EQ-001", "calc_equipment_risk_score", {"windowHours": 12})
    assert isinstance(run, FunctionRunResult)
    assert run.run_id == "run-foo-async" and run.status == "RUNNING"

    # compute_schema_fingerprint & verify_schema
    expected_fp = compute_schema_fingerprint({"objectTypes": live_objects, "functions": live_functions})
    assert len(expected_fp) == 12
    assert expected_fp == expected_fp.lower()

    ver_ok = client.verify_schema(expected_fp)
    assert isinstance(ver_ok, SchemaVerificationResult)
    assert ver_ok.matched is True
    assert ver_ok.actual_fingerprint == expected_fp
    assert ver_ok.object_count == 1
    assert ver_ok.function_count == 1

    ver_drift = client.verify_schema("000000000000")
    assert ver_drift.matched is False
    assert ver_drift.actual_fingerprint == expected_fp
    with pytest.raises(LoambaseApiError) as drift_exc:
        client.verify_schema("000000000000", raise_on_mismatch=True)
    assert drift_exc.value.code == "SCHEMA_DRIFT"


# ==================== 4. Native Async Client (AsyncLoambaseClient + AsyncObjectSet) ====================


def test_async_client_and_async_object_set_end_to_end(monkeypatch: pytest.MonkeyPatch):
    async_sleeps: List[float] = []

    async def fake_sleep(secs: float) -> None:
        async_sleeps.append(secs)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def run() -> None:
        token_fetches = 0
        query_attempts = 0
        hook_log: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal token_fetches, query_attempts
            if str(request.url) == "http://auth.local/oauth/token":
                token_fetches += 1
                return httpx.Response(200, json={"access_token": f"async-tok-{token_fetches}", "expires_in": 120})

            p = request.url.path
            body = json.loads(request.content.decode()) if request.content else None

            if p == "/api/v1/ontology/query":
                if body.get("objectName") == "tck_equipment":
                    if "aggregations" in body:
                        return httpx.Response(200, json={"code": 200, "data": {"records": [{"status": "RUNNING", "cnt": 3}]}})
                    if "joins" in body:
                        return httpx.Response(
                            200,
                            json={
                                "code": 200,
                                "data": {
                                    "records": [
                                        {
                                            "equip_id": "EQ-1",
                                            "equipment_work_orders": [
                                                {"wo_id": "WO-10", "equip_id": "EQ-1", "severity": "HIGH"}
                                            ],
                                        }
                                    ]
                                },
                            },
                        )
                    if body.get("page", {}).get("countTotal"):
                        return httpx.Response(200, json={"code": 200, "data": {"records": [], "page": {"total": 3, "current": 1, "size": 1}}})
                    query_attempts += 1
                    if query_attempts == 1:
                        return httpx.Response(429, headers={"Retry-After": "0.5"}, json={"message": "slow down"})
                    cur = body.get("page", {}).get("current", 1)
                    size = body.get("page", {}).get("size", 100)
                    all_rows = [
                        {"equip_id": "EQ-1", "status": "RUNNING", "oee_pct": 91.0},
                        {"equip_id": "EQ-2", "status": "RUNNING", "oee_pct": 85.0},
                        {"equip_id": "EQ-3", "status": "IDLE", "oee_pct": 70.0},
                    ]
                    if body.get("primaryKeyValue"):
                        matched = [r for r in all_rows if r["equip_id"] == body["primaryKeyValue"]]
                        return httpx.Response(200, json={"code": 200, "data": {"records": matched, "page": {"total": len(matched), "current": 1, "size": 1}}})
                    start = (cur - 1) * size
                    return httpx.Response(
                        200,
                        json={
                            "code": 200,
                            "data": {
                                "records": all_rows[start : start + size],
                                "page": {"total": len(all_rows), "current": cur, "size": size},
                            },
                        },
                    )
                if body.get("objectName") == "tck_work_order":
                    return httpx.Response(
                        200,
                        json={
                            "code": 200,
                            "data": {
                                "records": [{"wo_id": "WO-10", "equip_id": "EQ-1", "severity": "HIGH"}],
                                "page": {"total": 1, "current": 1, "size": 100},
                            },
                        },
                    )
            if p == "/api/v1/ontology/objects/tck_equipment" and request.method == "POST":
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1, "snapshot": {"equip_id": "EQ-9", "status": "IDLE"}}})
            if p == "/api/v1/ontology/objects/tck_equipment/EQ-9" and request.method == "PUT":
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1, "snapshot": {"equip_id": "EQ-9", "status": "RUNNING"}}})
            if p == "/api/v1/ontology/objects/tck_equipment/upsert":
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1, "snapshot": {"equip_id": "EQ-9"}}})
            if p == "/api/v1/ontology/objects/tck_equipment/EQ-9" and request.method == "DELETE":
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1}})
            if p == "/api/v1/ontology/objects/tck_equipment:batch-write":
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "mode": body["mode"],
                            "atomic": body["atomic"],
                            "totalCount": len(body["items"]),
                            "succeededCount": len(body["items"]),
                            "failedCount": 0,
                            "results": [
                                {"index": i, "primaryKey": it.get("primaryKeyValue") or f"K-{i}", "ok": True, "affectedRows": 1}
                                for i, it in enumerate(body["items"])
                            ],
                        },
                    },
                )
            if p == "/api/v1/ontology/objects/tck_equipment/EQ-1/links/equipment_work_orders":
                return httpx.Response(200, json={"code": 200, "data": {"affectedRows": 1}})
            if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-1/functions/calc_equipment_risk_score:execute":
                return httpx.Response(200, json={"code": 200, "data": {"output": {"riskScore": 0.77, "level": "MEDIUM"}, "status": "SUCCEEDED"}})
            if p == "/api/v1/functions/global_fn/execute":
                return httpx.Response(200, json={"code": 200, "data": {"riskScore": 0.55, "level": "LOW"}})
            if p == "/api/v1/functions/global_fn:execute-async":
                return httpx.Response(200, json={"code": 200, "data": {"runId": "arun-1", "status": "RUNNING"}})
            if p == "/api/v1/ontology/functions/runs/arun-1":
                return httpx.Response(200, json={"code": 200, "data": {"runId": "arun-1", "status": "SUCCEEDED"}})
            if p == "/api/v1/ontology/value-types":
                return httpx.Response(200, json={"code": 200, "data": [{"name": "sys.duration_sec", "unit": "s"}]})
            if p == "/api/v1/ontology/value-types:convert-unit":
                return httpx.Response(200, json={"code": 200, "data": {"convertedValue": 2.0}})
            if p == "/api/v1/ontology/query:batch":
                return httpx.Response(200, json={"code": 200, "data": {"results": {"q": {"ok": True}}}})
            if p == "/api/v1/ontology/query:facets":
                return httpx.Response(200, json={"code": 200, "data": {"facets": {"status": []}}})
            if p == "/api/v1/ontology/query/explain":
                return httpx.Response(200, json={"code": 200, "data": {"pushdown": True}})
            if p == "/api/v1/view-runtime/dashboard/query":
                return httpx.Response(200, json={"code": 200, "data": {"results": {"m": {"value": 88.0, "rows": [{"avg_oee": 88.0}]}}}})
            if p == "/api/v1/actions/objects/tck_equipment/actions/dispatch_maintenance/run":
                return httpx.Response(200, json={"code": 200, "data": {"action_run_id": "ar-1", "status": "SUCCESS"}})
            if p == "/api/v1/ontology/decision-models/guard:evaluate":
                return httpx.Response(200, json={"code": 200, "data": {"decision": "ALLOW"}})
            if p == "/api/v1/workflows/instances":
                return httpx.Response(200, json={"code": 200, "data": {"instanceId": "awf-1"}})
            if p == "/api/v1/ontology/objects/tck_equipment/instances/EQ-1/media":
                return httpx.Response(200, json={"code": 200, "data": [{"assetId": "am-1"}]})
            if p == "/api/v1/access-control/my-permissions":
                return httpx.Response(200, json={"code": 200, "data": {"permissions": {"OBJECT": {"tck_equipment": ["READ"]}}, "globalRoles": []}})
            if p == "/api/v1/ontology/object-types/schemas":
                return httpx.Response(200, json={"code": 200, "data": [{"name": "tck_equipment", "primaryKeyProperty": "equip_id", "properties": []}]})
            if p == "/api/v1/ontology/functions":
                return httpx.Response(200, json={"code": 200, "data": []})
            return httpx.Response(404)

        now_box = [100.0]
        hc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        sp = AsyncServicePrincipalTokenProvider(
            "http://auth.local/oauth/token",
            "acid",
            "acsec",
            http_client=hc,
            clock=lambda: now_box[0],
        )
        assert isinstance(sp, AsyncTokenProvider)
        assert isinstance(AsyncPatTokenProvider("pat"), AsyncTokenProvider)

        # Concurrent async token requests only fetch once
        toks = await asyncio.gather(*(sp.get_token() for _ in range(8)))
        assert all(t == "async-tok-1" for t in toks)
        assert token_fetches == 1
        now_box[0] = 200.0
        assert await sp.get_token() == "async-tok-2"
        assert token_fetches == 2

        async def on_req(ctx: RequestContext) -> None:
            hook_log.append(f"req:{ctx.method}:{ctx.path}:{ctx.attempt}")

        async def on_resp(ctx: ResponseContext) -> None:
            hook_log.append(f"resp:{ctx.status_code}:{ctx.attempt}")

        async with AsyncLoambaseClient(
            "http://test.local",
            token_provider=sp,
            http_client=hc,
            retry_config=RetryConfig(max_retries=2, base_delay_seconds=0.1, jitter=False),
            hooks=RequestHooks(on_request=on_req, on_response=on_resp),
            traceparent_provider=lambda: "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
        ) as client:
            eq_set = client.object_set("tck_equipment", BoundEquipment)

            # Query retries on 429 honoring Retry-After via asyncio.sleep!
            fetched = await eq_set.filter(EnumField("status") == "RUNNING").order_by(NumberField("oee_pct").desc()).fetch()
            assert len(fetched) == 3 and fetched[0]._client is client
            assert async_sleeps == [pytest.approx(0.5)]
            assert any(h.startswith("resp:200:1") for h in hook_log)

            # get / first / count / aggregate / iter_records / traverse / search_around
            got = await eq_set.get("EQ-2")
            assert got is not None and got.equip_id == "EQ-2"
            first_rec = await eq_set.first()
            assert first_rec is not None and first_rec.equip_id == "EQ-1"
            assert await eq_set.count() == 3

            agg = await eq_set.aggregate([AggregateSpec.count("equip_id", "cnt")], group_by=["status"])
            assert agg.records[0]["cnt"] == 3

            streamed: List[str] = []
            async for rec in eq_set.iter_records(page_size=2):
                streamed.append(rec.equip_id)
            assert streamed == ["EQ-1", "EQ-2", "EQ-3"]

            trav = await eq_set.traverse("equipment_work_orders", "EQ-1", target_model=BoundWorkOrder)
            assert len(trav.records) == 1 and trav.records[0].wo_id == "WO-10"

            wo_set = await eq_set.search_around(
                "equipment_work_orders",
                "tck_work_order",
                BoundWorkOrder,
                "wo_id",
                target_set_cls=AsyncBoundWorkOrderSet,
            )
            assert isinstance(wo_set, AsyncBoundWorkOrderSet)
            wo_rows = await wo_set.fetch()
            assert len(wo_rows) == 1 and wo_rows[0].wo_id == "WO-10"

            # CRUD & batch & link/unlink
            c_res = await eq_set.create(EquipmentCreatePayload(equip_id="EQ-9", status="IDLE"))
            assert c_res.snapshot is not None and c_res.snapshot.equip_id == "EQ-9"
            u_res = await eq_set.update("EQ-9", EquipmentPatchPayload(status="RUNNING"))
            assert u_res.snapshot is not None and u_res.snapshot.status == "RUNNING"
            up_res = await eq_set.upsert(EquipmentCreatePayload(equip_id="EQ-9"))
            assert up_res.affected_rows == 1
            d_res = await eq_set.delete("EQ-9")
            assert d_res.affected_rows == 1
            bc = await eq_set.batch_create([EquipmentCreatePayload(equip_id="EQ-1")])
            assert bc.succeeded_count == 1
            bu = await eq_set.batch_upsert([EquipmentCreatePayload(equip_id="EQ-1")])
            assert bu.succeeded_count == 1
            bup = await eq_set.batch_update([("EQ-1", EquipmentPatchPayload(status="IDLE"))])
            assert bup.succeeded_count == 1
            bd = await eq_set.batch_delete(["EQ-1"])
            assert bd.succeeded_count == 1
            assert (await eq_set.link("EQ-1", "equipment_work_orders", "WO-10")).affected_rows == 1
            assert (await eq_set.unlink("EQ-1", "equipment_work_orders", "WO-10")).affected_rows == 1

            # Functions, FoO, value types, batch/facets/explain, metrics, actions, tier 2, verify_schema
            foo_out = await client.execute_function_on_object(
                "tck_equipment", "EQ-1", "calc_equipment_risk_score", {"windowHours": 6}, response_model=RiskScoreOutput
            )
            assert foo_out.risk_score == 0.77 and foo_out.level == "MEDIUM"
            g_out = await client.execute_function("global_fn", {}, response_model=RiskScoreOutput)
            assert g_out.level == "LOW"
            a_run = await client.execute_function_async("global_fn", {})
            assert a_run.run_id == "arun-1"
            assert (await client.get_function_run("arun-1")).status == "SUCCEEDED"
            assert len(await client.list_value_types()) == 1
            assert (await client.convert_unit("a", "b", 1.0)).converted_value == 2.0
            assert (await client.batch_query({"q": {"objectName": "tck_equipment"}}))["results"]["q"]["ok"] is True
            assert "facets" in await client.facets("tck_equipment", {})
            assert (await client.explain({"objectName": "tck_equipment"}))["pushdown"] is True

            assert (await client.metrics.evaluate_derived("tck_equipment", "avg_oee")).float_value == 88.0
            act = await client.actions.execute("tck_equipment", "dispatch_maintenance", {"priority": "P1"}, primary_key_value="EQ-1")
            assert isinstance(act, ActionResult) and act.success is True
            assert (await client.decision.evaluate("guard", {}))["decision"] == "ALLOW"
            assert (await client.workflow.start("wf", {}))["instanceId"] == "awf-1"
            assert (await client.media.list("tck_equipment", "EQ-1"))[0]["assetId"] == "am-1"
            assert await client.permissions.can("OBJECT", "tck_equipment", "READ") is True
            assert await client.permissions.can("OBJECT", "tck_equipment", "DELETE") is False

            fp = compute_schema_fingerprint({"objectTypes": [{"name": "tck_equipment", "primaryKeyProperty": "equip_id", "properties": []}], "functions": []})
            v_res = await client.verify_schema(fp)
            assert v_res.matched is True

        # AsyncLoambaseClient.from_env uses AsyncServicePrincipalTokenProvider
        env_client = AsyncLoambaseClient.from_env(
            env={
                "LOAMBASE_BASE_URL": "http://api.local",
                "LOAMBASE_CLIENT_ID": "cid",
                "LOAMBASE_CLIENT_SECRET": "csec",
            }
        )
        assert isinstance(env_client._token_provider, AsyncServicePrincipalTokenProvider)
        await hc.aclose()

    asyncio.run(run())
