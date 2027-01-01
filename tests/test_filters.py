from __future__ import annotations

import dataclasses
import json
from decimal import Decimal
from typing import Any, Dict, List, Optional

import httpx
import pytest
from pydantic import BaseModel

from loambase_osdk import FilterExpr, GeoPoint, GeoShape, LoambaseClient, ObjectSet


class EquipmentItem(BaseModel):
    equip_id: str
    status: Optional[str] = None
    oee_pct: Optional[float] = None


class CustomEquipmentSet(ObjectSet[EquipmentItem]):
    def custom_marker(self) -> str:
        return "custom-set"


ALL_27_OPERATORS = {
    "EQUALS",
    "NOT_EQUALS",
    "GREATER_THAN",
    "GREATER_OR_EQUALS",
    "LESS_THAN",
    "LESS_OR_EQUALS",
    "IN",
    "NOT_IN",
    "CONTAINS",
    "LIKE",
    "ILIKE",
    "STARTS_WITH",
    "ENDS_WITH",
    "IS_NULL",
    "IS_NOT_NULL",
    "IS_EMPTY",
    "IS_NOT_EMPTY",
    "GEO_WITHIN_DISTANCE",
    "GEO_BBOX",
    "GEO_CONTAINS_POINT",
    "GEO_INTERSECTS",
    "TS_AGG_COMPARE",
    "TS_LATEST_EQ",
    "TS_ANY_MATCH",
    "TS_MATCH_COUNT",
    "TS_HAS_DATA",
    "TS_NO_DATA",
}


def test_all_27_operators_wire_serialization():
    polygon = GeoShape(
        type="Polygon",
        coordinates=[[[114.30, 30.59], [114.31, 30.59], [114.31, 30.60], [114.30, 30.59]]],
    )
    point = GeoPoint(coordinates=(114.3055, 30.5928))

    cases: List[tuple[FilterExpr, Dict[str, Any]]] = [
        # 1-6: Comparison
        (FilterExpr.eq("status", "RUNNING"), {"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}),
        (FilterExpr.ne("status", "FAULT"), {"propertyApiName": "status", "operator": "NOT_EQUALS", "value": "FAULT"}),
        (FilterExpr.gt("oee_pct", 80.0), {"propertyApiName": "oee_pct", "operator": "GREATER_THAN", "value": 80.0}),
        (FilterExpr.gte("oee_pct", 80), {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 80}),
        (FilterExpr.lt("cycle_time_sec", 50.5), {"propertyApiName": "cycle_time_sec", "operator": "LESS_THAN", "value": 50.5}),
        (
            FilterExpr.lte("unit_cost_cny", Decimal("1250000.75")),
            {"propertyApiName": "unit_cost_cny", "operator": "LESS_OR_EQUALS", "value": "1250000.75"},
        ),
        # 7-8: Membership
        (FilterExpr.in_("status", ["RUNNING", "IDLE"]), {"propertyApiName": "status", "operator": "IN", "value": ["RUNNING", "IDLE"]}),
        (FilterExpr.nin("line_no", (3, 4)), {"propertyApiName": "line_no", "operator": "NOT_IN", "value": [3, 4]}),
        # 9-13: String / collection matching
        (FilterExpr.contains("tags", "bottleneck"), {"propertyApiName": "tags", "operator": "CONTAINS", "value": "bottleneck"}),
        (FilterExpr.like("equip_name", "%龙门%"), {"propertyApiName": "equip_name", "operator": "LIKE", "value": "%龙门%"}),
        (FilterExpr.ilike("owner_email", "%@example.com"), {"propertyApiName": "owner_email", "operator": "ILIKE", "value": "%@example.com"}),
        (FilterExpr.starts_with("equip_id", "EQ-"), {"propertyApiName": "equip_id", "operator": "STARTS_WITH", "value": "EQ-"}),
        (FilterExpr.ends_with("twin_portal_url", "/EQ-001"), {"propertyApiName": "twin_portal_url", "operator": "ENDS_WITH", "value": "/EQ-001"}),
        # 14-17: Null & empty (MUST omit "value")
        (FilterExpr.is_null("manual_doc"), {"propertyApiName": "manual_doc", "operator": "IS_NULL"}),
        (FilterExpr.is_not_null("manual_doc"), {"propertyApiName": "manual_doc", "operator": "IS_NOT_NULL"}),
        (FilterExpr.is_empty("notes_rich"), {"propertyApiName": "notes_rich", "operator": "IS_EMPTY"}),
        (FilterExpr.is_not_empty("notes_rich"), {"propertyApiName": "notes_rich", "operator": "IS_NOT_EMPTY"}),
        # 18-21: Geo
        (
            FilterExpr.geo_within_distance("location_point", 30.5928, 114.3055, 5000.0),
            {
                "propertyApiName": "location_point",
                "operator": "GEO_WITHIN_DISTANCE",
                "value": {"centerLat": 30.5928, "centerLon": 114.3055, "radiusMeters": 5000.0},
            },
        ),
        (
            FilterExpr.geo_bbox("location_point", 114.2, 30.5, 114.4, 30.7),
            {"propertyApiName": "location_point", "operator": "GEO_BBOX", "value": [114.2, 30.5, 114.4, 30.7]},
        ),
        (
            FilterExpr.geo_contains_point("safety_zone", 30.595, 114.305),
            {
                "propertyApiName": "safety_zone",
                "operator": "GEO_CONTAINS_POINT",
                "value": {"pointLat": 30.595, "pointLon": 114.305},
            },
        ),
        (
            FilterExpr.geo_intersects("safety_zone", polygon),
            {
                "propertyApiName": "safety_zone",
                "operator": "GEO_INTERSECTS",
                "value": {
                    "type": "Polygon",
                    "coordinates": [[[114.30, 30.59], [114.31, 30.59], [114.31, 30.60], [114.30, 30.59]]],
                },
            },
        ),
        # 22-27: Time-series
        (
            FilterExpr.ts_agg_compare("spindle_temp_ts", "p95", "gte", 52.0, window="24h"),
            {
                "propertyApiName": "spindle_temp_ts",
                "operator": "TS_AGG_COMPARE",
                "value": {"agg": "P95", "op": "GTE", "threshold": 52.0, "window": "24h"},
            },
        ),
        (
            FilterExpr.ts_latest_eq("spindle_temp_ts", 53.1, window="1h"),
            {
                "propertyApiName": "spindle_temp_ts",
                "operator": "TS_LATEST_EQ",
                "value": {"value": 53.1, "window": "1h"},
            },
        ),
        (
            FilterExpr.ts_any_match("ts_state", ["ALARM", "FAULT"], window="6h"),
            {
                "propertyApiName": "ts_state",
                "operator": "TS_ANY_MATCH",
                "value": {"values": ["ALARM", "FAULT"], "window": "6h"},
            },
        ),
        (
            FilterExpr.ts_match_count("ts_state", ["ALARM"], min_count=3, window="24h"),
            {
                "propertyApiName": "ts_state",
                "operator": "TS_MATCH_COUNT",
                "value": {"values": ["ALARM"], "minCount": 3, "window": "24h"},
            },
        ),
        (
            FilterExpr.ts_has_data("spindle_temp_ts"),
            {"propertyApiName": "spindle_temp_ts", "operator": "TS_HAS_DATA"},
        ),
        (
            FilterExpr.ts_no_data("spindle_temp_ts"),
            {"propertyApiName": "spindle_temp_ts", "operator": "TS_NO_DATA"},
        ),
    ]

    seen_ops = set()
    for expr, expected in cases:
        wire = expr.to_wire()
        assert wire == expected
        seen_ops.add(wire["operator"])
        # Ensure JSON serializability
        assert json.loads(json.dumps(wire)) == expected

    assert seen_ops == ALL_27_OPERATORS
    assert len(seen_ops) == 27

    # Also verify optional window and dict/GeoPoint variants
    assert FilterExpr.geo_intersects("safety_zone", {"type": "Point", "coordinates": [114.3, 30.5]}).to_wire() == {
        "propertyApiName": "safety_zone",
        "operator": "GEO_INTERSECTS",
        "value": {"type": "Point", "coordinates": [114.3, 30.5]},
    }
    assert FilterExpr.geo_intersects("safety_zone", point).to_wire() == {
        "propertyApiName": "safety_zone",
        "operator": "GEO_INTERSECTS",
        "value": {"type": "Point", "coordinates": [114.3055, 30.5928]},
    }
    assert FilterExpr.ts_agg_compare("spindle_temp_ts", "avg", "gt", 48.0).to_wire() == {
        "propertyApiName": "spindle_temp_ts",
        "operator": "TS_AGG_COMPARE",
        "value": {"agg": "AVG", "op": "GT", "threshold": 48.0},
    }
    assert FilterExpr.ts_latest_eq("ts_state", "RUN").to_wire() == {
        "propertyApiName": "ts_state",
        "operator": "TS_LATEST_EQ",
        "value": {"value": "RUN"},
    }
    assert FilterExpr.ts_any_match("ts_state", ["FAULT"]).to_wire() == {
        "propertyApiName": "ts_state",
        "operator": "TS_ANY_MATCH",
        "value": {"values": ["FAULT"]},
    }
    assert FilterExpr.ts_match_count("ts_state", ["FAULT"]).to_wire() == {
        "propertyApiName": "ts_state",
        "operator": "TS_MATCH_COUNT",
        "value": {"values": ["FAULT"], "minCount": 1},
    }
    assert FilterExpr.ts_has_data("spindle_temp_ts", window="7d").to_wire() == {
        "propertyApiName": "spindle_temp_ts",
        "operator": "TS_HAS_DATA",
        "value": {"window": "7d"},
    }
    assert FilterExpr.ts_no_data("spindle_temp_ts", window="24h").to_wire() == {
        "propertyApiName": "spindle_temp_ts",
        "operator": "TS_NO_DATA",
        "value": {"window": "24h"},
    }

    # All 4 valueless ops + windowless TS_HAS_DATA/TS_NO_DATA strictly omit "value"
    for op_expr in (
        FilterExpr.is_null("a"),
        FilterExpr.is_not_null("a"),
        FilterExpr.is_empty("a"),
        FilterExpr.is_not_empty("a"),
        FilterExpr.ts_has_data("ts"),
        FilterExpr.ts_no_data("ts"),
    ):
        assert "value" not in op_expr.to_wire()


def test_filter_boolean_combinators_root_wire_and_immutability():
    leaf = FilterExpr.eq("status", "RUNNING")
    assert leaf.is_leaf and not leaf.is_group
    assert leaf.to_root_wire() == {
        "logicOperator": "AND",
        "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}],
    }

    nested = FilterExpr.and_(
        FilterExpr.or_(
            FilterExpr.eq("status", "RUNNING"),
            FilterExpr.gte("oee_pct", 85.0),
        ),
        FilterExpr.not_(FilterExpr.is_null("location_point")),
    )
    assert nested.is_group and not nested.is_leaf
    expected_nested = {
        "logicOperator": "AND",
        "conditions": [
            {
                "logicOperator": "OR",
                "conditions": [
                    {"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"},
                    {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 85.0},
                ],
            },
            {
                "logicOperator": "NOT",
                "conditions": [
                    {"propertyApiName": "location_point", "operator": "IS_NULL"},
                ],
            },
        ],
    }
    assert nested.to_wire() == expected_nested
    assert nested.to_root_wire() == expected_nested

    # Operator overloads (&, |, ~) match combinator classmethods
    via_ops = (FilterExpr.eq("status", "RUNNING") | FilterExpr.gte("oee_pct", 85.0)) & ~FilterExpr.is_null(
        "location_point"
    )
    assert via_ops.to_wire() == expected_nested

    # Frozen dataclass immutability + defensive copy of caller containers
    with pytest.raises(dataclasses.FrozenInstanceError):
        leaf.operator = "NOT_EQUALS"  # type: ignore[misc]

    src_list = ["RUNNING", "IDLE"]
    in_expr = FilterExpr.in_("status", src_list)
    src_list.append("MUTATED")
    wire = in_expr.to_wire()
    assert wire["value"] == ["RUNNING", "IDLE"]
    wire["value"].append("WIRE_MUTATED")
    assert in_expr.to_wire()["value"] == ["RUNNING", "IDLE"]


def test_object_set_filter_order_by_and_where_combination_wire_payload():
    captured_bodies: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/query":
            captured_bodies.append(json.loads(request.content.decode()))
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [
                            {"equip_id": "EQ-001", "status": "RUNNING", "oee_pct": 88.5},
                        ]
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", workspace_id="ws_tck", http_client=http_client)
    base_set = CustomEquipmentSet(client, "tck_equipment", EquipmentItem)

    # 1. Chained .filter(...).filter(...).order_by(...).fetch(...)
    q1 = (
        base_set.filter(FilterExpr.eq("status", "RUNNING"))
        .filter(FilterExpr.gte("oee_pct", 80))
        .order_by("oee_pct", "desc")
        .order_by("equip_id")
    )
    assert isinstance(q1, CustomEquipmentSet)
    assert q1.custom_marker() == "custom-set"

    rows = q1.fetch(page=2, page_size=25)
    assert len(rows) == 1
    assert rows[0].equip_id == "EQ-001"
    assert captured_bodies[0] == {
        "objectName": "tck_equipment",
        "page": {"current": 2, "size": 25},
        "filters": {
            "logicOperator": "AND",
            "conditions": [
                {"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"},
                {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 80},
            ],
        },
        "sorts": [
            {"propertyApiName": "oee_pct", "direction": "DESC"},
            {"propertyApiName": "equip_id", "direction": "ASC"},
        ],
    }

    # 2. Immutability: base_set is completely unaffected by q1
    base_set.fetch()
    assert captured_bodies[1] == {
        "objectName": "tck_equipment",
        "page": {"current": 1, "size": 100},
    }

    # 3. Single leaf .filter(...) wraps in root AND FilterSpec
    base_set.filter(FilterExpr.ts_agg_compare("spindle_temp_ts", "max", "gt", 50.0, window="24h")).fetch()
    assert captured_bodies[2]["filters"] == {
        "logicOperator": "AND",
        "conditions": [
            {
                "propertyApiName": "spindle_temp_ts",
                "operator": "TS_AGG_COMPARE",
                "value": {"agg": "MAX", "op": "GT", "threshold": 50.0, "window": "24h"},
            }
        ],
    }
    assert "sorts" not in captured_bodies[2]

    # 4. Combining .where(...) AND .filter(...) merges into single AND filters payload
    base_set.where(line_no=1).filter(FilterExpr.gte("oee_pct", 80)).fetch()
    assert "where" not in captured_bodies[3]
    assert captured_bodies[3]["filters"] == {
        "logicOperator": "AND",
        "conditions": [
            {"propertyApiName": "line_no", "operator": "EQUALS", "value": 1},
            {"propertyApiName": "oee_pct", "operator": "GREATER_OR_EQUALS", "value": 80},
        ],
    }

    # 5. .where(...) alone compiles into canonical QuerySpec.filters (SDK-06)
    base_set.where(status="RUNNING").fetch()
    assert captured_bodies[4] == {
        "objectName": "tck_equipment",
        "page": {"current": 1, "size": 100},
        "filters": {
            "logicOperator": "AND",
            "conditions": [
                {"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"},
            ],
        },
    }

    # 6. Direct client.query_object with raw dict filters + sorts + where
    client.query_object(
        "tck_equipment",
        where={"line_no": 1},
        filters={"logicOperator": "OR", "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}]},
        sorts=[{"propertyApiName": "equip_id", "direction": "ASC"}],
    )
    assert captured_bodies[5]["filters"] == {
        "logicOperator": "AND",
        "conditions": [
            {"propertyApiName": "line_no", "operator": "EQUALS", "value": 1},
            {
                "logicOperator": "OR",
                "conditions": [{"propertyApiName": "status", "operator": "EQUALS", "value": "RUNNING"}],
            },
        ],
    }
    assert captured_bodies[5]["sorts"] == [{"propertyApiName": "equip_id", "direction": "ASC"}]

    # 7. Invalid sort direction raises ValueError
    with pytest.raises(ValueError, match="ASC.*DESC"):
        base_set.order_by("oee_pct", "SIDEWAYS")
