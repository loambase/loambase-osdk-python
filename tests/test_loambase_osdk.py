from __future__ import annotations

import io
import json
from typing import Optional

import httpx
import polars as pl
from pydantic import BaseModel

from loambase_osdk import BusinessDiffBuilder, KpiDiffItem, LoambaseClient, ObjectSet, PlanDraft


class EquipmentModel(BaseModel):
    equip_code: str
    equip_name: Optional[str] = None
    station_code: Optional[str] = None


def test_object_set_fetch_and_inline_to_polars():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/query":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "records": [
                            {"equip_code": "EQ100", "equip_name": "内圈磨床", "station_code": "OP100"},
                            {"equip_code": "EQ300", "equip_name": "自动合套机", "station_code": "OP300"},
                        ]
                    },
                },
            )
        if request.url.path == "/api/v1/ontology/slices":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "alias": "Mfg_ProductionEquipment",
                        "transportMode": "INLINE_COLUMNAR",
                        "columns": ["equip_code", "station_code"],
                        "inlineColumns": {"equip_code": ["EQ100", "EQ300"], "station_code": ["OP100", "OP300"]},
                        "rowCount": 2,
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", workspace_id="ws_1", http_client=http_client)
    equip_set = ObjectSet(client, "Mfg_ProductionEquipment", EquipmentModel)

    items = equip_set.where(station_code="OP100").fetch()
    assert len(items) == 2
    assert items[0].equip_code == "EQ100"

    df = equip_set.select("equip_code", "station_code").to_polars()
    assert df.height == 2
    assert df["equip_code"].to_list() == ["EQ100", "EQ300"]


def test_timeseries_accessor_points_and_presigned_parquet_to_polars():
    buf = io.BytesIO()
    pl.DataFrame(
        {
            "equip_code": ["EQ300", "EQ300"],
            "message_time": ["2026-12-12 08:00:00", "2026-12-12 08:15:00"],
            "beat_sec": [34.2, 35.8],
            "status_std": ["RUN", "RUN"],
        }
    ).write_parquet(buf)
    parquet_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/objects/Mfg_ProductionEquipment/timeseries/ts_beat_sec:query":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "objectName": "Mfg_ProductionEquipment",
                        "propertyApiName": "ts_beat_sec",
                        "unit": "s",
                        "totalPoints": 2,
                        "series": [
                            {
                                "seriesKey": "EQ300",
                                "summary": {"count": 2, "avg": 35.0, "p95": 35.72},
                                "points": [
                                    {"timestamp": "2026-12-12 08:00:00", "value": 34.2},
                                    {"timestamp": "2026-12-12 08:15:00", "value": 35.8},
                                ],
                            }
                        ],
                    },
                },
            )
        if request.url.path == "/api/v1/ontology/slices":
            payload = json.loads(request.content.decode())
            assert payload["timeSeriesProperty"] == "ts_beat_sec"
            assert payload["preferPresignedParquet"] is True
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "alias": "Mfg_ProductionEquipment_ts_beat_sec",
                        "transportMode": "PRESIGNED_PARQUET",
                        "columns": ["equip_code", "message_time", "beat_sec", "status_std"],
                        "presignedUrls": ["http://minio.local/scratch/ts.parquet"],
                        "rowCount": 2,
                    },
                },
            )
        if str(request.url) == "http://minio.local/scratch/ts.parquet":
            return httpx.Response(200, content=parquet_bytes)
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", workspace_id="ws_1", http_client=http_client)
    ts = ObjectSet(client, "Mfg_ProductionEquipment", EquipmentModel).timeseries("ts_beat_sec")

    pts = ts.points(primary_keys=["EQ300"])
    assert pts["totalPoints"] == 2
    assert pts["series"][0]["summary"]["avg"] == 35.0

    df = ts.to_polars(filters={"equip_code": "EQ300"}, prefer_parquet=True)
    assert df.height == 2
    assert df["beat_sec"].to_list() == [34.2, 35.8]


def test_business_diff_builder():
    diff = (
        BusinessDiffBuilder("custom_op", "manufacturing", "Custom Title", "Custom Summary")
        .add_plan(
            PlanDraft(
                plan_id="PLAN_1",
                label="Plan 1",
                summary="Improve LOB",
                recommended=True,
                kpi_diffs=[KpiDiffItem("lob_pct", "平衡率", 76.0, 90.0, "%")],
            )
        )
        .with_meta(source="python-osdk")
        .build()
    )
    assert diff["recommendedPlanId"] == "PLAN_1"
    assert diff["planComparisons"][0]["kpiDiffs"][0]["delta"] == 14.0
    assert diff["meta"]["source"] == "python-osdk"


def test_geo_accessor_and_value_types_client():
    from loambase_osdk import GeoPoint, ValueTypeMeta

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/objects/Mfg_ProductionLine/geo/plant_location:query":
            body = json.loads(request.content.decode())
            assert body["operation"] == "WITHIN_DISTANCE"
            assert body["radiusMeters"] == 5000.0
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "objectName": "Mfg_ProductionLine",
                        "propertyApiName": "plant_location",
                        "operation": "WITHIN_DISTANCE",
                        "totalMatched": 1,
                        "items": [
                            {
                                "primaryKey": "6_2",
                                "geometry": {"type": "Point", "coordinates": [121.474, 31.231]},
                                "distanceMeters": 72.5,
                                "properties": {"line_code": "6_2"},
                            }
                        ],
                    },
                },
            )
        if request.url.path == "/api/v1/ontology/value-types:convert-unit":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"convertedValue": 1.5, "dimension": "TIME_DURATION"}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", workspace_id="ws_1", http_client=http_client)
    res = ObjectSet(client, "Mfg_ProductionLine", EquipmentModel).geo("plant_location").within_distance(31.2304, 121.4737, 5000.0)
    assert res["totalMatched"] == 1
    assert res["items"][0]["primaryKey"] == "6_2"

    pt = GeoPoint(coordinates=(121.4737, 31.2304))
    assert pt.lon == 121.4737 and pt.lat == 31.2304
    meta = ValueTypeMeta(api_name="mfg_torque_nm", unit="N·m", polarity="TARGET_BAND")
    assert meta.unit == "N·m"
    conv = client.convert_unit("sys.duration_sec", "sys.duration_min", 90.0)
    assert conv["convertedValue"] == 1.5


def test_load_slice_from_payload_and_functions_and_primitives():
    from loambase_osdk import load_slice_from_payload

    # 1. Inline columnar payload
    inline_df = load_slice_from_payload(
        {
            "alias": "equipment",
            "transportMode": "INLINE_COLUMNAR",
            "columns": ["equip_code", "beat_sec"],
            "inlineColumns": {"equip_code": ["EQ100", "EQ200"], "beat_sec": [31.5, 42.0]},
        }
    )
    assert inline_df.height == 2
    assert inline_df["beat_sec"].to_list() == [31.5, 42.0]

    # 2. Presigned parquet payload + functions + primitives
    buf = io.BytesIO()
    pl.DataFrame({"equip_code": ["EQ300", "EQ300"], "beat_sec": [34.0, 36.0]}).write_parquet(buf)
    pq_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://minio:9000/foundry-analytics-scratch/slice.parquet":
            return httpx.Response(200, content=pq_bytes)
        if request.url.path == "/api/v1/functions/calc_health/execute":
            return httpx.Response(200, json={"code": 200, "data": {"health": 94.5}})
        if request.url.path == "/api/v1/functions/calc_health:execute-async":
            return httpx.Response(200, json={"code": 200, "data": {"id": "run-1", "status": "RUNNING"}})
        if request.url.path == "/api/v1/ontology/functions/runs/run-1":
            return httpx.Response(200, json={"code": 200, "data": {"id": "run-1", "status": "SUCCEEDED"}})
        if request.url.path == "/api/v1/functions/mfg_takt_py:simulate":
            body = json.loads(request.content.decode())
            assert body["params"]["lineCode"] == "6_2"
            return httpx.Response(200, json={"code": 200, "data": {"operatorId": "mfg_takt_py", "planComparisons": []}})
        if request.url.path == "/v1/primitives/prim_golden_window:execute":
            return httpx.Response(200, json={"primitiveId": "prim_golden_window", "windows": [{"feature": "temp"}]})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    pq_df = load_slice_from_payload(
        {
            "alias": "beat_ts",
            "transportMode": "PRESIGNED_PARQUET",
            "columns": ["equip_code", "beat_sec"],
            "presignedUrls": ["http://minio:9000/foundry-analytics-scratch/slice.parquet"],
        },
        http_client=http_client,
    )
    assert pq_df.height == 2
    assert pq_df["beat_sec"].mean() == 35.0

    client = LoambaseClient(
        "http://test.local",
        token="tok",
        workspace_id="ws_1",
        http_client=http_client,
        analytics_url="http://analytics.local",
        analytics_token="ana-tok",
    )
    assert client.execute_function("calc_health", {"id": "EQ1"})["health"] == 94.5
    assert client.execute_function_async("calc_health", {"id": "EQ1"})["status"] == "RUNNING"
    assert client.get_function_run("run-1")["status"] == "SUCCEEDED"
    assert client.simulate_function("mfg_takt_py", params={"lineCode": "6_2"})["operatorId"] == "mfg_takt_py"
    assert client.primitives.golden_window(tables={}, params={})["primitiveId"] == "prim_golden_window"
