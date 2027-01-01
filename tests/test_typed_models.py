from __future__ import annotations

import json
from decimal import Decimal
from typing import Annotated, Any, Dict, List, Optional, get_args

import httpx
import pytest
from pydantic import BaseModel, Field

from loambase_osdk import (
    FunctionRunResult,
    GeoAccessor,
    GeoMatchedItem,
    GeoPoint,
    GeoQueryResult,
    GeoShape,
    LoambaseClient,
    ObjectSet,
    TimeSeriesBucket,
    TimeSeriesPoint,
    TimeSeriesResult,
    TimeSeriesSummary,
    UnitConversionResult,
    ValueTypeInfo,
    ValueTypeMeta,
    _DictCompatModel,
)


class SampleCompatModel(_DictCompatModel):
    camel_field: str = Field(alias="camelField")
    optional_note: Optional[str] = Field(default=None, alias="optionalNote")
    count: int = 0


class EquipmentRecord(BaseModel):
    equip_id: str
    equip_name: Optional[str] = None
    station: Optional[str] = None


class ProductionLineRecord(BaseModel):
    line_code: Optional[str] = None


class PricingInput(BaseModel):
    order_id: str = Field(alias="orderId")
    unit_price: Decimal = Field(alias="unitPrice")
    note: Optional[str] = None


class PricingOutput(_DictCompatModel):
    total_amount: Decimal = Field(alias="totalAmount")
    currency: str = "CNY"


def test_dict_compat_model_full_mapping_and_serialization():
    m = SampleCompatModel.model_validate(
        {"camelField": "alpha", "count": 3, "extraPayload": {"nested": True}}
    )

    # Typed attribute access
    assert m.camel_field == "alpha"
    assert m.count == 3
    assert m.optional_note is None

    # Dict-style access via alias, snake_case field name, and extra key
    assert m["camelField"] == "alpha"
    assert m["camel_field"] == "alpha"
    assert m["count"] == 3
    assert m["extraPayload"] == {"nested": True}
    with pytest.raises(KeyError):
        _ = m["does_not_exist"]

    # .get() semantics (including unset None field returning custom default)
    assert m.get("camelField") == "alpha"
    assert m.get("camel_field") == "alpha"
    assert m.get("extraPayload") == {"nested": True}
    assert m.get("optionalNote") is None
    assert m.get("optionalNote", "fallback") == "fallback"
    assert m.get("missing", 42) == 42

    # __contains__ semantics
    assert "camelField" in m
    assert "camel_field" in m
    assert "count" in m
    assert "extraPayload" in m
    assert "optionalNote" not in m
    assert "missing" not in m
    assert 123 not in m

    # keys / items / values / dict() / unpacking
    assert set(m.keys()) == {"camelField", "count", "extraPayload"}
    assert dict(m.items()) == {
        "camelField": "alpha",
        "count": 3,
        "extraPayload": {"nested": True},
    }
    assert len(list(m.values())) == 3
    assert dict(m) == {"camelField": "alpha", "count": 3, "extraPayload": {"nested": True}}
    assert {**m} == {"camelField": "alpha", "count": 3, "extraPayload": {"nested": True}}

    # Equality against another model and against plain dicts
    same = SampleCompatModel(camel_field="alpha", count=3, extraPayload={"nested": True})
    assert m == same
    assert m == {"camelField": "alpha", "count": 3, "extraPayload": {"nested": True}}
    assert m != {"camelField": "beta", "count": 3}

    # Clean JSON serialization via model_dump(by_alias=True)
    raw_json = json.dumps(m.model_dump(by_alias=True))
    parsed = json.loads(raw_json)
    assert parsed["camelField"] == "alpha"
    assert parsed["extraPayload"] == {"nested": True}


def test_timeseries_typed_and_dict_compat():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/objects/Equipment/timeseries/ts_temp:query":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "objectName": "Equipment",
                        "propertyApiName": "ts_temp",
                        "valueType": "sys.temperature_c",
                        "unit": "°C",
                        "totalPoints": 3,
                        "truncated": False,
                        "series": [
                            {
                                "primaryKey": "EQ-01",
                                "seriesKey": "EQ-01-ALT",
                                "summary": {
                                    "count": 3,
                                    "min": 21.5,
                                    "max": 25.0,
                                    "avg": 23.25,
                                    "p50": 23.25,
                                    "p95": 24.9,
                                    "stddev": 1.2,
                                    "latestValue": "25.00",
                                    "latestTimestamp": "2026-12-31T10:02:00Z",
                                },
                                "points": [
                                    {"timestamp": "2026-12-31T10:00:00Z", "value": 21.5, "extra": {"shift": "A"}},
                                    {"timestamp": "2026-12-31T10:01:00Z", "value": "23.250"},
                                    {"timestamp": "2026-12-31T10:02:00Z", "value": "RUN"},
                                ],
                            },
                            {
                                "seriesKey": "EQ-02",
                                "points": [
                                    {"timestamp": "2026-12-31T10:00:00Z", "value": True},
                                    {"timestamp": "2026-12-31T10:01:00Z", "value": None},
                                ],
                            },
                        ],
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", http_client=http_client)
    ts = ObjectSet(client, "Equipment", EquipmentRecord).timeseries("ts_temp").points(primary_keys=["EQ-01"])

    # Typed access
    assert isinstance(ts, TimeSeriesResult)
    assert ts.object_name == "Equipment"
    assert ts.property_api_name == "ts_temp"
    assert ts.value_type == "sys.temperature_c"
    assert ts.unit == "°C"
    assert ts.total_points == 3
    assert ts.truncated is False
    assert len(ts.series) == 2

    b0 = ts.series[0]
    assert isinstance(b0, TimeSeriesBucket)
    assert b0.effective_key == "EQ-01"
    assert ts.series[1].effective_key == "EQ-02"

    assert isinstance(b0.summary, TimeSeriesSummary)
    assert b0.summary.avg == 23.25
    assert b0.summary.latest_value == "25.00"
    assert b0.summary.latest_timestamp == "2026-12-31T10:02:00Z"

    p0, p1, p2 = b0.points
    assert isinstance(p0, TimeSeriesPoint)
    assert p0.float_value == 21.5
    assert p0.decimal_value == Decimal("21.5")
    assert p0.extra == {"shift": "A"}
    assert p1.float_value == 23.25
    assert p1.decimal_value == Decimal("23.250")
    assert p2.float_value is None
    assert p2.decimal_value is None
    # bool & None values must NOT coerce to float/Decimal
    assert ts.series[1].points[0].float_value is None
    assert ts.series[1].points[0].decimal_value is None
    assert ts.series[1].points[1].float_value is None
    assert ts.series[1].points[1].decimal_value is None

    # 100% backward-compatible dict access
    assert ts["totalPoints"] == 3
    assert ts.get("objectName") == "Equipment"
    assert ts["series"][0]["points"][0]["value"] == 21.5
    assert ts["series"][0]["summary"]["latestValue"] == "25.00"
    assert json.loads(json.dumps(ts.model_dump(by_alias=True)))["totalPoints"] == 3


def test_geo_query_typed_records_and_legacy_items_compat():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if request.url.path == "/api/v1/ontology/objects/Equipment/geo/location:query":
            op = body["operation"]
            if op in ("BBOX", "WITHIN_DISTANCE", "CONTAINS_POINT", "INTERSECTS"):
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "records": [
                                {"equip_id": "EQ-100", "equip_name": "Grinder", "station": "OP10"},
                                {"equip_id": "EQ-200", "equip_name": "Press", "station": "OP20"},
                            ],
                            "total": 2,
                            "maskedProperties": {"secret_serial": "MASKED"},
                        },
                    },
                )
        if request.url.path == "/api/v1/ontology/objects/ProductionLine/geo/plant_loc:query":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "objectName": "ProductionLine",
                        "propertyApiName": "plant_loc",
                        "operation": "WITHIN_DISTANCE",
                        "totalMatched": 1,
                        "items": [
                            {
                                "primaryKey": "LINE-6-2",
                                "geometry": {"type": "Point", "coordinates": [121.474, 31.231]},
                                "distanceMeters": 72.5,
                                "properties": {"line_code": "6_2"},
                            }
                        ],
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", http_client=http_client)

    equip_geo = ObjectSet(client, "Equipment", EquipmentRecord).geo("location")
    assert isinstance(equip_geo, GeoAccessor)

    # All 4 spatial operations validate records into List[EquipmentRecord]
    res_bbox = equip_geo.in_bbox(120.0, 30.0, 122.0, 32.0)
    assert isinstance(res_bbox, GeoQueryResult)
    assert len(res_bbox.records) == 2
    assert isinstance(res_bbox.records[0], EquipmentRecord)
    assert res_bbox.records[0].equip_id == "EQ-100"
    assert res_bbox.total == 2
    assert res_bbox.masked_properties == {"secret_serial": "MASKED"}
    # Dict-compat access
    assert res_bbox.get("total") == 2
    assert res_bbox["maskedProperties"] == {"secret_serial": "MASKED"}

    res_dist = equip_geo.within_distance(31.23, 121.47, 1000.0)
    assert res_dist.records[1].equip_id == "EQ-200"

    res_pt = equip_geo.contains_point(31.23, 121.47)
    assert res_pt.records[0].station == "OP10"

    poly = GeoShape(type="Polygon", coordinates=[[[121.0, 31.0], [122.0, 31.0], [122.0, 32.0], [121.0, 31.0]]])
    res_inter = equip_geo.intersects(poly)
    assert res_inter.total == 2

    # Direct client.query_geo returns GeoQueryResult[Dict[str, Any]]
    raw_geo = client.query_geo("Equipment", "location", operation="BBOX", bbox=[120.0, 30.0, 122.0, 32.0])
    assert isinstance(raw_geo, GeoQueryResult)
    assert isinstance(raw_geo.records[0], dict)
    assert raw_geo.records[0]["equip_id"] == "EQ-100"
    assert raw_geo["records"][0]["equip_id"] == "EQ-100"

    # GeoQueryRespVO (`totalMatched` + `items`) supports BOTH typed records and legacy items access
    line_geo = ObjectSet(client, "ProductionLine", ProductionLineRecord).geo("plant_loc").within_distance(
        31.23, 121.47, 500.0
    )
    assert line_geo.total == 1
    assert line_geo.total_matched == 1
    assert line_geo["totalMatched"] == 1
    assert isinstance(line_geo["items"][0], GeoMatchedItem)
    assert line_geo["items"][0]["primaryKey"] == "LINE-6-2"
    assert line_geo["items"][0].distance_meters == 72.5
    assert len(line_geo.records) == 1
    assert line_geo.records[0].line_code == "6_2"
    # .items() dict method is NOT shadowed by extra "items" key
    assert "items" in dict(line_geo.items())

    # GeoPoint dict-compat + properties
    gp = GeoPoint(coordinates=(121.47, 31.23))
    assert gp.lon == 121.47 and gp.lat == 31.23
    assert gp["type"] == "Point"


def test_value_types_and_unit_conversion_typed_and_dict_compat():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ontology/value-types":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": [
                        {
                            "name": "sys.duration_sec",
                            "apiName": "sys.duration_sec",
                            "displayName": "时长(秒)",
                            "baseType": "DOUBLE",
                            "unit": "s",
                            "dimension": "TIME_DURATION",
                            "polarity": "LOWER_IS_BETTER",
                            "minVal": 0.0,
                            "maxVal": 86400.0,
                        },
                        {
                            "apiName": "mfg_torque_nm",
                            "displayName": "扭力",
                            "baseType": "DOUBLE",
                            "unit": {"symbol": "N·m", "dimension": "TORQUE"},
                            "semantics": {"polarity": "TARGET_BAND"},
                            "validation": {"min": 10.0, "max": 80.0},
                        },
                    ],
                },
            )
        if request.url.path == "/api/v1/ontology/value-types:convert-unit":
            body = json.loads(request.content.decode())
            if body["fromValueType"] == "sys.duration_sec":
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "fromValueType": "sys.duration_sec",
                            "toValueType": "sys.duration_min",
                            "inputValue": 90.0,
                            "convertedValue": 1.5,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "fromValueType": "sys.mass_g",
                        "toValueType": "sys.mass_kg",
                        "sourceValue": 2500.0,
                        "convertedValue": 2.5,
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", http_client=http_client)

    vts = client.list_value_types()
    assert len(vts) == 2
    assert isinstance(vts[0], ValueTypeInfo)
    assert vts[0].name == "sys.duration_sec"
    assert vts[0].api_name == "sys.duration_sec"
    assert vts[0].display_name == "时长(秒)"
    assert vts[0].base_type == "DOUBLE"
    assert vts[0].unit == "s"
    assert vts[0].dimension == "TIME_DURATION"
    assert vts[0].polarity == "LOWER_IS_BETTER"
    assert vts[0].min_val == 0.0
    assert vts[0].max_val == 86400.0
    assert vts[0].get("name") == "sys.duration_sec"
    assert vts[0]["apiName"] == "sys.duration_sec"

    # Nested ValueTypeSpecDTO format also extracts dimension/polarity/min_val/max_val cleanly
    assert vts[1].effective_name == "mfg_torque_nm"
    assert vts[1].unit_symbol == "N·m"
    assert vts[1].dimension == "TORQUE"
    assert vts[1].polarity == "TARGET_BAND"
    assert vts[1].min_val == 10.0
    assert vts[1].max_val == 80.0

    # ValueTypeMeta remains usable inside typing.Annotated
    TorqueType = Annotated[float, ValueTypeMeta(api_name="mfg_torque_nm", unit="N·m", min_val=10.0, max_val=80.0)]
    meta_arg = get_args(TorqueType)[1]
    assert isinstance(meta_arg, ValueTypeMeta)
    assert meta_arg.api_name == "mfg_torque_nm"

    # UnitConversionResult — typed & dict-compat
    converted = client.convert_unit("sys.duration_sec", "sys.duration_min", 90.0)
    assert isinstance(converted, UnitConversionResult)
    assert converted.from_value_type == "sys.duration_sec"
    assert converted.to_value_type == "sys.duration_min"
    assert converted.input_value == 90.0
    assert converted.converted_value == 1.5
    assert converted["convertedValue"] == 1.5
    assert converted.get("convertedValue") == 1.5

    # Java sourceValue coercion into input_value
    converted_mass = client.convert_unit("sys.mass_g", "sys.mass_kg", 2500.0)
    assert converted_mass.input_value == 2500.0
    assert converted_mass.converted_value == 2.5
    assert converted_mass["sourceValue"] == 2500.0


def test_functions_typed_models_and_dict_compat():
    captured_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            captured_payloads.append(json.loads(request.content.decode()))
        if request.url.path == "/api/v1/functions/calc_price/execute":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"totalAmount": "199.95", "currency": "USD"}},
            )
        if request.url.path == "/api/v1/functions/calc_price_envelope/execute":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "runId": "run-env-1",
                        "apiName": "calc_price_envelope",
                        "status": "SUCCEEDED",
                        "output": {"totalAmount": "88.50", "currency": "EUR"},
                        "traceId": "tr-99",
                    },
                },
            )
        if request.url.path == "/api/v1/functions/scalar_fn/execute":
            return httpx.Response(200, json={"code": 200, "data": 42})
        if request.url.path == "/api/v1/functions/calc_price:execute-async":
            return httpx.Response(
                200,
                json={"code": 200, "data": {"runId": "run-async-7", "apiName": "calc_price", "status": "RUNNING"}},
            )
        if request.url.path == "/api/v1/ontology/functions/runs/run-async-7":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "id": "run-async-7",
                        "apiName": "calc_price",
                        "status": "SUCCEEDED",
                        "resultJson": {"totalAmount": "320.00", "currency": "CNY"},
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LoambaseClient("http://test.local", token="tok", http_client=http_client)

    req_model = PricingInput(orderId="ORD-1", unitPrice=Decimal("99.975"))

    # 1. Sync with Pydantic BaseModel payload & response_model
    typed_out = client.execute_function("calc_price", req_model, response_model=PricingOutput)
    assert isinstance(typed_out, PricingOutput)
    assert typed_out.total_amount == Decimal("199.95")
    assert typed_out.currency == "USD"
    assert typed_out["totalAmount"] == Decimal("199.95")
    assert captured_payloads[0] == {"orderId": "ORD-1", "unitPrice": "99.975"}

    # 2. Sync with envelope + response_model unwraps `output`
    unwrapped = client.execute_function("calc_price_envelope", {"orderId": "ORD-2"}, response_model=PricingOutput)
    assert isinstance(unwrapped, PricingOutput)
    assert unwrapped.total_amount == Decimal("88.50")
    assert unwrapped.currency == "EUR"

    # 3. Sync without response_model returns FunctionRunResult (dict-compat + output_as)
    fn_res = client.execute_function("calc_price_envelope", {"orderId": "ORD-2"})
    assert isinstance(fn_res, FunctionRunResult)
    assert fn_res.run_id == "run-env-1"
    assert fn_res.status == "SUCCEEDED"
    assert fn_res.trace_id == "tr-99"
    assert fn_res.get("status") == "SUCCEEDED"
    assert fn_res["runId"] == "run-env-1"
    parsed_out = fn_res.output_as(PricingOutput)
    assert parsed_out.total_amount == Decimal("88.50")

    # Direct sync payload (without envelope) also works with both dict-access and output_as
    direct_res = client.execute_function("calc_price", {"orderId": "ORD-1"})
    assert isinstance(direct_res, FunctionRunResult)
    assert direct_res["totalAmount"] == "199.95"
    assert direct_res.output_as(PricingOutput).total_amount == Decimal("199.95")

    # 4. Sync scalar return stays raw value
    assert client.execute_function("scalar_fn") == 42

    # 5. Async submit with Pydantic BaseModel payload & polling get_function_run
    async_run = client.execute_function_async("calc_price", req_model)
    assert isinstance(async_run, FunctionRunResult)
    assert async_run.run_id == "run-async-7"
    assert async_run.effective_run_id == "run-async-7"
    assert async_run.status == "RUNNING"
    assert async_run.get("status") == "RUNNING"

    polled = client.get_function_run("run-async-7")
    assert isinstance(polled, FunctionRunResult)
    assert polled.id == "run-async-7"
    assert polled.effective_run_id == "run-async-7"
    assert polled.status == "SUCCEEDED"
    assert polled["status"] == "SUCCEEDED"
    polled_out = polled.output_as(PricingOutput)
    assert polled_out.total_amount == Decimal("320.00")
    assert polled_out.currency == "CNY"
