from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Generic, List, Literal, Optional, Tuple, Type, TypeVar, Union

from pydantic import BaseModel, ValidationError

from loambase_osdk.models import GeoQueryResult, _DictCompatModel

if TYPE_CHECKING:
    from loambase_osdk.client import LoambaseClient

T = TypeVar("T")


class GeoPoint(_DictCompatModel):
    """RFC 7946 GeoJSON Point."""

    type: Literal["Point"] = "Point"
    coordinates: Tuple[float, float]

    @property
    def lon(self) -> float:
        return float(self.coordinates[0])

    @property
    def lat(self) -> float:
        return float(self.coordinates[1])


class GeoShape(_DictCompatModel):
    """RFC 7946 GeoJSON Geometry (Polygon / MultiPolygon / LineString / Point)."""

    type: str
    coordinates: Any


class GeoAccessor(Generic[T]):
    """Typed accessor for GEOPOINT / GEOSHAPE properties bound to an ObjectType."""

    def __init__(
        self,
        client: LoambaseClient,
        object_name: str,
        property_api_name: str,
        model_cls: Optional[Type[T]] = None,
    ) -> None:
        self._client = client
        self._object_name = object_name
        self._property_api_name = property_api_name
        self._model_cls = model_cls

    def _validate_result(self, raw_result: GeoQueryResult[Dict[str, Any]]) -> GeoQueryResult[T]:
        if self._model_cls is None:
            return raw_result  # type: ignore[return-value]

        raw_dict = raw_result.model_dump(by_alias=True, exclude_unset=True)
        model_cls: Any = self._model_cls

        # If wire payload returned `records`, validate directly into `GeoQueryResult[T]`.
        if "records" in raw_result.model_fields_set:
            if hasattr(model_cls, "model_validate"):
                return GeoQueryResult[self._model_cls].model_validate(raw_dict)  # type: ignore[valid-type]
            return raw_result  # type: ignore[return-value]

        # If wire payload returned `GeoQueryRespVO` (`items`), also populate `records`
        # from `item.properties` whenever they match `self._model_cls`.
        extra_items = raw_result.model_extra.get("items") if raw_result.model_extra else None
        if isinstance(extra_items, list) and hasattr(model_cls, "model_validate"):
            validated_records: List[Any] = []
            all_matched = True
            for item in extra_items:
                props = (
                    item.properties
                    if hasattr(item, "properties") and isinstance(item.properties, dict)
                    else item.get("properties")
                    if isinstance(item, dict)
                    else None
                )
                if isinstance(props, dict):
                    try:
                        validated_records.append(model_cls.model_validate(props))
                    except ValidationError:
                        all_matched = False
                        break
                else:
                    all_matched = False
                    break
            if all_matched and validated_records:
                raw_dict["records"] = validated_records
        return GeoQueryResult[self._model_cls].model_validate(raw_dict)  # type: ignore[valid-type]

    def in_bbox(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="BBOX",
            bbox=[min_lon, min_lat, max_lon, max_lat],
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    def within_distance(
        self,
        lat: float,
        lon: float,
        radius_meters: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="WITHIN_DISTANCE",
            center_lat=lat,
            center_lon=lon,
            radius_meters=radius_meters,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    def contains_point(
        self,
        lat: float,
        lon: float,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        res = self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="CONTAINS_POINT",
            point_lat=lat,
            point_lon=lon,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)

    def intersects(
        self,
        geometry: Union[Dict[str, Any], GeoShape, GeoPoint],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 200,
    ) -> GeoQueryResult[T]:
        geom_dict = geometry.model_dump() if isinstance(geometry, BaseModel) else dict(geometry)
        res = self._client.query_geo(
            self._object_name,
            self._property_api_name,
            operation="INTERSECTS",
            geometry=geom_dict,
            filters=filters,
            limit=limit,
        )
        return self._validate_result(res)
