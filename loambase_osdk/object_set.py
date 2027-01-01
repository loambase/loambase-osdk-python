from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Generic,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    overload,
)
from urllib.parse import quote

from pydantic import BaseModel

from loambase_osdk.client import LoambaseClient, _compile_where_to_filters
from loambase_osdk.fields import SortSpec
from loambase_osdk.filters import FilterExpr
from loambase_osdk.geo import GeoAccessor
from loambase_osdk.mutations import (
    AggregateSpec,
    BatchWriteItem,
    BatchWriteMode,
    BatchWriteResult,
    MutationResult,
    PageResult,
    serialize_create_payload,
    serialize_patch_payload,
)
from loambase_osdk.timeseries import TimeSeriesAccessor

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R", bound=BaseModel)
S = TypeVar("S", bound="ObjectSet[Any]")
TSet = TypeVar("TSet", bound="ObjectSet[Any]")


def _bind_client(obj: Any, client: Any) -> Any:
    """Bind `_client` PrivateAttr on hydrated Pydantic models without touching serialized fields."""
    if obj is not None and isinstance(obj, BaseModel):
        private_attrs = getattr(type(obj), "__private_attributes__", None)
        if private_attrs and "_client" in private_attrs:
            obj._client = client
    return obj


def _bind_mutation_result(result: MutationResult[T], client: Any) -> MutationResult[T]:
    if result.snapshot is not None:
        _bind_client(result.snapshot, client)
    return result


def _bind_batch_result(result: BatchWriteResult[T], client: Any) -> BatchWriteResult[T]:
    for item in result.results:
        if item.snapshot is not None:
            _bind_client(item.snapshot, client)
    return result


@dataclass(frozen=True)
class _ParsedPageMeta:
    total: Optional[int]
    current: int
    size: int
    has_exact_total: bool
    has_more: Optional[bool]
    next_cursor: Optional[str]
    masked_properties: Dict[str, str]
    warnings: List[str]


class ObjectSet(Generic[T]):
    """
    Chainable, strongly-typed Ontology ObjectSet query & mutation builder.

    Supports:
    - Typed Pydantic reads (`.fetch()`, `.fetch_page()`, `.iter_records()`, `.get()`, `.first()`, `.count()`, `.aggregate()`, `.traverse()`, `.search_around()`)
    - Direct governed mutations (`.create()`, `.update()`, `.upsert()`, `.delete()`)
    - Batch writes (`.batch_write()`, `.batch_create()`, `.batch_upsert()`, `.batch_update()`, `.batch_delete()`)
    - Semantic link/unlink mutations (`.link()`, `.unlink()`)
    - Zero-copy Polars analytics slices (`.to_polars()`), Time-Series (`.timeseries()`), and Geospatial (`.geo()`)
    """

    def __init__(
        self,
        client: LoambaseClient,
        object_name: str,
        model_cls: Type[T],
        where: Optional[Dict[str, Any]] = None,
        select: Optional[List[str]] = None,
        filters: Optional[Sequence[FilterExpr]] = None,
        sorts: Optional[Sequence[Dict[str, str]]] = None,
        *,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        primary_key_value: Optional[str] = None,
        primary_key_field: Optional[str] = None,
    ) -> None:
        self._client = client
        self._object_name = object_name
        self._model_cls = model_cls
        self._where: Dict[str, Any] = dict(where or {})
        self._select: Optional[List[str]] = list(select) if select else None
        self._filters: List[FilterExpr] = list(filters or [])
        self._sorts: List[Dict[str, str]] = [dict(s) for s in (sorts or [])]
        self._limit: Optional[int] = limit
        self._offset: Optional[int] = offset
        self._primary_key_value: Optional[str] = primary_key_value
        inferred_pk = getattr(model_cls, "PRIMARY_KEY", None)
        self._primary_key_field: Optional[str] = (
            primary_key_field
            if primary_key_field is not None and primary_key_field != ""
            else (str(inferred_pk) if inferred_pk else None)
        )
        self._empty_short_circuit: bool = False

    @property
    def object_name(self) -> str:
        return self._object_name

    @property
    def primary_key_field(self) -> Optional[str]:
        return self._primary_key_field

    def _clone(
        self: S,
        *,
        where: Optional[Dict[str, Any]] = None,
        select: Optional[List[str]] = None,
        replace_select: bool = False,
        filters: Optional[List[FilterExpr]] = None,
        sorts: Optional[List[Dict[str, str]]] = None,
        limit: Optional[int] = None,
        replace_limit: bool = False,
        offset: Optional[int] = None,
        replace_offset: bool = False,
        primary_key_value: Optional[str] = None,
        replace_pk: bool = False,
    ) -> S:
        cloned = type(self)(
            self._client,
            self._object_name,
            self._model_cls,
            where=self._where if where is None else where,
            select=select if replace_select else self._select,
            filters=self._filters if filters is None else filters,
            sorts=self._sorts if sorts is None else sorts,
            limit=limit if replace_limit else self._limit,
            offset=offset if replace_offset else self._offset,
            primary_key_value=primary_key_value if replace_pk else self._primary_key_value,
            primary_key_field=self._primary_key_field,
        )
        cloned._empty_short_circuit = self._empty_short_circuit
        return cloned

    def where(self: S, **filters: Any) -> S:
        merged = dict(self._where)
        for k, v in filters.items():
            if v is not None:
                merged[k] = v
        return self._clone(where=merged)

    def filter(self: S, expr: FilterExpr) -> S:
        """Append a typed `FilterExpr` predicate to this ObjectSet (immutable)."""
        return self._clone(filters=[*self._filters, expr])

    def order_by(self: S, field: Union[str, SortSpec], direction: str = "ASC") -> S:
        """Append a sort rule (`SortSpec` or `(field, 'ASC'|'DESC')`) to this ObjectSet (immutable)."""
        if isinstance(field, SortSpec):
            sort_wire = field.to_wire()
        else:
            dir_upper = direction.strip().upper()
            if dir_upper not in ("ASC", "DESC"):
                raise ValueError(f"Sort direction must be 'ASC' or 'DESC', got {direction!r}")
            sort_wire = {"propertyApiName": field, "direction": dir_upper}
        return self._clone(sorts=[*self._sorts, sort_wire])

    def select(self: S, *properties: str) -> S:
        return self._clone(select=list(properties), replace_select=True)

    def limit(self: S, n: int) -> S:
        if n < 0:
            raise ValueError(f"limit must be >= 0, got {n}")
        return self._clone(limit=int(n), replace_limit=True)

    def offset(self: S, n: int) -> S:
        if n < 0:
            raise ValueError(f"offset must be >= 0, got {n}")
        return self._clone(offset=int(n), replace_offset=True)

    def primary_key(self: S, pk: str) -> S:
        return self._clone(primary_key_value=str(pk), replace_pk=True)

    def _combined_filter_expr(self) -> Optional[FilterExpr]:
        if len(self._filters) == 1:
            return self._filters[0]
        if len(self._filters) > 1:
            return FilterExpr.and_(*self._filters)
        return None

    def _build_query_body(
        self,
        *,
        page_spec: Optional[Dict[str, Any]] = None,
        primary_key_override: Optional[str] = None,
        use_projection: bool = True,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"objectName": self._object_name}
        effective_pk = primary_key_override if primary_key_override is not None else self._primary_key_value
        if effective_pk is not None:
            body["primaryKeyValue"] = str(effective_pk)

        combined = self._combined_filter_expr()
        if combined is not None:
            if self._where:
                where_compiled = _compile_where_to_filters(self._where)
                where_conds = (
                    list(where_compiled["conditions"])
                    if str(where_compiled.get("logicOperator") or "").upper() == "AND"
                    and isinstance(where_compiled.get("conditions"), list)
                    else [where_compiled]
                )
                combined_wire = combined.to_wire()
                if combined.is_group and combined.logic_operator == "AND":
                    body["filters"] = {
                        "logicOperator": "AND",
                        "conditions": [*where_conds, *combined_wire["conditions"]],
                    }
                else:
                    body["filters"] = {
                        "logicOperator": "AND",
                        "conditions": [*where_conds, combined_wire],
                    }
            else:
                body["filters"] = combined.to_root_wire()
        elif self._where:
            body["filters"] = _compile_where_to_filters(self._where)

        if self._sorts:
            body["sorts"] = [dict(s) for s in self._sorts]
        if self._select:
            body["projection"] = {"propertyApiNames": list(self._select)}
        if page_spec is not None:
            body["page"] = page_spec
        return body

    @staticmethod
    def _parse_page_meta(
        data: Mapping[str, Any],
        item_count: int,
        default_current: int,
        default_size: int,
    ) -> _ParsedPageMeta:
        page_obj = data.get("page")
        src: Mapping[str, Any] = page_obj if isinstance(page_obj, Mapping) else data

        current = int(src["current"]) if src.get("current") is not None else default_current
        size = int(src["size"]) if src.get("size") is not None else default_size

        raw_has_exact = src.get("hasExactTotal")
        if raw_has_exact is None and "has_exact_total" in src:
            raw_has_exact = src.get("has_exact_total")

        raw_total = src.get("total")
        if raw_has_exact is False:
            total: Optional[int] = None
            has_exact_total = False
        elif raw_total is not None and not isinstance(raw_total, bool):
            parsed_total = int(raw_total)
            if parsed_total >= 0:
                total = parsed_total
                has_exact_total = True
            else:
                total = None
                has_exact_total = False
        elif "total" in src and raw_total is None:
            total = None
            has_exact_total = False
        elif isinstance(page_obj, Mapping) and raw_has_exact is not True and "total" not in src:
            total = None
            has_exact_total = False
        else:
            total = item_count
            has_exact_total = True

        raw_has_more = src.get("hasMore")
        if raw_has_more is None and "has_more" in src:
            raw_has_more = src.get("has_more")
        has_more: Optional[bool] = raw_has_more if isinstance(raw_has_more, bool) else None

        raw_next_cursor = src.get("nextCursor")
        if raw_next_cursor is None and "next_cursor" in src:
            raw_next_cursor = src.get("next_cursor")
        next_cursor: Optional[str] = (
            str(raw_next_cursor)
            if raw_next_cursor is not None and str(raw_next_cursor) != ""
            else None
        )

        masked_raw = data.get("maskedProperties")
        masked = {str(k): str(v) for k, v in masked_raw.items()} if isinstance(masked_raw, Mapping) else {}
        warnings_raw = data.get("warnings")
        warnings = [str(w) for w in warnings_raw if w is not None] if isinstance(warnings_raw, list) else []
        return _ParsedPageMeta(
            total=total,
            current=current,
            size=size,
            has_exact_total=has_exact_total,
            has_more=has_more,
            next_cursor=next_cursor,
            masked_properties=masked,
            warnings=warnings,
        )

    def _hydrate(self, row: Any) -> T:
        obj = self._model_cls.model_validate(row)
        return _bind_client(obj, self._client)

    def fetch(self, page: Optional[int] = None, page_size: Optional[int] = None) -> List[T]:
        if self._empty_short_circuit:
            return []
        resolved_size = page_size if page_size is not None else (self._limit if self._limit is not None else 100)
        if page is not None:
            resolved_page = page
        elif self._offset is not None and resolved_size > 0:
            resolved_page = (self._offset // resolved_size) + 1
        else:
            resolved_page = 1

        rows = self._client.query_object(
            self._object_name,
            select=self._select,
            where=self._where or None,
            page=resolved_page,
            page_size=resolved_size,
            filters=self._combined_filter_expr(),
            sorts=self._sorts or None,
            primary_key_value=self._primary_key_value,
        )
        return [self._hydrate(r) for r in rows]

    def fetch_page(
        self,
        page: Optional[int] = None,
        page_size: Optional[int] = None,
    ) -> PageResult[T]:
        resolved_size = page_size if page_size is not None else (self._limit if self._limit is not None else 20)
        if page is not None:
            resolved_page = page
        elif self._offset is not None and resolved_size > 0:
            resolved_page = (self._offset // resolved_size) + 1
        else:
            resolved_page = 1

        if self._empty_short_circuit:
            return PageResult[T](
                records=[],
                total=0,
                current=resolved_page,
                size=resolved_size,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )

        body = self._build_query_body(page_spec={"current": resolved_page, "size": resolved_size})
        raw = self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        if raw_records is None:
            raw_records = data.get("items")
        record_list = list(raw_records) if isinstance(raw_records, list) else []
        validated = [self._hydrate(r) for r in record_list]
        meta = self._parse_page_meta(data, len(validated), resolved_page, resolved_size)
        return PageResult[T](
            records=validated,
            total=meta.total,
            current=meta.current,
            size=meta.size,
            has_exact_total=meta.has_exact_total,
            has_more=meta.has_more,
            next_cursor=meta.next_cursor,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    def iter_records(self, page_size: int = 200) -> Iterator[T]:
        """Lazily iterate over matching records page-by-page."""
        if page_size <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if self._empty_short_circuit:
            return
        current_page = (self._offset // page_size) + 1 if (self._offset is not None and self._offset > 0) else 1
        yielded = 0
        while True:
            if self._limit is not None:
                remaining = self._limit - yielded
                if remaining <= 0:
                    return
                req_size = min(page_size, remaining)
            else:
                req_size = page_size

            page_res = self.fetch_page(page=current_page, page_size=req_size)
            if not page_res.records:
                return
            for record in page_res.records:
                yield record
                yielded += 1
                if self._limit is not None and yielded >= self._limit:
                    return
            if page_res.has_more is False or len(page_res.records) < req_size:
                return
            if page_res.has_exact_total and page_res.total is not None:
                if page_res.size > 0 and (page_res.current * page_res.size) >= page_res.total:
                    return
            current_page += 1

    def get(self, pk: str) -> Optional[T]:
        if self._empty_short_circuit:
            return None
        page = self.primary_key(str(pk)).fetch_page(page=1, page_size=1)
        return page.records[0] if page.records else None

    def first(self) -> Optional[T]:
        if self._empty_short_circuit:
            return None
        page = self.limit(1).fetch_page(page=1, page_size=1)
        return page.records[0] if page.records else None

    def count(self) -> int:
        if self._empty_short_circuit:
            return 0
        body = self._build_query_body(page_spec={"current": 1, "size": 1, "countTotal": True})
        raw = self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        records = data.get("records")
        rec_len = len(records) if isinstance(records, list) else 0
        meta = self._parse_page_meta(data, rec_len, 1, 1)
        return meta.total if meta.total is not None else rec_len

    @overload
    def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: Type[R],
    ) -> PageResult[R]: ...

    @overload
    def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: None = None,
    ) -> PageResult[Dict[str, Any]]: ...

    def aggregate(
        self,
        aggregates: Sequence[Union[AggregateSpec, Mapping[str, Any]]],
        group_by: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        *,
        row_model: Optional[Type[R]] = None,
    ) -> PageResult[Any]:
        agg_wire = [
            spec.to_wire() if isinstance(spec, AggregateSpec) else dict(spec)
            for spec in aggregates
        ]
        if not agg_wire:
            raise ValueError("aggregates must not be empty")
        if self._empty_short_circuit:
            return PageResult(
                records=[],
                total=0,
                current=1,
                size=20,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )

        body = self._build_query_body()
        body["aggregations"] = agg_wire
        body["aggregates"] = agg_wire
        if group_by:
            gb_wire = []
            for item in group_by:
                if isinstance(item, str) and item.strip():
                    gb_wire.append({"propertyApiName": item.strip()})
                elif isinstance(item, Mapping):
                    gb_wire.append(dict(item))
            if gb_wire:
                body["groupBy"] = gb_wire

        raw = self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_rows = data.get("aggregations")
        if not isinstance(raw_rows, list) or len(raw_rows) == 0:
            raw_rows = data.get("records")
        row_dicts = [dict(r) for r in raw_rows if isinstance(r, Mapping)] if isinstance(raw_rows, list) else []
        parsed_rows: List[Any] = (
            [row_model.model_validate(r) for r in row_dicts] if row_model is not None else row_dicts
        )
        meta = self._parse_page_meta(data, len(parsed_rows), 1, len(parsed_rows) or 20)
        return PageResult(
            records=parsed_rows,
            total=meta.total,
            current=meta.current,
            size=meta.size,
            has_exact_total=meta.has_exact_total,
            has_more=meta.has_more,
            next_cursor=meta.next_cursor,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    @overload
    def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: Type[R],
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[R]: ...

    @overload
    def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: None = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[Dict[str, Any]]: ...

    def traverse(
        self,
        link_name: str,
        primary_key: Optional[str] = None,
        *,
        target_model: Optional[Type[R]] = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> PageResult[Any]:
        if not (link_name or "").strip():
            raise ValueError("link_name must not be empty")
        if self._empty_short_circuit:
            return PageResult(
                records=[],
                total=0,
                current=1,
                size=limit or 0,
                has_exact_total=True,
                has_more=False,
                next_cursor=None,
            )
        join_spec: Dict[str, Any] = {
            "linkName": link_name,
            "alias": link_name,
            "projection": {"all": True},
        }
        if target_filter is not None:
            join_spec["filters"] = target_filter.to_root_wire()
        if limit is not None or offset is not None:
            j_size = limit if limit is not None else 20
            j_current = (offset // j_size) + 1 if (offset is not None and j_size > 0) else 1
            join_spec["page"] = {"current": j_current, "size": j_size}

        body = self._build_query_body(
            primary_key_override=str(primary_key) if primary_key is not None else None
        )
        body["joins"] = [join_spec]

        raw = self._client._request_json("POST", "/api/v1/ontology/query", body)
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        raw_records = data.get("records")
        joined_dicts: List[Dict[str, Any]] = []
        if isinstance(raw_records, list):
            for rec in raw_records:
                if not isinstance(rec, Mapping):
                    continue
                joined = rec.get(link_name)
                if isinstance(joined, list):
                    for item in joined:
                        if isinstance(item, Mapping):
                            joined_dicts.append(dict(item))
                elif isinstance(joined, Mapping):
                    joined_dicts.append(dict(joined))

        parsed: List[Any] = (
            [_bind_client(target_model.model_validate(item), self._client) for item in joined_dicts]
            if target_model is not None
            else joined_dicts
        )
        meta = self._parse_page_meta(data, len(parsed), 1, limit or len(parsed))
        return PageResult(
            records=parsed,
            total=len(parsed),
            current=1,
            size=limit if limit is not None else len(parsed),
            has_exact_total=True,
            has_more=False,
            next_cursor=None,
            masked_properties=meta.masked_properties,
            warnings=meta.warnings,
        )

    @overload
    def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: Type[TSet],
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> TSet: ...

    @overload
    def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: None = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> ObjectSet[R]: ...

    def search_around(
        self,
        link_name: str,
        target_object_name: str,
        target_model: Type[R],
        target_pk_field: str,
        *,
        target_set_cls: Optional[Type[TSet]] = None,
        target_filter: Optional[FilterExpr] = None,
        limit: Optional[int] = None,
    ) -> Any:
        """Traverse ``link_name`` from the current ObjectSet and return a new target ObjectSet.

        Collects unique linked target primary keys via ``joins`` and returns a new
        ``ObjectSet[R]`` (or ``target_set_cls``) filtered by ``FilterExpr.in_(target_pk_field, pks)``,
        or an empty short-circuit ObjectSet when no linked records exist.
        """
        set_factory: Any = target_set_cls or ObjectSet
        if self._empty_short_circuit:
            empty_set = set_factory(
                self._client,
                target_object_name,
                target_model,
                primary_key_field=target_pk_field,
            )
            empty_set._empty_short_circuit = True
            return empty_set

        trav = self.traverse(
            link_name,
            target_filter=target_filter,
            limit=limit,
        )
        seen: set[str] = set()
        target_pks: List[str] = []
        for item in trav.records:
            if not isinstance(item, Mapping):
                continue
            pk_val = item.get(target_pk_field)
            if pk_val is not None:
                pk_str = str(pk_val)
                if pk_str not in seen:
                    seen.add(pk_str)
                    target_pks.append(pk_str)

        if not target_pks:
            empty_set = set_factory(
                self._client,
                target_object_name,
                target_model,
                primary_key_field=target_pk_field,
            )
            empty_set._empty_short_circuit = True
            return empty_set

        return set_factory(
            self._client,
            target_object_name,
            target_model,
            filters=[FilterExpr.in_(target_pk_field, target_pks)],
            primary_key_field=target_pk_field,
        )

    # ==================== Direct CRUD & Batch Mutations ====================

    def _resolve_pk_from_payload(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        serialized: Dict[str, Any],
        explicit_pk: Optional[str] = None,
    ) -> Optional[str]:
        if explicit_pk is not None and str(explicit_pk) != "":
            return str(explicit_pk)
        if self._primary_key_field:
            if self._primary_key_field in serialized and serialized[self._primary_key_field] is not None:
                return str(serialized[self._primary_key_field])
            if isinstance(payload, BaseModel) and hasattr(payload, self._primary_key_field):
                val = getattr(payload, self._primary_key_field)
                if val is not None:
                    return str(val)
        return None

    def create(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        *,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        props = serialize_create_payload(payload)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = self._client._request_json(
            "POST",
            path,
            {
                "objectName": self._object_name,
                "propertiesByPropertyApiName": props,
            },
            per_request_headers=headers,
        )
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    def update(
        self,
        primary_key: str,
        patch: Union[BaseModel, Mapping[str, Any]],
        *,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        updates = serialize_patch_payload(patch)
        pk_str = str(primary_key)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/{quote(pk_str, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = self._client._request_json(
            "PUT",
            path,
            {
                "objectName": self._object_name,
                "primaryKeyValue": pk_str,
                "updatesByPropertyApiName": updates,
            },
            per_request_headers=headers,
        )
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    def upsert(
        self,
        payload: Union[BaseModel, Mapping[str, Any]],
        *,
        primary_key: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        props = serialize_create_payload(payload)
        resolved_pk = self._resolve_pk_from_payload(payload, props, explicit_pk=primary_key)
        body: Dict[str, Any] = {
            "objectName": self._object_name,
            "propertiesByPropertyApiName": props,
        }
        if resolved_pk is not None:
            body["primaryKeyValue"] = resolved_pk
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/upsert"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = self._client._request_json("POST", path, body, per_request_headers=headers)
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    def delete(
        self,
        primary_key: str,
        *,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> MutationResult[T]:
        pk_str = str(primary_key)
        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}/{quote(pk_str, safe='')}"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        body: Optional[Dict[str, Any]] = None
        if hard_delete is not None:
            body = {
                "objectName": self._object_name,
                "primaryKeyValue": pk_str,
                "hardDelete": bool(hard_delete),
            }
        raw = self._client._request_json("DELETE", path, body, per_request_headers=headers)
        return _bind_mutation_result(
            MutationResult[T].from_wire(self._object_name, raw, self._model_cls),
            self._client,
        )

    def batch_write(
        self,
        mode: BatchWriteMode,
        items: Sequence[Union[BatchWriteItem, Mapping[str, Any]]],
        *,
        atomic: bool = True,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        mode_upper = str(mode).strip().upper()
        if mode_upper not in ("CREATE", "UPSERT", "UPDATE", "DELETE"):
            raise ValueError(f"Unsupported batch_write mode: {mode!r}")

        wire_items: List[Dict[str, Any]] = []
        for raw_item in items:
            item = raw_item if isinstance(raw_item, BatchWriteItem) else BatchWriteItem.model_validate(raw_item)
            wire_item: Dict[str, Any] = {}
            pk_val = item.primary_key_value
            if item.properties is not None:
                if mode_upper == "UPDATE":
                    props = serialize_patch_payload(item.properties)
                else:
                    props = serialize_create_payload(item.properties)
                if mode_upper == "UPSERT" and pk_val is None:
                    pk_val = self._resolve_pk_from_payload(item.properties, props)
                wire_item["propertiesByPropertyApiName"] = props
            if pk_val is not None:
                wire_item["primaryKeyValue"] = str(pk_val)
            wire_items.append(wire_item)

        body: Dict[str, Any] = {
            "objectName": self._object_name,
            "mode": mode_upper,
            "atomic": bool(atomic),
            "items": wire_items,
        }
        if hard_delete is not None:
            body["hardDelete"] = bool(hard_delete)

        path = f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}:batch-write"
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        raw = self._client._request_json("POST", path, body, per_request_headers=headers)
        return _bind_batch_result(
            BatchWriteResult[T].from_wire(
                self._object_name,
                raw,
                self._model_cls,
                default_mode=mode_upper,
                default_atomic=atomic,
            ),
            self._client,
        )

    def batch_create(
        self,
        items: Sequence[Union[BaseModel, Dict[str, Any], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [
            item if isinstance(item, BatchWriteItem) else BatchWriteItem(properties=item)
            for item in items
        ]
        return self.batch_write("CREATE", normalized, atomic=atomic, idempotency_key=idempotency_key)

    def batch_upsert(
        self,
        items: Sequence[Union[BaseModel, Dict[str, Any], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [
            item if isinstance(item, BatchWriteItem) else BatchWriteItem(properties=item)
            for item in items
        ]
        return self.batch_write("UPSERT", normalized, atomic=atomic, idempotency_key=idempotency_key)

    def batch_update(
        self,
        items: Sequence[Union[Tuple[str, Union[BaseModel, Dict[str, Any]]], BatchWriteItem]],
        *,
        atomic: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized: List[BatchWriteItem] = []
        for item in items:
            if isinstance(item, BatchWriteItem):
                normalized.append(item)
            else:
                pk, patch = item
                normalized.append(BatchWriteItem(primary_key_value=str(pk), properties=patch))
        return self.batch_write("UPDATE", normalized, atomic=atomic, idempotency_key=idempotency_key)

    def batch_delete(
        self,
        primary_keys: Sequence[str],
        *,
        atomic: bool = True,
        hard_delete: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
    ) -> BatchWriteResult[T]:
        normalized = [BatchWriteItem(primary_key_value=str(pk)) for pk in primary_keys]
        return self.batch_write(
            "DELETE",
            normalized,
            atomic=atomic,
            hard_delete=hard_delete,
            idempotency_key=idempotency_key,
        )

    # ==================== Link / Unlink Mutations ====================

    def link(
        self,
        source_primary_key: str,
        link_name: str,
        target_primary_key: str,
    ) -> MutationResult[Dict[str, Any]]:
        path = (
            f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
            f"/{quote(str(source_primary_key), safe='')}"
            f"/links/{quote(link_name, safe='')}"
        )
        raw = self._client._request_json(
            "POST",
            path,
            {"targetPrimaryKey": str(target_primary_key)},
        )
        return MutationResult[Dict[str, Any]].from_wire(self._object_name, raw)

    def unlink(
        self,
        source_primary_key: str,
        link_name: str,
        target_primary_key: str,
    ) -> MutationResult[Dict[str, Any]]:
        path = (
            f"/api/v1/ontology/objects/{quote(self._object_name, safe='')}"
            f"/{quote(str(source_primary_key), safe='')}"
            f"/links/{quote(link_name, safe='')}"
        )
        raw = self._client._request_json(
            "DELETE",
            path,
            {"targetPrimaryKey": str(target_primary_key)},
        )
        return MutationResult[Dict[str, Any]].from_wire(self._object_name, raw)

    # ==================== Analytics / Time-Series / Geo ====================

    def to_polars(self, max_rows: int = 50_000, prefer_parquet: bool = False) -> Any:
        """Fetch this governed ObjectSet directly into a Polars DataFrame via `/api/v1/ontology/slices`."""
        slice_vo = self._client.export_slice(
            object_name=self._object_name,
            select_properties=self._select,
            exact_filters=self._where or None,
            max_rows=max_rows,
            prefer_presigned_parquet=prefer_parquet,
        )
        return self._client.slice_to_polars(slice_vo)

    def timeseries(self, property_api_name: str) -> TimeSeriesAccessor:
        return TimeSeriesAccessor(self._client, self._object_name, property_api_name)

    def geo(self, property_api_name: str) -> GeoAccessor[T]:
        return GeoAccessor(self._client, self._object_name, property_api_name, model_cls=self._model_cls)


__all__ = ["ObjectSet"]
