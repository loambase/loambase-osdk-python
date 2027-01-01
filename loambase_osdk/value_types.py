from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union

from loambase_osdk.models import ValueTypeInfo


@dataclass(frozen=True)
class ValueTypeMeta:
    """Semantic ValueType metadata attached via `typing.Annotated` on generated Python OSDK models."""

    api_name: str
    unit: Optional[str] = None
    dimension: Optional[str] = None
    polarity: Optional[str] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None

    @classmethod
    def from_spec(cls, spec: Union[ValueTypeInfo, Mapping[str, Any]]) -> ValueTypeMeta:
        """Build a `ValueTypeMeta` from a real `ValueTypeSpecDTO` dict or `ValueTypeInfo`."""
        info = spec if isinstance(spec, ValueTypeInfo) else ValueTypeInfo.model_validate(dict(spec))
        return cls(
            api_name=info.effective_name,
            unit=info.unit_symbol,
            dimension=info.dimension,
            polarity=info.polarity,
            min_val=info.min_val,
            max_val=info.max_val,
        )


__all__ = ["ValueTypeMeta", "ValueTypeInfo"]
