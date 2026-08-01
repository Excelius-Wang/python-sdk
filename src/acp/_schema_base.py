from __future__ import annotations

from typing import Any, Literal, get_args, get_origin

import pydantic
from pydantic import (
    ConfigDict,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from ._deserialize import use_default_on_error


class BaseModel(pydantic.BaseModel):
    """Runtime behavior shared by generated ACP schema models."""

    model_config = ConfigDict(
        populate_by_name=True,
        use_attribute_docstrings=True,
    )

    def __getattr__(self, item: str) -> Any:
        if item.lower() != item:
            snake_cased = "".join(
                "_" + char.lower() if char.isupper() and index > 0 else char.lower() for index, char in enumerate(item)
            )
            return getattr(self, snake_cased)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    @model_serializer(mode="wrap")
    def _include_literal_defaults(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> Any:
        data = handler(self)
        for name, field in type(self).model_fields.items():
            annotation = field.annotation
            is_included = info.include is None or name in info.include
            is_excluded = info.exclude is not None and name in info.exclude
            if not is_included or is_excluded:
                continue
            if get_origin(annotation) is not Literal or len(get_args(annotation)) != 1:
                continue
            key = (field.serialization_alias or field.alias or name) if info.by_alias else name
            data[key] = getattr(self, name)
        return data

    @field_validator("field_meta", mode="wrap", check_fields=False)
    @classmethod
    def _use_meta_default_on_error(cls, value: Any, handler: Any) -> Any:
        return use_default_on_error(value, handler)
