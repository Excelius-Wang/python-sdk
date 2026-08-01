"""Runtime helpers that restore the lenient-deserialization semantics the ACP schema
declares via ``x-deserialize-default-on-error`` and ``x-deserialize-skip-invalid-items``
but that generated Pydantic models cannot express directly.

Referenced by validators configured during schema generation. Mirrors the TypeScript
SDK's ``src/schema-deserialize.ts``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import ValidationError
from pydantic_core import PydanticUseDefault


def coerce_protocol_version(value: Any, _info: Any) -> int:
    """Coerce legacy string protocol versions without rejecting the connection."""
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def use_default_on_error(value: Any, handler: Callable[[Any], Any], _info: Any = None) -> Any:
    """Use the Pydantic field default when a non-critical value is malformed."""
    try:
        return handler(value)
    except ValidationError:
        raise PydanticUseDefault() from None


def skip_invalid_items(value: Any, handler: Callable[[Any], Any], _info: Any = None) -> Any:
    """Drop array items that fail validation instead of failing the whole array.

    Restores ``x-deserialize-skip-invalid-items``. Each item is validated through the field's
    own list handler, so item coercion and default-on-error handling still apply to survivors.
    """
    if not isinstance(value, list):
        return handler(value)
    valid_items: list[Any] = []
    for item in value:
        try:
            valid_items.append(handler([item])[0])
        except ValidationError:
            continue
    return valid_items
