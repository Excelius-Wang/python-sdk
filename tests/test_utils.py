import pytest

from acp.schema import (
    AgentMessageChunk,
    InitializeRequest,
    SetSessionConfigOptionBooleanRequest,
    SetSessionConfigOptionSelectRequest,
    TextContentBlock,
)
from acp.utils import serialize_params


def test_serialize_params_uses_meta_aliases() -> None:
    chunk = AgentMessageChunk(
        content=TextContentBlock(text="demo", field_meta={"inner": "value"}),
        field_meta={"outer": "value"},
    )

    payload = serialize_params(chunk)

    assert payload["_meta"] == {"outer": "value"}
    assert payload["sessionUpdate"] == "agent_message_chunk"
    assert payload["content"]["_meta"] == {"inner": "value"}
    assert payload["content"]["type"] == "text"


def test_serialize_params_omits_meta_when_absent() -> None:
    chunk = AgentMessageChunk(
        content=TextContentBlock(text="demo"),
    )

    payload = serialize_params(chunk)

    assert "_meta" not in payload
    assert "_meta" not in payload["content"]


def test_field_meta_can_be_set_by_name_on_models() -> None:
    chunk = AgentMessageChunk(
        content=TextContentBlock(text="demo", field_meta={"inner": "value"}),
        field_meta={"outer": "value"},
    )

    assert chunk.field_meta == {"outer": "value"}
    assert chunk.content.field_meta == {"inner": "value"}


def test_serialize_params_uses_boolean_config_variant() -> None:
    request = SetSessionConfigOptionBooleanRequest(
        config_id="brave_mode",
        session_id="sess",
        value=True,
    )

    payload = serialize_params(request)

    assert payload == {
        "configId": "brave_mode",
        "sessionId": "sess",
        "type": "boolean",
        "value": True,
    }


def test_serialize_params_still_omits_non_literal_defaults() -> None:
    request = InitializeRequest(protocol_version=1)

    assert serialize_params(request) == {"protocolVersion": 1}


def test_serialize_params_uses_select_config_variant() -> None:
    request = SetSessionConfigOptionSelectRequest(
        config_id="theme",
        session_id="sess",
        value="dark",
    )

    payload = serialize_params(request)

    assert payload == {
        "configId": "theme",
        "sessionId": "sess",
        "value": "dark",
    }


@pytest.mark.parametrize(
    "original, expected",
    [
        ("simple_test", "simpleTest"),
        ("another_example_here", "anotherExampleHere"),
        ("lowercase", "lowercase"),
        ("alreadyCamelCase", "alreadyCamelCase"),
    ],
)
def test_to_camel_case(original, expected) -> None:
    from acp.utils import to_camel_case

    assert to_camel_case(original) == expected
