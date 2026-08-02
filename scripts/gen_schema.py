#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

from datamodel_code_generator import DataModelType, Formatter, InputFileType, PythonVersion, generate
from datamodel_code_generator.validators import ModelValidators, ValidatorDefinition, ValidatorMode

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "schema"
SCHEMA_JSON = SCHEMA_DIR / "schema.json"
VERSION_FILE = SCHEMA_DIR / "VERSION"
SCHEMA_OUT = ROOT / "src" / "acp" / "schema.py"

# Names for inline union members. ``None`` keeps members that are already named
# through a direct schema reference. The preprocessing step promotes the others to
# named $defs so datamodel-code-generator never produces numbered public classes.
UNION_VARIANT_MODELS: dict[str, tuple[str | None, ...]] = {
    "AgentResponse": ("AgentResponseMessage", "AgentErrorMessage"),
    "ClientResponse": ("ClientResponseMessage", "ClientErrorMessage"),
    "ContentBlock": (
        "TextContentBlock",
        "ImageContentBlock",
        "AudioContentBlock",
        "ResourceContentBlock",
        "EmbeddedResourceContentBlock",
    ),
    "McpServer": ("HttpMcpServer", "SseMcpServer", "AcpMcpServer", None),
    "RequestPermissionOutcome": ("DeniedOutcome", "AllowedOutcome"),
    "AuthMethod": ("EnvVarAuthMethod", "TerminalAuthMethod", None),
    "SessionConfigOption": ("SessionConfigOptionSelect", "SessionConfigOptionBoolean"),
    "SetSessionConfigOptionRequest": (
        "SetSessionConfigOptionBooleanRequest",
        "SetSessionConfigOptionSelectRequest",
    ),
    "SessionUpdate": (
        "UserMessageChunk",
        "AgentMessageChunk",
        "AgentThoughtChunk",
        "ToolCallStart",
        "ToolCallProgress",
        "AgentPlanUpdate",
        "AgentPlanContentUpdate",
        "AgentPlanRemovedUpdate",
        "AvailableCommandsUpdate",
        "CurrentModeUpdate",
        "ConfigOptionUpdate",
        "SessionInfoUpdate",
        "UsageUpdate",
    ),
    "PlanUpdateContent": ("PlanUpdateItems", "PlanUpdateFile", "PlanUpdateMarkdown"),
    "ToolCallContent": ("ContentToolCallContent", "FileEditToolCallContent", "TerminalToolCallContent"),
    "CreateElicitationRequest": (
        "CreateFormSessionElicitationRequest",
        "CreateFormRequestElicitationRequest",
        "CreateUrlSessionElicitationRequest",
        "CreateUrlRequestElicitationRequest",
        "CreateOtherElicitationRequest",
    ),
    "CreateElicitationResponse": (
        "AcceptElicitationResponse",
        "DeclineElicitationResponse",
        "CancelElicitationResponse",
        "OtherElicitationResponse",
    ),
    "ElicitationFormMode": ("ElicitationFormSessionMode", "ElicitationFormRequestMode"),
    "ElicitationPropertySchema": (
        "ElicitationStringPropertySchema",
        "ElicitationNumberPropertySchema",
        "ElicitationIntegerPropertySchema",
        "ElicitationBooleanPropertySchema",
        "ElicitationMultiSelectPropertySchema",
        "ElicitationOtherPropertySchema",
    ),
    "MultiSelectItems": ("StringMultiSelectItems", "OtherMultiSelectItems", None),
    "ElicitationUrlMode": ("ElicitationUrlSessionMode", "ElicitationUrlRequestMode"),
    "NesSuggestion": (
        "NesEditSuggestionVariant",
        "NesJumpSuggestionVariant",
        "NesRenameSuggestionVariant",
        "NesSearchAndReplaceSuggestionVariant",
    ),
}

# Extensible ("custom or future") unions: known const-tagged variants plus a
# catch-all member tagged `"title": "other"`. _normalize_catchall_unions strips the
# discriminator and the catch-all's `not` clause so datamodel-codegen produces a plain
# union; the exclusion is restored at runtime by a field_validator injected into the
# catch-all class, so a malformed known variant fails instead of silently parsing as
# custom (mirrors the TypeScript SDK's excludeKnownTags). Maps union def name ->
# catch-all class name; generation fails if this list drifts from the schema.
EXTENSIBLE_UNIONS: dict[str, str] = {
    "CreateElicitationRequest": "CreateOtherElicitationRequest",
    "CreateElicitationResponse": "OtherElicitationResponse",
    "ElicitationPropertySchema": "ElicitationOtherPropertySchema",
    "MultiSelectItems": "OtherMultiSelectItems",
}

ENUM_LITERAL_TYPES = (
    "PermissionOptionKind",
    "PlanEntryPriority",
    "PlanEntryStatus",
    "StopReason",
    "ToolCallStatus",
    "ToolKind",
)

# datamodel-code-generator 0.64 promotes referenced string enums to Enum classes.
# Keep the existing Python API, where these schema types are plain strings; the
# selected public fields below are narrowed back to the named Literal aliases.
STRING_ENUM_TYPES = (
    *ENUM_LITERAL_TYPES,
    "ElicitationSchemaType",
    "NesDiagnosticSeverity",
    "NesRejectReason",
    "NesTriggerKind",
    "PositionEncodingKind",
    "Role",
    "StringFormat",
    "TextDocumentSyncKind",
)

# Preserve RootModel classes that existed in the generated public surface before
# 0.64; other unreferenced RootModels are intermediates left after collapsing.
PUBLIC_ROOT_MODELS = {
    "AgentResponse",
    "ClientResponse",
    "ElicitationContentValue",
    "ElicitationFormMode",
    "ElicitationUrlMode",
}

FIELD_TYPE_OVERRIDES = {
    ("PermissionOption", "kind"): "PermissionOptionKind",
    ("PlanEntry", "priority"): "PlanEntryPriority",
    ("PlanEntry", "status"): "PlanEntryStatus",
    ("PromptResponse", "stop_reason"): "StopReason",
    ("ToolCall", "kind"): "ToolKind",
    ("ToolCall", "status"): "ToolCallStatus",
    ("ToolCallUpdate", "kind"): "ToolKind",
    ("ToolCallUpdate", "status"): "ToolCallStatus",
}

DEFAULT_VALUE_OVERRIDES = {
    ("AgentCapabilities", "mcp_capabilities"): "McpCapabilities()",
    ("AgentCapabilities", "session_capabilities"): "SessionCapabilities()",
    ("AgentCapabilities", "prompt_capabilities"): "PromptCapabilities()",
    ("AgentCapabilities", "auth"): "AgentAuthCapabilities()",
    ("ClientCapabilities", "fs"): "FileSystemCapabilities()",
    ("ClientCapabilities", "auth"): "AuthCapabilities(terminal=False)",
    ("InitializeRequest", "client_capabilities"): "ClientCapabilities()",
    ("InitializeResponse", "agent_capabilities"): "AgentCapabilities()",
}


def main() -> None:
    generate_schema()


def generate_schema() -> None:
    if not SCHEMA_JSON.exists():
        print(
            "Schema file missing. Ensure schema/schema.json exists (run gen_all.py --version to download).",
            file=sys.stderr,
        )
        sys.exit(1)

    schema = _load_schema()
    codegen_schema = _preprocess_schema_for_codegen(schema)
    generated = generate(
        codegen_schema,
        input_file_type=InputFileType.JsonSchema,
        custom_file_header=_build_header(),
        target_python_version=PythonVersion.PY_312,
        collapse_root_models=True,
        skip_root_model=True,
        output_model_type=DataModelType.PydanticV2BaseModel,
        base_class="acp._schema_base.BaseModel",
        use_specialized_enum=False,
        use_standard_collections=False,
        use_union_operator=False,
        use_one_literal_as_default=True,
        type_overrides=dict.fromkeys(STRING_ENUM_TYPES, "builtins.str"),
        additional_imports=["enum.Enum"],
        validators=_build_validators_config(codegen_schema),
        formatters=[Formatter.BLACK, Formatter.ISORT],
        use_annotated=True,
        field_constraints=True,
        use_field_description=True,
        snake_case_field=True,
    )
    if not isinstance(generated, str):
        raise TypeError("Schema generation did not produce a single Python module")
    content = postprocess_generated_schema(generated, schema)
    SCHEMA_OUT.write_text(content, encoding="utf-8")


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))


COMBINATOR_KEYS = ("oneOf", "anyOf")


def _union_combinator(schema: dict[str, Any]) -> str | None:
    return next((key for key in COMBINATOR_KEYS if key in schema), None)


def _preprocess_schema_for_codegen(schema: dict[str, Any]) -> dict[str, Any]:
    schema = _normalize_catchall_unions(schema)
    defs = schema.get("$defs", {})
    schema = _distribute_composed_object_schemas(schema, defs)
    return _name_union_variants(schema)


def _name_union_variants(schema: dict[str, Any]) -> dict[str, Any]:
    """Promote inline union members to named definitions before code generation."""
    defs = schema.get("$defs", {})
    name_collisions = _variant_name_collisions(defs)
    prepared_defs: dict[str, Any] = {}
    for name, definition in defs.items():
        variant_names = UNION_VARIANT_MODELS.get(name)
        if variant_names is not None:
            combinator = _union_combinator(definition)
            members = definition.get(combinator, [])
            if combinator is None or len(members) != len(variant_names):
                raise ValueError(
                    f"{name} defines {len(members)} union members; expected {len(variant_names)} named variants"
                )
            named_members = []
            for member, variant_name in zip(members, variant_names, strict=True):
                if variant_name is None:
                    named_members.append(member)
                    continue
                generated_name = f"{variant_name}Variant" if variant_name in name_collisions else variant_name
                prepared_defs[generated_name] = member
                named_members.append({"$ref": f"#/$defs/{generated_name}"})
            definition[combinator] = named_members
        prepared_defs[name] = definition
    schema["$defs"] = prepared_defs
    return schema


def _normalize_catchall_unions(node: Any) -> Any:
    # ACP "custom or future" unions include a member tagged `"title": "other"` whose
    # discriminator (type/mode/action) is a free-form string. datamodel-codegen cannot
    # put that in a discriminated union, so it emits `#-special-#` placeholder literals.
    # Drop the discriminator (the union is then validated structurally) and collapse the
    # catch-all to a permissive object so unknown variants round-trip their raw payload.
    if isinstance(node, list):
        return [_normalize_catchall_unions(item) for item in node]
    if not isinstance(node, dict):
        return node

    transformed = {key: _normalize_catchall_unions(value) for key, value in node.items()}
    for combinator in COMBINATOR_KEYS:
        members = transformed.get(combinator)
        if not isinstance(members, list):
            continue
        if not any(isinstance(member, dict) and member.get("title") == "other" for member in members):
            continue
        transformed.pop("discriminator", None)
        transformed[combinator] = [
            _collapse_catchall_member(member) if isinstance(member, dict) and member.get("title") == "other" else member
            for member in members
        ]
    return transformed


def _collapse_catchall_member(member: dict[str, Any]) -> dict[str, Any]:
    collapsed: dict[str, Any] = {"type": "object", "additionalProperties": True}
    for key in ("title", "description", "properties", "required"):
        if key in member:
            collapsed[key] = member[key]
    return collapsed


def _distribute_composed_object_schemas(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_distribute_composed_object_schemas(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    transformed = {key: _distribute_composed_object_schemas(value, defs) for key, value in node.items()}
    combinator = _union_combinator(transformed) if "properties" in transformed else None
    if combinator is None:
        return transformed

    result = {combinator: _expand_object_union(transformed, defs)}
    result.update({key: transformed[key] for key in ("title", "description", "discriminator") if key in transformed})
    return result


def _expand_allof_variants(node: Any, defs: dict[str, Any]) -> list[Any]:
    if not isinstance(node, dict):
        return [node]

    variants = [{key: value for key, value in node.items() if key != "allOf"}]
    for item in node.get("allOf", []):
        ref = item.get("$ref") if isinstance(item, dict) else None
        ref_name = ref.removeprefix("#/$defs/") if isinstance(ref, str) and ref.startswith("#/$defs/") else None
        target = defs.get(ref_name) if ref_name else None
        options = (
            _expand_object_union(target, defs) if isinstance(target, dict) and _union_combinator(target) else [item]
        )

        variants = [
            _merge_object_schemas(base, option) if isinstance(option, dict) else base
            for base in variants
            for option in options
        ]
    return variants


def _expand_object_union(node: dict[str, Any], defs: dict[str, Any]) -> list[Any]:
    combinator = _union_combinator(node) if "properties" in node else None
    if combinator is None:
        return _expand_allof_variants(node, defs)

    common = {key: value for key, value in node.items() if key not in (*COMBINATOR_KEYS, "discriminator")}
    return [
        _merge_object_schemas(common, variant) if isinstance(variant, dict) else variant
        for option in node[combinator]
        for variant in _expand_allof_variants(option, defs)
    ]


def _merge_object_schemas(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = {**left, **right}
    for key in (*COMBINATOR_KEYS, "allOf", "discriminator", "$ref"):
        merged.pop(key, None)

    properties = {**left.get("properties", {}), **right.get("properties", {})}
    required = list(dict.fromkeys(left.get("required", []) + right.get("required", [])))
    all_of = [
        *({"$ref": part["$ref"]} for part in (left, right) if "$ref" in part),
        *left.get("allOf", []),
        *right.get("allOf", []),
    ]
    if properties:
        merged["properties"] = properties
    if required:
        merged["required"] = required
    else:
        merged.pop("required", None)
    if all_of:
        merged["allOf"] = all_of
    return merged


def _schema_field_name(name: str) -> str:
    if name.startswith("_"):
        return "field" + name
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def postprocess_generated_schema(content: str, schema: dict[str, Any]) -> str:
    # Type overrides for builtins are rendered as imports by the generator, but the
    # annotations should continue to use Python's builtin `str` directly.
    content = content.replace("from builtins import str\n", "")
    content = _rename_variant_collisions(content, schema)

    content = _apply_model_overrides(content)
    content = _inject_catchall_validators(content, schema)
    content = _inject_schema_aliases(content)

    content = _inject_enum_aliases(content, schema)
    content = _remove_unreferenced_root_models(content)
    content = _enable_root_model_attribute_docstrings(content)
    return content.rstrip() + "\n"


def _build_header() -> str:
    header_lines = ["# Generated from schema/schema.json. Do not edit by hand."]
    if VERSION_FILE.exists():
        ref = VERSION_FILE.read_text(encoding="utf-8").strip()
        if ref:
            header_lines.append(f"# Schema ref: {ref}")
    return "\n".join(header_lines)


def _rename_variant_collisions(content: str, schema: dict[str, Any]) -> str:
    for name in _variant_name_collisions(schema.get("$defs", {})):
        content = re.sub(rf"\b{re.escape(name)}\b", f"_{name}", content)
        content = re.sub(rf"\b{re.escape(name)}Variant\b", name, content)
    return content


def _variant_name_collisions(defs: dict[str, Any]) -> set[str]:
    public_names = {name for names in UNION_VARIANT_MODELS.values() for name in names if name}
    return public_names & defs.keys()


def _detect_extensible_unions(schema: dict[str, Any]) -> set[str]:
    return {
        name
        for name, definition in schema.get("$defs", {}).items()
        if isinstance(definition, dict)
        and "discriminator" in definition
        and any(
            isinstance(member, dict) and member.get("title") == "other"
            for member in definition.get("anyOf") or definition.get("oneOf") or []
        )
    }


def _enable_root_model_attribute_docstrings(content: str) -> str:
    lines = content.splitlines(keepends=True)
    tree = ast.parse(content)
    insertion_points = [
        node.body[0].lineno - 1
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.body
        and any(
            isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name) and base.value.id == "RootModel"
            for base in node.bases
        )
    ]
    for line_index in reversed(insertion_points):
        lines.insert(line_index, "    model_config = ConfigDict(use_attribute_docstrings=True)\n\n")
    return "".join(lines)


def _extensible_union_excluded_tags(union_def: dict[str, Any], discriminator: str) -> tuple[str, ...]:
    members = union_def.get("anyOf") or union_def.get("oneOf") or []
    other = next((member for member in members if isinstance(member, dict) and member.get("title") == "other"), None)
    if other is None:
        return ()
    tags: list[str] = []
    for excluded in other.get("not", {}).get("anyOf", []):
        const = excluded.get("properties", {}).get(discriminator, {}).get("const")
        if isinstance(const, str) and const not in tags:
            tags.append(const)
    return tuple(tags)


def _inject_catchall_validators(content: str, schema: dict[str, Any]) -> str:
    detected_unions = _detect_extensible_unions(schema)
    if detected_unions != set(EXTENSIBLE_UNIONS):
        raise ValueError(
            f"Extensible union definitions changed: expected {sorted(EXTENSIBLE_UNIONS)}, "
            f"found {sorted(detected_unions)}"
        )

    defs = schema.get("$defs", {})
    for union_name, catchall_class in EXTENSIBLE_UNIONS.items():
        union_def = defs[union_name]
        discriminator = union_def["discriminator"]["propertyName"]
        tags = _extensible_union_excluded_tags(union_def, discriminator)
        if not tags:
            raise ValueError(f"{union_name} catch-all does not exclude known discriminator values")
        field = _schema_field_name(discriminator)
        method = textwrap.dedent(f'''\
            @field_validator("{field}", mode="before")
            @classmethod
            def _reject_known_{field}(cls, value: Any) -> Any:
                # Restore the schema's `not` clause dropped for codegen: reject the known
                # variants' discriminator values so a malformed known variant fails instead
                # of silently parsing as this catch-all.
                if value in {tags!r}:
                    raise ValueError("{field} value is reserved by a known variant")
                return value
        ''')
        content = _append_class_method(
            content,
            catchall_class,
            method,
        )
    return content


def _build_validators_config(schema: dict[str, Any]) -> dict[str, ModelValidators]:
    validators = {
        "InitializeRequest": [
            ValidatorDefinition(
                field="protocol_version",
                function="acp._deserialize.coerce_protocol_version",
                mode=ValidatorMode.BEFORE,
            )
        ]
    }
    for class_name, definition in schema.get("$defs", {}).items():
        if not isinstance(definition, dict):
            continue
        default_fields, skip_fields = _deserialize_field_specs(definition)
        model_validators = [
            ValidatorDefinition(fields=sorted(fields), function=function, mode=ValidatorMode.WRAP)
            for fields, function in (
                (default_fields, "acp._deserialize.use_default_on_error"),
                (skip_fields, "acp._deserialize.skip_invalid_items"),
            )
            if fields
        ]
        if model_validators:
            validators.setdefault(class_name, []).extend(model_validators)

    return {model: ModelValidators(validators=definitions) for model, definitions in validators.items()}


def _deserialize_field_specs(definition: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return default-on-error and skip-invalid fields; `_meta` is handled by BaseModel."""
    required = set(definition.get("required", []))
    use_default: list[str] = []
    skip: list[str] = []
    for prop_name, prop in definition.get("properties", {}).items():
        if not isinstance(prop, dict) or prop_name == "_meta":
            continue
        field = _schema_field_name(prop_name)
        if prop.get("x-deserialize-skip-invalid-items"):
            skip.append(field)
        elif prop.get("x-deserialize-default-on-error"):
            if prop_name in required:
                raise ValueError(f"{prop_name!r} requests default-on-error but has no generated field default")
            use_default.append(field)
    return use_default, skip


def _append_class_method(content: str, class_name: str, method_text: str) -> str:
    class_end = _generated_class_end(content, class_name)
    lines = content.splitlines(keepends=True)
    lines.insert(class_end, "\n" + textwrap.indent(method_text, "    ") + "\n")
    return "".join(lines)


def _inject_schema_aliases(content: str) -> str:
    aliases = textwrap.dedent("""\
        ElicitationMode = Union[
            ElicitationFormSessionMode,
            ElicitationFormRequestMode,
            ElicitationUrlSessionMode,
            ElicitationUrlRequestMode,
        ]
        CreateFormElicitationRequest = Union[
            CreateFormSessionElicitationRequest,
            CreateFormRequestElicitationRequest,
        ]
        CreateUrlElicitationRequest = Union[
            CreateUrlSessionElicitationRequest,
            CreateUrlRequestElicitationRequest,
        ]
        CreateElicitationRequest = Union[
            CreateFormElicitationRequest,
            CreateUrlElicitationRequest,
            CreateOtherElicitationRequest,
        ]
        CreateElicitationResponse = Union[
            AcceptElicitationResponse,
            DeclineElicitationResponse,
            CancelElicitationResponse,
            OtherElicitationResponse,
        ]
    """)
    class_end = _generated_class_end(content, "CreateFormRequestElicitationRequest")
    lines = content.splitlines(keepends=True)
    next_statement = class_end
    while next_statement < len(lines) and not lines[next_statement].strip():
        next_statement += 1
    lines[class_end:next_statement] = ["\n", aliases, "\n"]
    return "".join(lines)


def _apply_model_overrides(content: str) -> str:
    fields = _generated_fields(content)
    edits: list[tuple[ast.expr, str]] = []
    for (class_name, field_name), new_type in FIELD_TYPE_OVERRIDES.items():
        field = _generated_field(fields, class_name, field_name)
        annotation = ast.get_source_segment(content, field.annotation)
        if annotation is None or "str" not in annotation:
            raise ValueError(
                f"Generated annotation for {class_name}.{field_name} is {annotation!r}; expected a string type"
            )
        edits.append((field.annotation, annotation.replace("str", new_type, 1)))
    for (class_name, field_name), replacement in DEFAULT_VALUE_OVERRIDES.items():
        field = _generated_field(fields, class_name, field_name)
        if field.value is None:
            raise ValueError(f"Generated field {class_name}.{field_name} has no default to override")
        edits.append((field.value, replacement))
    return _apply_source_edits(content, edits)


def _generated_fields(content: str) -> dict[tuple[str, str], ast.AnnAssign]:
    return {
        (class_node.name, field.target.id): field
        for class_node in ast.parse(content).body
        if isinstance(class_node, ast.ClassDef)
        for field in class_node.body
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
    }


def _generated_class_end(content: str, class_name: str) -> int:
    class_node = next(
        (node for node in ast.parse(content).body if isinstance(node, ast.ClassDef) and node.name == class_name),
        None,
    )
    if class_node is None or class_node.end_lineno is None:
        raise ValueError(f"Generated class {class_name!r} not found")
    return class_node.end_lineno


def _generated_field(
    fields: dict[tuple[str, str], ast.AnnAssign],
    class_name: str,
    field_name: str,
) -> ast.AnnAssign:
    try:
        return fields[class_name, field_name]
    except KeyError:
        raise ValueError(f"Generated field {class_name}.{field_name} not found") from None


def _apply_source_edits(content: str, edits: list[tuple[ast.expr, str]]) -> str:
    lines = content.splitlines(keepends=True)
    for node, replacement in sorted(edits, key=lambda edit: (edit[0].lineno, edit[0].col_offset), reverse=True):
        if node.end_lineno is None or node.end_col_offset is None:
            raise ValueError("Generated field is missing source position information")
        start = node.lineno - 1
        end = node.end_lineno
        lines[start:end] = [lines[start][: node.col_offset] + replacement + lines[end - 1][node.end_col_offset :]]
    return "".join(lines)


def _inject_enum_aliases(content: str, schema: dict[str, Any]) -> str:
    enum_lines = []
    for name in ENUM_LITERAL_TYPES:
        definition = schema["$defs"][name]
        values = definition.get("enum") or [option["const"] for option in definition.get("oneOf", [])]
        if not values or not all(isinstance(value, str) for value in values):
            raise ValueError(f"{name} does not define string enum values")
        enum_lines.append(f"{name} = Literal[{', '.join(map(repr, values))}]")
    block = "\n".join(enum_lines) + '\n\nclass Jsonrpc(Enum):\n    field_2_0 = "2.0"\n\n'
    try:
        class_index = content.index("\nclass ")
    except ValueError:
        raise ValueError("Generated schema contains no class for enum alias insertion") from None
    insertion_point = class_index + 1  # include leading newline
    return content[:insertion_point] + block + content[insertion_point:]


def _remove_unreferenced_root_models(content: str) -> str:
    tree = ast.parse(content)
    root_models = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(
            isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name) and base.value.id == "RootModel"
            for base in node.bases
        )
    }

    referenced_roots = set(PUBLIC_ROOT_MODELS)
    root_dependencies: dict[str, set[str]] = {}
    for statement in tree.body:
        loaded_names = {
            node.id
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in root_models
        }
        if isinstance(statement, ast.ClassDef) and statement.name in root_models:
            root_dependencies[statement.name] = loaded_names
        else:
            referenced_roots.update(loaded_names)

    pending = list(referenced_roots)
    while pending:
        root_name = pending.pop()
        for dependency in root_dependencies.get(root_name, set()) - referenced_roots:
            referenced_roots.add(dependency)
            pending.append(dependency)

    unused_models = [model for name, model in root_models.items() if name not in referenced_roots]
    lines = content.splitlines(keepends=True)
    for model in sorted(unused_models, key=lambda item: item.lineno, reverse=True):
        del lines[model.lineno - 1 : model.end_lineno]
    return re.sub(r"\n{4,}", "\n\n\n", "".join(lines))


if __name__ == "__main__":
    main()
