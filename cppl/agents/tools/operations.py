"""IR edits addressed by SSA result ID."""

from __future__ import annotations


class IRToolError(ValueError):
    """A tool request is invalid or cannot be completed safely."""


def value_ids(operation: dict) -> list:
    result = operation.get("id")
    return result if isinstance(result, list) else [result]


def reference_slots(operation: dict):
    """Yield the containers and keys for SSA operands, including stateful ops."""
    args = operation.get("args")
    if isinstance(args, list):
        for index in range(len(args)):
            yield args, index
    elif isinstance(args, dict):
        for key in args:
            yield args, key
    for key in ("clock", "reset", "enable"):
        if key in operation:
            yield operation, key
    if operation.get("op") == "mem":
        for port in (*operation.get("reads", []), *operation.get("writes", [])):
            for key in ("addr", "data", "enable", "mask"):
                if key in port:
                    yield port, key


def inspect_value(body: list[dict], value_id: str) -> dict:
    producers = [op for op in body if value_id in value_ids(op)]
    users = [
        {"op": op.get("op"), "id": op.get("id")}
        for op in body if any(container[key] == value_id for container, key in reference_slots(op))
    ]
    return {"producers": producers, "users": users}


def edit_operation(body: list[dict], action: str, value_id: str, operation: dict | None) -> None:
    indices = [
        index for index, op in enumerate(body)
        if (value_id in value_ids(op) if value_id else op.get("op") == "output")
    ]
    if len(indices) != 1:
        raise IRToolError(f"Expected one producer for {value_id or 'the output'}, found {len(indices)}.")
    index = indices[0]
    if action == "remove":
        body.pop(index)
        return
    if action not in {"insert_before", "replace"} or not isinstance(operation, dict) or "op" not in operation:
        raise IRToolError("Use remove, insert_before, or replace; insert and replace require an operation.")
    if action == "insert_before":
        body.insert(index, operation)
        return
    original = body[index]
    if "id" in operation and operation["id"] != original.get("id"):
        raise IRToolError("Replacing an operation must preserve its result IDs.")
    body[index] = {**operation, "id": original["id"]} if "id" in original else operation


def redirect_uses(body: list[dict], old_id: str, new_id: str) -> int:
    if not old_id or not new_id or old_id == new_id:
        raise IRToolError("Provide two distinct, nonempty SSA IDs.")
    redirected = 0
    for op in body:
        for container, key in reference_slots(op):
            if container[key] == old_id:
                container[key] = new_id
                redirected += 1
    if not redirected:
        raise IRToolError(f"No operand references {old_id!r}.")
    return redirected
