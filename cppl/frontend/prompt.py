"""Compatibility names for the compiler's canonical IR prompts."""

from __future__ import annotations

from ..agents.context import GENERATION_SYSTEM_PROMPT, build_agent_context
from .module import InstanceCall, ModuleDef

SYSTEM_PROMPT = GENERATION_SYSTEM_PROMPT


def build_user_prompt(
    mod: ModuleDef,
    preplaced_instances: list[InstanceCall] | None = None,
    deferred_instances: list[InstanceCall] | None = None,
) -> str:
    """Build the canonical JSON contract supplied to the model."""
    return build_agent_context(
        mod,
        mod.instances if preplaced_instances is None else preplaced_instances,
        deferred_instances or [],
    ).user_prompt
