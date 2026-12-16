"""Shared IR editing and validation tools for generation, repair, and optimization."""

from .operations import IRToolError
from .session import (
    MAX_CANDIDATE_BYTES,
    TOOL_PROTOCOL_VERSION,
    IRToolSession,
    ToolSessionError,
    ToolSessionLimits,
    ToolSessionStats,
    apply_json_patch,
    candidate_hash,
    detect_unix_capabilities,
    query_pointer,
    render_candidate,
    resolve_executables,
)

__all__ = [
    "MAX_CANDIDATE_BYTES", "TOOL_PROTOCOL_VERSION", "IRToolError", "IRToolSession",
    "ToolSessionError", "ToolSessionLimits", "ToolSessionStats", "apply_json_patch",
    "candidate_hash", "detect_unix_capabilities", "query_pointer", "render_candidate",
    "resolve_executables",
]
