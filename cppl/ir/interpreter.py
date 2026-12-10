"""Compatibility exports for IR simulation."""

from ..verification.interpreter import (
    Interpreter, SimulationError, as_signed, bit_mask, parse_integer_literal,
    signed_divide, truncate_value,
)

__all__ = ["Interpreter", "SimulationError"]
