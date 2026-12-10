"""Compatibility exports for IR width inference."""

from ..verification.infer import (
    ValueInfo, can_infer, infer_module, infer_operation, infer_widths, width_of,
)

__all__ = ["ValueInfo", "can_infer", "infer_module", "infer_operation", "infer_widths", "width_of"]
