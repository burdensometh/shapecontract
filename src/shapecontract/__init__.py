"""Public API for ShapeContract."""

from .api import ContractModel, PreparedRequest, RunResult
from .constraints import (
    BroadcastConflictReport,
    BroadcastProvenance,
    BroadcastSide,
    BroadcastViolation,
    broadcast_conflict_core,
    broadcast_conflicts,
)
from .diagnostics.errors import ContractError, ErrorCode
from .graph.model import Layout, Model, Node, TensorSpec
from .runtime.tensor import Tensor

__all__ = [
    "BroadcastConflictReport",
    "BroadcastProvenance",
    "BroadcastSide",
    "BroadcastViolation",
    "ContractError",
    "ContractModel",
    "ErrorCode",
    "Layout",
    "Model",
    "Node",
    "PreparedRequest",
    "RunResult",
    "Tensor",
    "TensorSpec",
    "broadcast_conflict_core",
    "broadcast_conflicts",
]
