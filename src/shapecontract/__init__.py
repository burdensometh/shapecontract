"""Public API for ShapeContract."""

from .api import ContractModel, PreparedRequest, RunResult
from .diagnostics.errors import ContractError, ErrorCode
from .graph.model import Layout, Model, Node, TensorSpec
from .runtime.buffers import (
    AliasPolicy,
    BufferAdmission,
    BufferArena,
    BufferContract,
    BufferManager,
    BufferPool,
    OutputArena,
    OutputBuffer,
    OutputBufferPool,
    admit_output_buffers,
    commit_buffer_outputs,
)
from .runtime.tensor import Tensor

__all__ = [
    "AliasPolicy",
    "BufferAdmission",
    "BufferArena",
    "BufferContract",
    "BufferManager",
    "BufferPool",
    "ContractError",
    "ContractModel",
    "ErrorCode",
    "Layout",
    "Model",
    "Node",
    "OutputArena",
    "OutputBuffer",
    "OutputBufferPool",
    "PreparedRequest",
    "RunResult",
    "Tensor",
    "TensorSpec",
    "admit_output_buffers",
    "commit_buffer_outputs",
]
