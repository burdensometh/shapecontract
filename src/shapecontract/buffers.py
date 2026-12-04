"""Top-level access to the caller-owned output buffer contract.

The canonical implementation lives in :mod:`shapecontract.runtime.buffers`;
this module re-exports its full public surface (including naming aliases) so
callers can write ``from shapecontract.buffers import OutputBuffer``.
"""

from .runtime.buffers import *  # noqa: F401,F403
from .runtime.buffers import (  # noqa: F401
    AliasPolicy,
    ByteRange,
    BufferAdmission,
    BufferArena,
    BufferContract,
    BufferGate,
    BufferManager,
    BufferPlanner,
    BufferPool,
    BufferSlot,
    CallerOutputBuffer,
    ExternalOutputBuffer,
    InputRegion,
    OutputArena,
    OutputBuffer,
    OutputBufferManager,
    OutputBufferPlanner,
    OutputBufferPool,
    OutputBufferSpec,
    OutputSlot,
    PlacedOutput,
    ReusableBufferPool,
    ReusableOutputBuffer,
    admit_output_buffers,
    as_byte_view,
    buffer_to_tensor,
    check_output_buffers,
    commit_buffer_outputs,
    coerce_output_buffer,
    normalize_output_targets,
    resolve_output_buffers,
    storage_root,
    validate_output_buffers,
)
