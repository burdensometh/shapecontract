"""Alias module for :mod:`shapecontract.runtime.buffers`.

Some callers and tests refer to the external output-buffer contract as
``shapecontract.runtime.outputs``; this re-exports the full public surface.
"""

from .buffers import *  # noqa: F401,F403
from .buffers import (  # noqa: F401
    AliasPolicy,
    ByteRange,
    BufferAdmission,
    BufferArena,
    BufferContract,
    BufferGate,
    BufferManager,
    BufferSlot,
    CallerOutputBuffer,
    ExternalOutputBuffer,
    InputRegion,
    OutputBuffer,
    OutputBufferManager,
    OutputBufferPool,
    OutputBufferSpec,
    OutputSlot,
    PlacedOutput,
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
