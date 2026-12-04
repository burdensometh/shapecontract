# ShapeContract

ShapeContract imports a small inference graph, infers symbolic tensor shapes, validates concrete request shapes before allocation, plans reusable CPU buffers, and executes the supported operators with a dependency-free array runtime. Errors carry stable codes, source locations, and a reduced set of conflicting facts.

The public entry point is `shapecontract.ContractModel`. Model protocol v2 uses named inputs and explicit axes; the bundled v1 reader accepts the legacy positional form and normalizes it without discarding source locations. Supported operators are `identity`, `add`, `mul`, `matmul`, `reshape`, `transpose`, `concat`, `reduce_sum`, and `slice`.

Run the native suite from the repository root:

```text
python -m unittest discover -s tests -v
```

The examples directory contains a v2 dynamic model and a v1 sample emitted by the legacy writer. `examples/demo.py` exercises import, binding, memory planning, execution, and a rejected request.

## Caller-owned reusable output buffers

`ContractModel.run` (and `run_prepared`) accept `output_buffers`, a mapping of model output name to a caller-owned writable byte buffer. Values may be a `bytearray`, `memoryview`, `array.array`, or an `OutputBuffer` descriptor (which can carry `offset`, declared `shape`/`dtype`/`layout`). The same buffer object can be reused across requests; every request re-admits it.

```python
from shapecontract import ContractModel, Tensor, OutputBuffer

model = ContractModel.from_dict(payload)
buffer = OutputBuffer(bytearray(64), name="out")
result = model.run(
    {"x": Tensor.arange((2, 2)), "bias": Tensor.from_nested([1, 2])},
    output_buffers={"out": buffer},
)
buffer.as_tensor(shape=(2, 2))          # decoded result
```

The buffer contract enforces, before any operator runs and before any byte is written:

- **Capacity and layout** — the region must hold `elements * dtype_bytes` and the declared dtype/`Layout` must agree with the inferred output contract. A short or mismatched buffer raises `ContractError` with `ErrorCode.BUFFER_CAPACITY` / `BUFFER_LAYOUT` and leaves the caller's bytes untouched.
- **Disjoint output ranges** — two outputs whose byte ranges overlap in the same backing storage raise `ErrorCode.BUFFER_OVERLAP` and reject the whole request. Use `BufferArena` to place several outputs at disjoint offsets in one arena.
- **Input-storage aliasing** — if an output region may share storage with an input (detected from buffer identities/ranges, including `Tensor.from_buffer(...)` backing or an explicit `input_buffers=` declaration), the default `AliasPolicy.PRESERVE_INPUTS` computes results in private tensors and commits only after the graph finishes, so later operators never read half-overwritten input. `AliasPolicy.ACCEPT_OVERWRITE` (or `allow_input_overwrite=True`) records explicit caller consent; `AliasPolicy.REJECT_ALIAS` turns aliasing into `ErrorCode.BUFFER_ALIAS`.
- **Atomic outputs** — node failures (including injected `FaultHooks`) abort before the commit phase, so every output buffer keeps its original bytes. The commit itself encodes all payloads first and rolls touched regions back on any write failure (`ErrorCode.BUFFER_COMMIT`).

The low-level admission/commit pieces (`admit_output_buffers`, `commit_buffer_outputs`, `BufferAdmission`, `BufferManager`, `OutputBufferPool`) live in `shapecontract.runtime.buffers` and are re-exported from the `shapecontract` package.

