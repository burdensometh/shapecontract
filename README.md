# ShapeContract

ShapeContract imports a small inference graph, infers symbolic tensor shapes, validates concrete request shapes before allocation, plans reusable CPU buffers, and executes the supported operators with a dependency-free array runtime. Errors carry stable codes, source locations, and a reduced set of conflicting facts.

The public entry point is `shapecontract.ContractModel`. Model protocol v2 uses named inputs and explicit axes; the bundled v1 reader accepts the legacy positional form and normalizes it without discarding source locations. Supported operators are `identity`, `add`, `mul`, `matmul`, `reshape`, `transpose`, `concat`, `reduce_sum`, and `slice`.

## Migrating v1 axis graphs to the explicit axis protocol

`ContractModel.from_path` / `import_model` read both protocols. Version 1 documents use positional `[name, shape]` inputs, integer node-output indexes and legacy `attrs`; version 2 uses named tensors and the explicit signed-axis attributes `perm` (transpose), `axis` (concat/slice) and `axes` (reduce_sum).

The migration in `shapecontract.graph.migration` is a lossless structural upgrade:

- Signed axis values — including negative ones such as `axes: [-1]` — are copied into the v2 document unchanged. Negative axes are resolved only when the operator is inferred or executed, against that operator's own input rank (`shapecontract.graph.axes.resolve_axis`); import never rewrites them with the model's external input rank, which can differ after transpose, reshape or matmul.
- `migrate_v1(payload)` returns a `MigrationResult` whose `.payload` is the clean v2 document and whose `.report` records the original `$.nodes[i]` / `$.inputs[i]` locations and per-field paths (for example `$.nodes[2].attrs.axes[0]`). Malformed axis fields raise `ContractError(ErrorCode.MODEL_FORMAT)` with a source-aware fact pointing at the exact legacy field. `upgrade_v1(payload)` returns the plain v2 mapping, and `migrate_v1_file(old.json, new.json)` performs the file-to-file conversion.
- Saving the imported model with `shapecontract.graph.write_model` (or `migrate_v1_file`) emits only protocol v2: named inputs/outputs, list-valued node outputs and explicit axis attributes. Migration provenance lives on `Node.source` / the report, never inside serialized `attrs`.

Equivalent v1 and v2 transpose/concat/reduce graphs infer identical shapes and execute to identical values; `tests/test_axis_migration.py` pins the parity, provenance, failure-location and re-save contracts.

Run the native suite from the repository root:

```text
python -m unittest discover -s tests -v
```

The examples directory contains a v2 dynamic model and a v1 sample emitted by the legacy writer. `examples/demo.py` exercises import, binding, memory planning, execution, and a rejected request.

