# ShapeContract

ShapeContract imports a small inference graph, infers symbolic tensor shapes, validates concrete request shapes before allocation, plans reusable CPU buffers, and executes the supported operators with a dependency-free array runtime. Errors carry stable codes, source locations, and a reduced set of conflicting facts.

The public entry point is `shapecontract.ContractModel`. Model protocol v2 uses named inputs and explicit axes; the bundled v1 reader accepts the legacy positional form and normalizes it without discarding source locations. Supported operators are `identity`, `add`, `mul`, `matmul`, `reshape`, `transpose`, `concat`, `reduce_sum`, and `slice`.

Run the native suite from the repository root:

```text
python -m unittest discover -s tests -v
```

The examples directory contains a v2 dynamic model and a v1 sample emitted by the legacy writer. `examples/demo.py` exercises import, binding, memory planning, execution, and a rejected request.

