# ShapeContract

ShapeContract imports a small inference graph, infers symbolic tensor shapes, validates concrete request shapes before allocation, plans reusable CPU buffers, and executes the supported operators with a dependency-free array runtime. Errors carry stable codes, source locations, and a reduced set of conflicting facts.

The public entry point is `shapecontract.ContractModel`. Model protocol v2 uses named inputs and explicit axes; the bundled v1 reader accepts the legacy positional form and normalizes it without discarding source locations. Supported operators are `identity`, `add`, `mul`, `matmul`, `reshape`, `transpose`, `concat`, `reduce_sum`, and `slice`.

## Cross-input relations

By default two inputs only align when their dimensions happen to share a symbol
name. Protocol v2 lets the model author declare alignment explicitly in a
top-level `relations` list. Operands are either an `input/axis` selector
(`{"input": "mask", "axis": 0}`), a symbolic dimension (`"B"`), or a dimension
expression such as `{"mul": ["B", 4]}`. Four kinds are supported:

```json
"relations": [
  {"id": "same-height", "kind": "equal",
   "left": {"input": "image", "axis": 0}, "right": {"input": "mask", "axis": 0}},
  {"id": "patch-divides", "kind": "multiple",
   "left": {"input": "image", "axis": 0}, "right": {"input": "patch", "axis": 0}},
  {"id": "width-budget", "kind": "range",
   "left": {"input": "mask", "axis": 1}, "lower": 1, "upper": 64},
  {"id": "batch-broadcast", "kind": "broadcast", "left": "B", "right": 1}
]
```

Each declaration keeps its document source location. Relations are compiled
into the same constraint system as operator rules, so request binding solves
input extents and declared relations together. A conflict is raised during
binding — before any memory plan is allocated or cached — and its message and
`details` name the failing relations (with their import source) and the concrete
input extents involved. Valid bindings still produce concrete output shapes,
and `ContractModel.verify` checks them against the independent reference
executor.

Run the native suite from the repository root:

```text
python -m unittest discover -s tests -v
```

The examples directory contains a v2 dynamic model and a v1 sample emitted by the legacy writer. `examples/demo.py` exercises import, binding, memory planning, execution, and a rejected request.

