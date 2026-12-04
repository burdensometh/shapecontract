# ShapeContract

ShapeContract imports a small inference graph, infers symbolic tensor shapes, validates concrete request shapes before allocation, plans reusable CPU buffers, and executes the supported operators with a dependency-free array runtime. Errors carry stable codes, source locations, and a reduced set of conflicting facts.

The public entry point is `shapecontract.ContractModel`. Model protocol v2 uses named inputs and explicit axes; the bundled v1 reader accepts the legacy positional form and normalizes it without discarding source locations. Supported operators are `identity`, `add`, `mul`, `matmul`, `reshape`, `transpose`, `concat`, `reduce_sum`, and `slice`.

Run the native suite from the repository root:

```text
python -m unittest discover -s tests -v
```

The examples directory contains a v2 dynamic model and a v1 sample emitted by the legacy writer. `examples/demo.py` exercises import, binding, memory planning, execution, and a rejected request.

## Pre-request capacity planning

`ContractModel.capacity()` returns a `CapacityEnvelope` before any array arrives. The envelope is provisioning guidance and is never used as an allocation size; it separates three quantities:

- **symbolic upper bound** — a sound over-approximation that maximizes each live tensor independently. It is safe to reserve against and drives pre-request rejection, but can sum branch maxima that no single binding reaches together;
- **achievable joint peak** — the largest peak one feasible binding actually produces, found by enumerating the finite domain of request-facing symbols. When the domain is unbounded or too large, the envelope says so and keeps relying on the conservative bound; `branch_peaks` lists the steps where independent tensor maxima are mutually exclusive;
- **per-binding projection** — `project_binding(bindings)` previews the peak step and live tensors for one concrete binding without allocating.

When a request arrives, `MemoryPlanner` still builds the plan from the request's concrete shapes. `verify_envelope_against_plan` and `consistent_budget_verdicts` cross-check the two layers so the pre-request and post-request over-budget conclusions never contradict each other.

