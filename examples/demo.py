from pathlib import Path

from shapecontract import ContractError, ContractModel, Tensor
from shapecontract.memory import consistent_budget_verdicts, verify_envelope_against_plan


root = Path(__file__).resolve().parent
model = ContractModel.from_path(root / "model-v2.json")

# Pre-request capacity plan: no arrays have arrived yet.
envelope = model.capacity()
print("symbolic upper peak bytes:", envelope.peak_upper_bytes)
print("achievable joint peak bytes:", envelope.peak_achievable_bytes)
print("joint peak reached at step", envelope.peak_achievable_step, "with", envelope.achievable_scenario.bindings)
print("incompatible branch peaks:", len(envelope.branch_peaks))

inputs = {
    "x": Tensor.arange((2, 2, 3)),
    "w": Tensor.from_nested([[[1, 0], [0, 1], [1, 1]]]),
}

# The envelope can preview this binding without allocating anything.
preview = envelope.project_binding({"B": 2})
print("binding preview peak:", preview.bytes, "bytes at step", preview.step, "with", preview.tensors)

# The real request still plans from the concrete shapes, not the upper bound.
result = model.run(inputs, budget_bytes=1024)
print({name: tensor.shape for name, tensor in result.outputs.items()})
print({"peak_bytes": result.plan.peak.nbytes, "bindings": result.bindings})

# The pre-request and post-request conclusions must agree.
print("cross-layer issues:", verify_envelope_against_plan(envelope, result.plan, result.bindings))
print("shared budget verdict @48:", consistent_budget_verdicts(envelope, result.plan, 48).status)

try:
    model.run({"x": Tensor.arange((17, 2, 3)), "w": inputs["w"]})
except ContractError as error:
    print(error.to_dict())
