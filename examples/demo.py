from pathlib import Path

from shapecontract import ContractError, ContractModel, Tensor


root = Path(__file__).resolve().parent
model = ContractModel.from_path(root / "model-v2.json")
inputs = {
    "x": Tensor.arange((2, 2, 3)),
    "w": Tensor.from_nested([[[1, 0], [0, 1], [1, 1]]]),
}
result = model.run(inputs, budget_bytes=1024)
print({name: tensor.shape for name, tensor in result.outputs.items()})
print({"peak_bytes": result.plan.peak.nbytes, "bindings": result.bindings})

try:
    model.run({"x": Tensor.arange((17, 2, 3)), "w": inputs["w"]})
except ContractError as error:
    print(error.to_dict())

