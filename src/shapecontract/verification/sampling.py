"""Finite-domain contract enumeration and reference execution."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from random import Random
from typing import Callable, Iterable, Mapping, Sequence

from ..constraints.intervals import Interval
from ..diagnostics.errors import ContractError
from ..graph.model import Layout, Model, TensorSpec
from ..inference.engine import InferenceResult
from ..runtime.bindings import RequestBinder
from ..runtime.reshape import internal_reshape_symbols
from ..runtime.tensor import Tensor, element_count
from .checker import DifferentialChecker


@dataclass(frozen=True, slots=True)
class SampleCase:
    case_id: str
    bindings: Mapping[str, int]
    inputs: Mapping[str, Tensor]


@dataclass(frozen=True, slots=True)
class SampleFailure:
    case_id: str
    stage: str
    message: str


@dataclass(frozen=True, slots=True)
class SampleReport:
    generated: int
    accepted: int
    rejected: int
    failures: tuple[SampleFailure, ...]
    visited_bindings: tuple[Mapping[str, int], ...]

    @property
    def ok(self) -> bool:
        return not self.failures


class DomainSampler:
    def __init__(
        self,
        model: Model,
        inference: InferenceResult,
        domains: Mapping[str, Interval | Sequence[int]],
    ) -> None:
        self.model = model
        self.inference = inference
        self.domains = {
            name: _domain_values(domain)
            for name, domain in sorted(domains.items())
        }
        # Reshape -1 slots are internal solver symbols derived per request by
        # the element-count materialization rule; they are not author-facing
        # domain variables and must not be required from the caller.
        internal = internal_reshape_symbols(model)
        missing = inference.constraints.all_symbols() - self.domains.keys() - internal
        if missing:
            raise ValueError(f"sampler domains omit symbols: {', '.join(sorted(missing))}")
        extra = self.domains.keys() - inference.constraints.all_symbols()
        if extra:
            raise ValueError(f"sampler domains include unknown symbols: {', '.join(sorted(extra))}")

    def bindings(self, *, maximum_cases: int = 10000) -> Iterable[Mapping[str, int]]:
        names = tuple(self.domains)
        count = 1
        for values in self.domains.values():
            count *= len(values)
        if count > maximum_cases:
            raise ValueError(f"domain has {count} points, maximum is {maximum_cases}")
        for values in product(*(self.domains[name] for name in names)):
            yield dict(zip(names, values))

    def cases(
        self,
        *,
        maximum_cases: int = 10000,
        value_factory: Callable[[str, tuple[int, ...], int], Tensor] | None = None,
    ) -> Iterable[SampleCase]:
        value_factory = value_factory or _default_tensor
        for index, bindings in enumerate(self.bindings(maximum_cases=maximum_cases)):
            try:
                solved = self.inference.constraints.validate_complete(bindings)
            except ContractError:
                continue
            inputs: dict[str, Tensor] = {}
            for spec in self.model.inputs:
                shape = self.inference.concrete_shape(spec.name, solved.bindings)
                inputs[spec.name] = value_factory(spec.name, shape, index)
            yield SampleCase(f"case-{index:06d}", solved.bindings, inputs)


class SamplingVerifier:
    def __init__(self, model, *, seed: int = 0) -> None:
        self.model = model
        self.seed = seed
        self.reference = DifferentialChecker()

    def verify(
        self,
        domains: Mapping[str, Interval | Sequence[int]],
        *,
        maximum_cases: int = 10000,
    ) -> SampleReport:
        sampler = DomainSampler(self.model.model, self.model.inference, domains)
        failures: list[SampleFailure] = []
        visited: list[Mapping[str, int]] = []
        accepted = 0
        rejected = 0
        generated = 0
        names = tuple(sampler.domains)
        for raw_bindings in sampler.bindings(maximum_cases=maximum_cases):
            generated += 1
            try:
                solved = self.model.inference.constraints.validate_complete(raw_bindings)
            except ContractError:
                rejected += 1
                continue
            visited.append(dict(solved.bindings))
            case_inputs: dict[str, Tensor] = {}
            for spec in self.model.model.inputs:
                shape = self.model.inference.concrete_shape(spec.name, solved.bindings)
                case_inputs[spec.name] = _seeded_tensor(spec, shape, self.seed + generated)
            try:
                result = self.model.run(case_inputs)
            except ContractError as error:
                failures.append(
                    SampleFailure(f"case-{generated - 1:06d}", error.stage, str(error))
                )
                continue
            comparison = self.reference.compare(
                self.model.model,
                case_inputs,
                result.outputs,
                bindings=solved.bindings,
            )
            if comparison.ok:
                accepted += 1
            else:
                first = comparison.issues[0]
                failures.append(
                    SampleFailure(
                        f"case-{generated - 1:06d}",
                        "differential",
                        f"{first.tensor} {first.kind}: {first.message}",
                    )
                )
        return SampleReport(generated, accepted, rejected, tuple(failures), tuple(visited))


def boundary_domain(interval: Interval, *, include_middle: bool = True) -> tuple[int, ...]:
    values = {interval.lower}
    if interval.upper is not None:
        values.add(interval.upper)
        if include_middle:
            values.add((interval.lower + interval.upper) // 2)
    elif include_middle:
        values.add(interval.lower + 1)
    return tuple(sorted(values))


def _domain_values(domain: Interval | Sequence[int]) -> tuple[int, ...]:
    if isinstance(domain, Interval):
        if domain.upper is None:
            raise ValueError("finite-domain sampling needs an upper bound")
        values = tuple(range(domain.lower, domain.upper + 1))
    else:
        values = tuple(sorted(set(int(value) for value in domain)))
    if not values or values[0] < 0:
        raise ValueError("sample domains require non-negative values")
    return values


def _default_tensor(name: str, shape: tuple[int, ...], case_index: int) -> Tensor:
    offset = (sum(ord(char) for char in name) + case_index) % 11
    return Tensor(shape, tuple(offset + index for index in range(element_count(shape))))


def _seeded_tensor(spec: TensorSpec, shape: tuple[int, ...], seed: int) -> Tensor:
    random = Random(f"{seed}:{spec.name}:{shape}")
    count = element_count(shape)
    if spec.dtype.startswith("int"):
        values = tuple(random.randint(-3, 3) for _ in range(count))
    else:
        values = tuple(round(random.uniform(-2.0, 2.0), 6) for _ in range(count))
    return Tensor(shape, values, spec.dtype, spec.layout)

