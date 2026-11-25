"""Canonical integer dimension expressions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Iterable, Mapping


@dataclass(frozen=True, slots=True)
class DimExpr:
    op: str
    args: tuple["DimExpr", ...] = ()
    value: int | str | None = None

    @staticmethod
    def const(value: int) -> "DimExpr":
        if not isinstance(value, int) or value < 0:
            raise ValueError("dimensions are non-negative integers")
        return DimExpr("const", value=value)

    @staticmethod
    def symbol(name: str) -> "DimExpr":
        if not isinstance(name, str) or not name or not name.replace("_", "a").isalnum():
            raise ValueError(f"invalid symbol name {name!r}")
        return DimExpr("symbol", value=name)

    @staticmethod
    def product(parts: Iterable[object]) -> "DimExpr":
        flat: list[DimExpr] = []
        constant = 1
        for raw in parts:
            part = as_expr(raw)
            if part.op == "product":
                candidates = part.args
            else:
                candidates = (part,)
            for item in candidates:
                if item.op == "const":
                    constant *= int(item.value)
                else:
                    flat.append(item)
        if constant == 0:
            return DimExpr.const(0)
        if constant != 1 or not flat:
            flat.append(DimExpr.const(constant))
        flat.sort(key=str)
        return flat[0] if len(flat) == 1 else DimExpr("product", tuple(flat))

    @staticmethod
    def sum(parts: Iterable[object]) -> "DimExpr":
        flat: list[DimExpr] = []
        constant = 0
        for raw in parts:
            part = as_expr(raw)
            candidates = part.args if part.op == "sum" else (part,)
            for item in candidates:
                if item.op == "const":
                    constant += int(item.value)
                else:
                    flat.append(item)
        if constant or not flat:
            flat.append(DimExpr.const(constant))
        flat.sort(key=str)
        return flat[0] if len(flat) == 1 else DimExpr("sum", tuple(flat))

    @staticmethod
    def broadcast(left: object, right: object) -> "DimExpr":
        first, second = as_expr(left), as_expr(right)
        if first == second:
            return first
        if first.op == "const" and first.value == 1:
            return second
        if second.op == "const" and second.value == 1:
            return first
        return DimExpr("broadcast", (first, second))

    def symbols(self) -> frozenset[str]:
        if self.op == "symbol":
            return frozenset({str(self.value)})
        result: set[str] = set()
        for arg in self.args:
            result.update(arg.symbols())
        return frozenset(result)

    def evaluate(self, bindings: Mapping[str, int]) -> int | None:
        if self.op == "const":
            return int(self.value)
        if self.op == "symbol":
            value = bindings.get(str(self.value))
            return None if value is None else int(value)
        values = [arg.evaluate(bindings) for arg in self.args]
        if any(value is None for value in values):
            return None
        concrete = [int(value) for value in values if value is not None]
        if self.op == "product":
            return reduce(mul, concrete, 1)
        if self.op == "sum":
            return sum(concrete)
        if self.op == "broadcast":
            left, right = concrete
            if left == right:
                return left
            if left == 1:
                return right
            if right == 1:
                return left
            if left == 0 and right in {0, 1}:
                return 0
            if right == 0 and left in {0, 1}:
                return 0
            return None
        raise ValueError(f"unknown expression operation {self.op!r}")

    def upper_bound(self, bounds: Mapping[str, int]) -> int | None:
        return self.evaluate(bounds)

    def __str__(self) -> str:
        if self.op in {"const", "symbol"}:
            return str(self.value)
        if self.op == "broadcast":
            return f"broadcast({self.args[0]}, {self.args[1]})"
        token = "*" if self.op == "product" else "+"
        return token.join(f"({arg})" if arg.op != "const" and arg.op != "symbol" else str(arg) for arg in self.args)


def as_expr(value: object) -> DimExpr:
    if isinstance(value, DimExpr):
        return value
    if isinstance(value, int):
        return DimExpr.const(value)
    if isinstance(value, str):
        return DimExpr.symbol(value)
    raise TypeError(f"cannot convert {value!r} to a dimension expression")


def parse_dim(value: object) -> DimExpr:
    if isinstance(value, (int, str, DimExpr)):
        return as_expr(value)
    if isinstance(value, dict):
        if set(value) == {"mul"} and isinstance(value["mul"], list):
            return DimExpr.product(parse_dim(item) for item in value["mul"])
        if set(value) == {"add"} and isinstance(value["add"], list):
            return DimExpr.sum(parse_dim(item) for item in value["add"])
    raise ValueError(f"invalid dimension expression {value!r}")


def shape_product(shape: Iterable[DimExpr]) -> DimExpr:
    return DimExpr.product(shape)

