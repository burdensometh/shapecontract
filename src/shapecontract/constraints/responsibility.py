"""Extensible responsibility layer for symbolic constraint solving.

This module is the *single* place that decides which facts are responsible
for a derived binding or for a contradiction.  The solver hot path drives the
layer while it propagates; every contradiction is reported through the same
layer, so the explanation embedded in a raised :class:`ContractError` and the
explanation produced by the standalone conflict analysis can never drift.

Design properties
-----------------

* Responsibility is keyed by **fact identity** (``Fact.fact_id``) and every
  emitted collection is deterministically ordered by that identity, so the
  minimal reason set depends neither on constraint insertion order nor on
  propagation visit order.
* A single forward pass records, per symbol, the fact that derived it plus the
  transitive support of that derivation.  A contradiction explanation is the
  support closure of the triggering facts — no additional solver runs are
  required, including on the successful path.
* Request bindings are ordinary facts in the layer (``request:binding:*``),
  therefore request-side responsibility and model-side responsibility are
  represented uniformly and neither can be silently dropped.
* New constraint kinds only need to call :meth:`derive` / :meth:`blame` when
  they bind a symbol or detect a contradiction; the selection logic itself
  never has to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact

CONTRADICTION_CODE = ErrorCode.SHAPE_CONTRADICTION
CONTRADICTION_STAGE = "bind"
REQUEST_BINDING_PREFIX = "request:binding:"


@dataclass(frozen=True, slots=True)
class Conflict:
    """The responsibility layer's verdict for an infeasible solve.

    ``fact_ids`` is an inclusion-minimal, identity-sorted reason set: every
    fact in it participates in the recorded derivation of the contradiction,
    and removing any one breaks that derivation.  The set is independent of
    constraint insertion order because derivation conflicts are resolved by
    the smallest fact identity.
    """

    fact_ids: tuple[str, ...]
    message: str

    def facts(self, catalog: Mapping[str, Fact]) -> tuple[Fact, ...]:
        return resolve_facts(self.fact_ids, catalog)


@dataclass
class ResponsibilityLayer:
    """Tracks provenance for one solver run.

    A fresh instance is created per :meth:`ConstraintSystem.solve` call, so
    the layer carries no cross-request state and is cheap on the hot path.
    """

    catalog: dict[str, Fact] = field(default_factory=dict)
    _support: dict[str, frozenset[str]] = field(default_factory=dict)

    # ------------------------------------------------------------------ facts

    def register(self, fact: Fact) -> None:
        """Make ``fact`` resolvable by identity.

        Re-registering the same identity keeps the first occurrence, which
        matches the identity semantics used everywhere else in diagnostics.
        """

        self.catalog.setdefault(fact.fact_id, fact)

    def register_all(self, facts: Iterable[Fact]) -> None:
        for fact in facts:
            self.register(fact)

    @staticmethod
    def request_binding_fact_id(symbol: str) -> str:
        return f"{REQUEST_BINDING_PREFIX}{symbol}"

    def request_binding_fact(self, symbol: str, value: int) -> Fact:
        """Represent an ``initial`` binding as a first-class request fact."""

        fact = Fact(
            self.request_binding_fact_id(symbol),
            f"request binds {symbol}={value}",
            owner="request",
        )
        self.register(fact)
        self._support[symbol] = frozenset({fact.fact_id})
        return fact

    def resolve(self, fact_id: str) -> Fact:
        return self.catalog[fact_id]

    # -------------------------------------------------------------- recording

    def derive(self, symbol: str, fact: Fact, support: Iterable[str] = ()) -> None:
        """Record that ``fact`` derives ``symbol`` with the given support.

        The first writer wins.  Solvers iterate constraints in an
        identity-sorted order, so the winning derivation — and hence every
        reason set — is independent of insertion order.
        """

        if symbol in self._support:
            return
        self.register(fact)
        self._support[symbol] = frozenset({fact.fact_id, *support})

    def support_for(self, symbols: Iterable[str]) -> frozenset[str]:
        """Return the joint fact support of the given symbols."""

        result: set[str] = set()
        for symbol in symbols:
            result.update(self._support.get(symbol, frozenset()))
        return frozenset(result)

    def used_fact_ids(self) -> frozenset[str]:
        result: set[str] = set()
        for support in self._support.values():
            result.update(support)
        return frozenset(result)

    def used_facts(self) -> tuple[Fact, ...]:
        return resolve_facts(sorted(self.used_fact_ids()), self.catalog)

    # ------------------------------------------------------------ blame / core

    def closure(self, seed: Iterable[str]) -> frozenset[str]:
        """Expand triggering facts into the transitive support closure."""

        result: set[str] = set()
        frontier = list(seed)
        while frontier:
            fact_id = frontier.pop()
            if fact_id in result:
                continue
            result.add(fact_id)
            for symbol, support in self._support.items():
                if fact_id in support:
                    frontier.extend(identifier for identifier in support if identifier not in result)
        return frozenset(result)

    def blame(
        self,
        triggering: Iterable[Fact],
        involved_symbols: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Compute the identity-sorted minimal reason set for a contradiction.

        ``triggering`` are the facts of the constraint that failed; the symbol
        support pulls in exactly the facts needed to make the conflicting
        sides concrete.  The closure walk stops on facts that have no further
        derivation (model declarations and request bindings), which keeps the
        set inclusion-minimal.
        """

        self.register_all(triggering)
        seed = [fact.fact_id for fact in triggering]
        seed.extend(self.support_for(involved_symbols))
        return tuple(sorted(self.closure(seed)))

    def conflict(self, message: str, triggering: Iterable[Fact], involved_symbols: Iterable[str] = ()) -> Conflict:
        return Conflict(self.blame(triggering, involved_symbols), message)

    def contradiction(
        self,
        message: str,
        triggering: Iterable[Fact],
        involved_symbols: Iterable[str] = (),
    ) -> ContractError:
        """Build the stable error for a contradiction using this layer only."""

        conflict = self.conflict(message, triggering, involved_symbols)
        return ContractError(
            CONTRADICTION_CODE,
            message,
            stage=CONTRADICTION_STAGE,
            facts=conflict.facts(self.catalog),
        )


def resolve_facts(fact_ids: Iterable[str], catalog: Mapping[str, Fact]) -> tuple[Fact, ...]:
    """Resolve identities to full facts in identity order.

    Unknown identities are skipped rather than raised: a reason set must never
    lose the remaining evidence because one fact was pruned by a caller.
    """

    return tuple(catalog[fact_id] for fact_id in fact_ids if fact_id in catalog)


def unique_facts(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    """Deduplicate facts by identity and return them in identity order."""

    by_id: dict[str, Fact] = {}
    for fact in facts:
        by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[key] for key in sorted(by_id))
