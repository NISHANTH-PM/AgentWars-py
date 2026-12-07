"""Deterministic ranking and selection over movement evaluations.

This module is the final, transport-agnostic decision step. It consumes
:class:`~core.decision_types.EvaluationResult` values produced elsewhere and
chooses the best eligible movement candidate. It never evaluates movement,
recomputes scores, or supplies strategy weights; ranking uses only the
caller-supplied ``final_score`` plus a documented deterministic tie-break.

Eligibility
-----------
A candidate is an *eligible movement candidate* when its terrain is
``KNOWN_FREE`` or ``UNEXPLORED``. The other :class:`~core.board_analysis.CellClass`
values (``OBSTACLE``, ``TRAIL``, ``OPPONENT``) describe destinations the agent
cannot legally occupy, so such evaluations are ranked after every eligible one
and are never selected. The contracts contain no separate "invalid" or
"available" flag, so terrain classification is the only such signal available.

The engine trusts the supplied :class:`EvaluationResult` objects. It uses
``CandidateMove.terrain`` to determine eligibility but does not independently
validate board boundaries, obstacle/trail occupancy, or movement legality.
The upstream ``MovementEvaluator`` is responsible for supplying legal movement
evaluations.

Missing measurements are *not* treated as zero. ``final_score`` is always
present on :class:`EvaluationResult`, so unassessed measurements simply do not
take part in ranking or eligibility.

Ranking policy
--------------
Eligible candidates are ordered by:

1. higher ``final_score`` first;
2. earlier :data:`client.DIRECTIONS` entry (``N, NE, E, SE, S, SW, W, NW``);
3. lexicographically smaller ``destination`` ``(row, col)``;
4. lexicographically smaller ``origin`` ``(row, col)``;
5. smaller terrain name;
6. fewer risk flags, then lexicographically smaller risk-flag names;
7. lexicographically smaller warning tuples;
8. stable representations of component scores and measurements.

Ineligible candidates follow eligible ones in the same order. Metadata is
deliberately excluded and never influences movement selection. Evaluations that
are identical across every ranking field are equivalent for ranking purposes;
their relative order is not guaranteed and may follow the supplied input order.
"""

from __future__ import annotations

from collections.abc import Iterable

from client import DIRECTIONS
from core.board_analysis import CellClass
from core.decision_types import (
    DecisionAction,
    DecisionKind,
    DecisionResult,
    EvaluationResult,
)

__all__ = [
    "DecisionEngine",
    "DecisionError",
    "NoEligibleCandidateError",
]

_ELIGIBLE_TERRAIN = frozenset(
    {CellClass.KNOWN_FREE, CellClass.UNEXPLORED}
)
_DIRECTION_ORDER = {
    direction: index for index, direction in enumerate(DIRECTIONS)
}


class DecisionError(Exception):
    """Base class for decision-engine errors."""


class NoEligibleCandidateError(DecisionError):
    """Raised when no evaluation describes an eligible movement candidate."""


def _ranking_key(result: EvaluationResult) -> tuple[object, ...]:
    """Return the documented tie-break key for one evaluation.

    Metadata is intentionally excluded: it is reasoning context, not a
    movement-ranking signal. Evaluations whose keys compare equal are
    equivalent for ranking purposes and are ordered stably from the input.
    """
    candidate = result.candidate
    return (
        0 if candidate.terrain in _ELIGIBLE_TERRAIN else 1,
        -result.final_score,
        _DIRECTION_ORDER[candidate.direction],
        candidate.destination,
        candidate.origin,
        candidate.terrain.value,
        len(result.risk_flags),
        tuple(sorted(flag.name for flag in result.risk_flags)),
        result.warnings,
        repr(result.scores),
        repr(result.measurements),
    )


class DecisionEngine:
    """Deterministic ranker and selector for movement evaluations.

    The engine is stateless; one instance can be reused for every decision.
    Call :meth:`rank` to obtain a full preference order, or :meth:`decide` to
    also build a validated :class:`DecisionResult`.
    """

    def is_eligible(self, evaluation: EvaluationResult) -> bool:
        """Return ``True`` when ``evaluation`` is a legal movement candidate."""
        return evaluation.candidate.terrain in _ELIGIBLE_TERRAIN

    def rank(
        self, evaluations: Iterable[EvaluationResult]
    ) -> tuple[EvaluationResult, ...]:
        """Return every evaluation in deterministic preference order.

        Eligible candidates come first and ineligible ones last. Duplicate
        directions or destinations are retained rather than collapsed.

        Args:
            evaluations: Evaluations to rank.

        Returns:
            A tuple ordered by the module's ranking policy. Empty when
            ``evaluations`` is empty.

        Raises:
            TypeError: If an item is not an :class:`EvaluationResult`.
        """
        items = self._validate(evaluations)
        return tuple(sorted(items, key=_ranking_key))

    def decide(
        self, evaluations: Iterable[EvaluationResult]
    ) -> DecisionResult:
        """Select the best eligible candidate and build a decision result.

        Args:
            evaluations: Evaluations to rank and select from.

        Returns:
            A :class:`DecisionResult` whose ``selected_action`` moves in the
            chosen candidate's direction, whose ``selected_candidate`` is the
            highest-ranked eligible evaluation, and whose ``ranked_candidates``
            contains every supplied evaluation.

        Raises:
            TypeError: If an item is not an :class:`EvaluationResult`.
            NoEligibleCandidateError: If no supplied evaluation is eligible.
        """
        items = self._validate(evaluations)
        ranked = tuple(sorted(items, key=_ranking_key))

        eligible_count = sum(
            1 for item in items if self.is_eligible(item)
        )
        if eligible_count == 0:
            raise NoEligibleCandidateError(
                "No eligible movement candidate among "
                f"{len(items)} evaluation(s)"
            )

        selected = ranked[0]
        candidate = selected.candidate
        return DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.MOVE,
                direction=candidate.direction,
            ),
            ranked_candidates=ranked,
            selected_candidate=selected,
            reasoning=(
                f"Selected {candidate.direction} to {candidate.destination} "
                f"with final score {selected.final_score:g}"
            ),
            metadata={
                "policy": (
                    "eligible_first,score_desc,direction,destination,origin,"
                    "terrain,risks,warnings"
                ),
                "evaluated_count": len(items),
                "eligible_count": eligible_count,
                "excluded_ineligible_count": len(items) - eligible_count,
                "selected_final_score": selected.final_score,
            },
        )

    @staticmethod
    def _validate(
        evaluations: Iterable[EvaluationResult],
    ) -> tuple[EvaluationResult, ...]:
        """Materialize ``evaluations`` and reject non-evaluation items."""
        items = tuple(evaluations)
        for item in items:
            if not isinstance(item, EvaluationResult):
                raise TypeError(
                    "evaluations must contain EvaluationResult values, got "
                    f"{item!r}"
                )
        return items
