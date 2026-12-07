"""Match-level coordinator that ties the analysis components into a decision.

:class:`Agent` owns the per-match stateful parts of the strategy (a single
:class:`~strategy.opponent.OpponentModel`) plus the reusable stateless parts (a
:class:`~strategy.movement.MovementEvaluator` and a
:class:`~strategy.decision.DecisionEngine`). On every turn it observes the
opponent exactly once and passes that explicit estimate to the evaluator, so the
evaluator never observes the opponent a second time.

Decision path
-------------
The **proven** path is the :class:`~strategy.movement.MovementEvaluator` feeding
the :class:`~strategy.decision.DecisionEngine`. When it is safe to do so, the
coordinator additionally runs the bounded Phase 4 adversarial search
(:mod:`strategy.search`) and, *only if that search completes*, promotes its
chosen direction to the top of the decision ranking.

The adversarial search is used only when all of the following hold:

* it is enabled (``search=True``);
* the opponent is **currently visible** (``Visibility.VISIBLE``), so no position
  has to be invented under fog of war;
* the :class:`~client.BoardState` converts cleanly into a
  :class:`~strategy.simulation.SimState`;
* the search finishes within its strict node budget *and* wall-clock deadline;
* the search does not raise.

If any of those fail — an unknown or stale opponent, a conversion failure, an
exhausted budget, a passed deadline, or any exception — the coordinator falls
back to the evaluator/engine decision unchanged. The search can therefore never
stall a live turn or fabricate an opponent position.

The coordinator does not mutate the supplied :class:`~client.BoardState`; the
evaluator takes its own snapshots internally. It deliberately keeps no
``Pathfinder`` or ``TerritoryAnalyzer`` instances, because those are constructed
per evaluation and are not meant to outlive a turn.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from client import BoardState
from core.decision_types import (
    DecisionAction,
    DecisionKind,
    DecisionResult,
    ExplorationPolicy,
)
from strategy.decision import DecisionEngine
from strategy.movement import MovementEvaluator, ScoringWeights
from strategy.opponent import OpponentEstimate, OpponentModel, Visibility
from strategy.search import NodeBudget, choose_move
from strategy.simulation import SimState

__all__ = ["Agent"]


class Agent:
    """Coordinates opponent modelling, movement evaluation, and selection.

    Args:
        weights: Component weights or a partial mapping of weight overrides.
            ``None`` keeps the :class:`MovementEvaluator` defaults unchanged.
        policy: Exploration policy used by the evaluation layer. Defaults to
            conservative exploration.
        search: Whether to attempt the bounded adversarial search before
            falling back to the evaluator/engine path. Disabling it restores
            the pre-Phase-4 behaviour exactly.
        search_depth: Joint-ply lookahead depth for the adversarial search.
        search_node_budget: Strict node cap for one adversarial search. The
            search is only trusted when it completes within this cap.
        search_time_budget_ms: Wall-clock deadline, in milliseconds, for one
            adversarial search. ``None`` disables the wall-clock guard (the
            node budget still applies).
    """

    def __init__(
        self,
        *,
        weights: ScoringWeights | Mapping[str, float] | None = None,
        policy: object = ExplorationPolicy.CONSERVATIVE,
        search: bool = True,
        search_depth: int = 2,
        search_node_budget: int = 5000,
        search_time_budget_ms: int | None = 250,
    ) -> None:
        self._opponent_model = OpponentModel()
        self._evaluator = MovementEvaluator(weights, policy=policy)
        self._engine = DecisionEngine()
        self._search_enabled = search
        self._search_depth = search_depth
        self._search_node_budget = search_node_budget
        self._search_time_budget_ms = search_time_budget_ms

    def decide(self, board: BoardState) -> DecisionResult:
        """Observe the opponent once, evaluate every legal move, and select one.

        The evaluator/engine decision is always computed first. When the
        adversarial search is available and trustworthy it overrides the chosen
        direction; otherwise the evaluator/engine decision is returned as-is.

        Args:
            board: Current client-side board memory. It is not mutated.

        Returns:
            The selected :class:`DecisionResult`.

        Raises:
            NoEligibleCandidateError: If no legal movement candidate exists.
        """
        estimate = self._opponent_model.estimate(board)
        evaluations = self._evaluator.evaluate_all(
            board, opponent=estimate
        )
        baseline = self._engine.decide(evaluations)

        direction = self._adversarial_direction(board, estimate)
        if direction is None:
            return baseline

        override = self._override_with_search(baseline, direction)
        if override is None:
            return baseline
        return override

    def _adversarial_direction(
        self, board: BoardState, estimate: OpponentEstimate
    ) -> str | None:
        """Run the bounded adversarial search, or return ``None`` to fall back.

        Returns a direction only when the opponent is currently visible, the
        board converts to a simulation state, and the search completes within
        its budget and deadline without raising.
        """
        if not self._search_enabled:
            return None

        snapshot = estimate.snapshot
        if snapshot.visibility is not Visibility.VISIBLE:
            # Never invent an opponent position under fog of war.
            return None
        opponent = snapshot.position
        if opponent is None:
            return None

        try:
            origin = (int(board.pos[0]), int(board.pos[1]))
            opponent_pos = (int(opponent[0]), int(opponent[1]))
            if origin == opponent_pos:
                return None
            state = SimState(
                me=origin,
                opp=opponent_pos,
                trails=frozenset(board.trails),
                obstacles=frozenset(board.obstacles),
                size=int(board.size),
            )
            deadline = None
            if self._search_time_budget_ms is not None:
                deadline = (
                    time.monotonic() + self._search_time_budget_ms / 1000.0
                )
            budget = NodeBudget(self._search_node_budget, deadline=deadline)
            direction = choose_move(
                state, depth=self._search_depth, budget=budget
            )
        except Exception:
            # Any conversion or search failure falls back to the evaluator.
            return None

        if direction is None or budget.truncated:
            # Stuck, or the search was cut off: do not trust an incomplete result.
            return None
        return direction

    def _override_with_search(
        self, baseline: DecisionResult, direction: str
    ) -> DecisionResult | None:
        """Promote ``direction`` to the top of ``baseline``'s ranking.

        Returns ``None`` when no evaluated candidate matches ``direction`` (a
        conversion inconsistency), so the caller can fall back.
        """
        selected = None
        rest = []
        for evaluation in baseline.ranked_candidates:
            if selected is None and evaluation.candidate.direction == direction:
                selected = evaluation
            else:
                rest.append(evaluation)
        if selected is None:
            return None

        candidate = selected.candidate
        metadata = dict(baseline.metadata)
        metadata["search"] = "adversarial"
        metadata["search_direction"] = candidate.direction
        return DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.MOVE, direction=candidate.direction
            ),
            ranked_candidates=(selected, *rest),
            selected_candidate=selected,
            reasoning=(
                f"Adversarial search selected {candidate.direction} to "
                f"{candidate.destination}"
            ),
            metadata=metadata,
        )

    def reset(self) -> None:
        """Clear opponent observation history between matches."""
        self._opponent_model.reset()

    @property
    def opponent_model(self) -> OpponentModel:
        """The per-match opponent model owned by this agent."""
        return self._opponent_model
