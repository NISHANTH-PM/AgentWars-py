"""Match-level coordinator that ties the analysis components into a decision.

:class:`Agent` owns the per-match stateful parts of the strategy (a single
:class:`~strategy.opponent.OpponentModel`) plus the reusable stateless parts (a
:class:`~strategy.movement.MovementEvaluator` and a
:class:`~strategy.decision.DecisionEngine`). On every turn it observes the
opponent exactly once and passes that explicit estimate to the evaluator, so the
evaluator never observes the opponent a second time.

The coordinator does not mutate the supplied :class:`~client.BoardState`; the
evaluator takes its own snapshots internally. It deliberately keeps no
``Pathfinder`` or ``TerritoryAnalyzer`` instances, because those are constructed
per evaluation and are not meant to outlive a turn.
"""

from __future__ import annotations

from collections.abc import Mapping

from client import BoardState
from core.decision_types import DecisionResult, ExplorationPolicy
from strategy.decision import DecisionEngine
from strategy.movement import MovementEvaluator, ScoringWeights
from strategy.opponent import OpponentModel

__all__ = ["Agent"]


class Agent:
    """Coordinates opponent modelling, movement evaluation, and selection.

    Args:
        weights: Component weights or a partial mapping of weight overrides.
            ``None`` keeps the :class:`MovementEvaluator` defaults unchanged.
        policy: Exploration policy used by the evaluation layer. Defaults to
            conservative exploration.
    """

    def __init__(
        self,
        *,
        weights: ScoringWeights | Mapping[str, float] | None = None,
        policy: object = ExplorationPolicy.CONSERVATIVE,
    ) -> None:
        self._opponent_model = OpponentModel()
        self._evaluator = MovementEvaluator(weights, policy=policy)
        self._engine = DecisionEngine()

    def decide(self, board: BoardState) -> DecisionResult:
        """Observe the opponent once, evaluate every legal move, and select one.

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
        return self._engine.decide(evaluations)

    def reset(self) -> None:
        """Clear opponent observation history between matches."""
        self._opponent_model.reset()

    @property
    def opponent_model(self) -> OpponentModel:
        """The per-match opponent model owned by this agent."""
        return self._opponent_model
