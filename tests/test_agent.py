"""Tests for :mod:`strategy.agent` and its runtime integration in ``play``."""

from __future__ import annotations

import unittest
from unittest import mock

import play
from client import Action, BoardState, TurnState
from core.decision_types import (
    DecisionAction,
    DecisionKind,
    DecisionResult,
    ExplorationPolicy,
)
from strategy.agent import Agent
from strategy.decision import NoEligibleCandidateError
from strategy.movement import ScoringWeights
from strategy.opponent import Visibility
from strategy.search import NodeBudget, choose_move
from strategy.simulation import SimState


def all_cells() -> set[tuple[int, int]]:
    """Return every coordinate on the 9x9 board."""
    return {(row, col) for row in range(9) for col in range(9)}


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    opp_last_seen: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] = (),
    trails: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] | set[tuple[int, int]] = (),
    turn: int = 0,
) -> BoardState:
    """Construct a controlled ``BoardState`` for agent tests."""
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        opp_last_seen=opp_last_seen,
        turn=turn,
    )
    board.obstacles.update(obstacles)
    board.trails.update(trails)
    board.visited_vision.update(visited)
    return board


def fully_open_board(pos: tuple[int, int] = (4, 4)) -> BoardState:
    """Return a fully explored, empty board."""
    return make_board(pos=pos, visited=all_cells())


def trapped_board(pos: tuple[int, int] = (4, 4)) -> BoardState:
    """Return a board where every neighbour of ``pos`` is blocked."""
    neighbours = [
        (pos[0] + dr, pos[1] + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0)
    ]
    return make_board(pos=pos, obstacles=tuple(neighbours))


def board_snapshot(board: BoardState) -> tuple[object, ...]:
    """Capture every mutable field of a board for mutation checks."""
    return (
        board.size,
        board.you,
        board.pos,
        board.opp,
        board.opp_last_seen,
        set(board.obstacles),
        set(board.trails),
        set(board.visited_vision),
        board.pickup,
        board.has_bomb,
        board.placed,
        board.turn,
        board.strikes,
    )


def make_turn_state(board: BoardState, *, turn: int = 1) -> TurnState:
    """Build a minimal ``TurnState`` around ``board`` for runtime tests."""
    return TurnState(
        t=turn,
        pos=board.pos,
        opp=board.opp,
        trails=list(board.trails),
        pickup=board.pickup,
        has_bomb=board.has_bomb,
        placed=board.placed,
        strikes=board.strikes,
        deadline_ms=3000,
        board=board,
    )


class AgentDecisionTests(unittest.TestCase):
    """The coordinator produces valid, legal decisions on an open board."""

    def setUp(self) -> None:
        self.agent = Agent()

        self.board = fully_open_board()

    def test_returns_valid_decision_result(self) -> None:
        result = self.agent.decide(self.board)

        self.assertIsInstance(result, DecisionResult)
        self.assertIs(result.selected_action.kind, DecisionKind.MOVE)
        self.assertIsNotNone(result.selected_candidate)
        self.assertEqual(
            result.selected_candidate, result.ranked_candidates[0]
        )
        self.assertTrue(result.ranked_candidates)

    def test_selected_movement_is_legal(self) -> None:
        result = self.agent.decide(self.board)

        self.assertIn(result.selected_action.direction, self.board.legal_moves())

    def test_default_weights_are_unchanged(self) -> None:
        self.assertEqual(self.agent._evaluator.weights, ScoringWeights())
        self.assertEqual(
            self.agent._evaluator.policy, ExplorationPolicy.CONSERVATIVE
        )

    def test_input_board_is_not_mutated(self) -> None:
        board = fully_open_board()
        board.opp = (0, 0)
        board.opp_last_seen = (0, 0)
        before = board_snapshot(board)

        self.agent.decide(board)

        self.assertEqual(board_snapshot(board), before)


class AgentOpponentHistoryTests(unittest.TestCase):
    """Opponent observations persist across turns and reset between matches."""

    def test_opponent_history_persists_across_turns(self) -> None:
        agent = Agent()

        agent.decide(
            make_board(pos=(4, 4), opp=(0, 0), turn=0, visited=all_cells())
        )
        agent.decide(
            make_board(pos=(4, 4), opp=(0, 1), turn=1, visited=all_cells())
        )

        movements = agent.opponent_model.movements
        self.assertEqual(len(movements), 1)
        self.assertEqual(movements[0].direction, "E")

    def test_reset_clears_opponent_history(self) -> None:
        agent = Agent()

        agent.decide(
            make_board(pos=(4, 4), opp=(0, 0), turn=0, visited=all_cells())
        )
        agent.decide(
            make_board(pos=(4, 4), opp=(0, 1), turn=1, visited=all_cells())
        )
        self.assertTrue(agent.opponent_model.movements)

        agent.reset()

        self.assertEqual(agent.opponent_model.movements, ())
        self.assertIs(
            agent.opponent_model.snapshot().visibility, Visibility.UNKNOWN
        )


class AgentNoCandidateTests(unittest.TestCase):
    """An empty evaluation collection surfaces as a decision error."""

    def test_empty_evaluation_collection_raises(self) -> None:
        agent = Agent()

        with self.assertRaises(NoEligibleCandidateError):
            agent.decide(trapped_board())


class RuntimeConversionTests(unittest.TestCase):
    """Protocol conversion stays at the runtime boundary."""

    def test_move_decision_converts_to_move_action(self) -> None:
        board = fully_open_board()
        result = Agent().decide(board)

        action = play._action_from_decision(result)

        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.dir, result.selected_action.direction)

    def test_bomb_decision_converts_to_place_bomb_action(self) -> None:
        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.BOMB, countdown=3
            )
        )

        action = play._action_from_decision(result)

        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "BOMB")
        self.assertEqual(action.cd, 3)


class RuntimeFallbackTests(unittest.TestCase):
    """Runtime fallbacks keep exceptions from escaping ``on_turn``."""

    def test_fallback_returns_action_when_decision_raises(self) -> None:
        board = fully_open_board()

        class FailingAgent:
            def decide(self, _board: BoardState) -> DecisionResult:
                raise RuntimeError("boom")

        match_state = {"agent": FailingAgent()}
        state = make_turn_state(board)

        with self.assertLogs(play.logger, level="ERROR"):
            action = play.on_turn(state, match_state, {})

        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, board.legal_moves())

    def test_no_legal_move_fallback_is_deterministic(self) -> None:
        board = trapped_board()
        self.assertEqual(board.legal_moves(), [])

        first = play._fallback_action(board)
        second = play._fallback_action(board)

        self.assertEqual(first, second)
        self.assertEqual(first.kind, "MOVE")
        self.assertEqual(first.dir, "N")


class AgentAdversarialIntegrationTests(unittest.TestCase):
    """Phase 4 adversarial search is used only under reliable, bounded inputs."""

    def test_search_path_used_when_opponent_visible(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(8, 8),
            opp_last_seen=(8, 8),
            visited=all_cells(),
        )

        result = Agent().decide(board)

        self.assertEqual(result.metadata.get("search"), "adversarial")
        self.assertIs(result.selected_action.kind, DecisionKind.MOVE)
        self.assertEqual(result.selected_candidate, result.ranked_candidates[0])

        expected = choose_move(
            SimState(
                me=(4, 4),
                opp=(8, 8),
                trails=frozenset(),
                obstacles=frozenset(),
                size=9,
            ),
            depth=2,
            budget=NodeBudget(5000),
        )
        self.assertEqual(result.selected_action.direction, expected)
        self.assertIn(result.selected_action.direction, board.legal_moves())

    def test_fallback_when_search_raises(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(8, 8),
            opp_last_seen=(8, 8),
            visited=all_cells(),
        )

        with mock.patch(
            "strategy.agent.choose_move", side_effect=RuntimeError("boom")
        ):
            result = Agent().decide(board)

        self.assertNotEqual(result.metadata.get("search"), "adversarial")
        self.assertIs(result.selected_action.kind, DecisionKind.MOVE)
        self.assertIn(result.selected_action.direction, board.legal_moves())

    def test_fallback_when_opponent_unknown(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())

        result = Agent().decide(board)

        self.assertNotEqual(result.metadata.get("search"), "adversarial")
        self.assertIn(result.selected_action.direction, board.legal_moves())

    def test_fallback_when_opponent_stale(self) -> None:
        # A remembered but no-longer-visible opponent must not be searched.
        board = make_board(
            pos=(4, 4),
            opp=None,
            opp_last_seen=(0, 0),
            visited=all_cells(),
        )

        result = Agent().decide(board)

        self.assertNotEqual(result.metadata.get("search"), "adversarial")
        self.assertIn(result.selected_action.direction, board.legal_moves())

    def test_fallback_when_budget_exhausted(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(8, 8),
            opp_last_seen=(8, 8),
            visited=all_cells(),
        )

        result = Agent(search_node_budget=1).decide(board)

        self.assertNotEqual(result.metadata.get("search"), "adversarial")
        self.assertIs(result.selected_action.kind, DecisionKind.MOVE)
        self.assertIn(result.selected_action.direction, board.legal_moves())

    def test_search_disabled_matches_evaluator_path(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(8, 8),
            opp_last_seen=(8, 8),
            visited=all_cells(),
        )

        result = Agent(search=False).decide(board)

        self.assertNotIn("search", result.metadata)


if __name__ == "__main__":
    unittest.main()
