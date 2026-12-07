"""Tests for the Phase 4A simultaneous-turn simulation."""

from __future__ import annotations

import unittest

from strategy.simulation import (
    DRAW,
    LOSS,
    WIN,
    SimState,
    evaluate_leaf,
    legal_moves,
    reachable_area,
    resolve_joint,
    terminal_value,
)


def _state(me=(4, 4), opp=(4, 6), trails=(), obstacles=(), size=9) -> SimState:
    return SimState(
        me=me,
        opp=opp,
        trails=frozenset(trails),
        obstacles=frozenset(obstacles),
        size=size,
    )


class LegalMoveTests(unittest.TestCase):
    def test_excludes_obstacle_trail_and_opponent(self) -> None:
        state = _state(
            me=(4, 4),
            opp=(4, 5),
            trails=[(3, 4)],
            obstacles=[(5, 4)],
        )
        moves = legal_moves(state, "me")
        self.assertNotIn("N", moves)  # trail
        self.assertNotIn("S", moves)  # obstacle
        self.assertNotIn("E", moves)  # opponent's cell
        self.assertIn("W", moves)

    def test_no_moves_when_cornered(self) -> None:
        state = _state(me=(0, 0), opp=(8, 8), obstacles=[(0, 1), (1, 0), (1, 1)])
        self.assertEqual(legal_moves(state, "me"), ())


class ResolveJointTests(unittest.TestCase):
    def test_normal_move_leaves_origins_as_trails(self) -> None:
        state = _state(me=(4, 4), opp=(4, 6))
        nxt = resolve_joint(state, "N", "S")
        self.assertEqual(nxt.me, (3, 4))
        self.assertEqual(nxt.opp, (5, 6))
        self.assertIn((4, 4), nxt.trails)
        self.assertIn((4, 6), nxt.trails)

    def test_same_destination_collision_blocks_both(self) -> None:
        state = _state(me=(4, 4), opp=(4, 6))
        nxt = resolve_joint(state, "E", "W")  # both target (4, 5)
        self.assertEqual(nxt.me, (4, 4))  # neither moves
        self.assertEqual(nxt.opp, (4, 6))
        self.assertIn((4, 5), nxt.trails)  # contested cell becomes trail
        self.assertNotIn((4, 4), nxt.trails)


class TerminalTests(unittest.TestCase):
    def test_win_when_opponent_has_no_moves(self) -> None:
        state = _state(me=(4, 4), opp=(0, 0), obstacles=[(0, 1), (1, 0), (1, 1)])
        self.assertEqual(terminal_value(state), WIN)

    def test_loss_when_i_have_no_moves(self) -> None:
        state = _state(me=(0, 0), opp=(8, 8), obstacles=[(0, 1), (1, 0), (1, 1)])
        self.assertEqual(terminal_value(state), LOSS)

    def test_draw_when_both_stuck(self) -> None:
        state = _state(
            me=(0, 0),
            opp=(8, 8),
            obstacles=[(0, 1), (1, 0), (1, 1), (8, 7), (7, 8), (7, 7)],
        )
        self.assertEqual(terminal_value(state), DRAW)


class ReachableTests(unittest.TestCase):
    def test_open_board_reaches_all(self) -> None:
        state = _state(me=(4, 4), opp=None)
        self.assertEqual(reachable_area(state, (4, 4)), 81)

    def test_trail_splits_region(self) -> None:
        state = _state(me=(0, 0), opp=None, trails=[(r, 4) for r in range(9)])
        self.assertEqual(reachable_area(state, (0, 0)), 36)  # left half only

    def test_leaf_prefers_space(self) -> None:
        roomy = _state(me=(4, 4), opp=(8, 8))
        cramped = _state(me=(0, 0), opp=(8, 8), obstacles=[(0, 1), (1, 0), (1, 1)])
        self.assertGreater(evaluate_leaf(roomy), evaluate_leaf(cramped))


if __name__ == "__main__":
    unittest.main()
