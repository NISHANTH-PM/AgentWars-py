"""Tests for the Phase 4B bounded simultaneous-move maximin search."""

from __future__ import annotations

import unittest

from strategy.search import NodeBudget, adversarial_move, choose_move
from strategy.simulation import SimState, legal_moves


class ChooseMoveTests(unittest.TestCase):
    def test_returns_legal_move(self) -> None:
        state = SimState(
            me=(4, 4),
            opp=(8, 8),
            trails=frozenset(),
            obstacles=frozenset(),
            size=9,
        )
        move = choose_move(state, depth=2, node_budget=2000)
        self.assertIn(move, legal_moves(state, "me"))

    def test_deterministic(self) -> None:
        state = SimState((4, 4), (8, 8), frozenset(), frozenset(), 9)
        self.assertEqual(
            choose_move(state, depth=2, node_budget=1500),
            choose_move(state, depth=2, node_budget=1500),
        )

    def test_none_when_stuck(self) -> None:
        state = SimState(
            (0, 0), (8, 8), frozenset(), frozenset({(0, 1), (1, 0), (1, 1)}), 9
        )
        self.assertIsNone(choose_move(state, depth=2, node_budget=500))

    def test_tiny_budget_still_returns_legal(self) -> None:
        state = SimState((4, 4), (8, 8), frozenset(), frozenset(), 9)
        move = choose_move(state, depth=3, node_budget=1)
        self.assertIn(move, legal_moves(state, "me"))

    def test_avoids_self_trap(self) -> None:
        # Pocket at (1, 2): its only exit is (2, 2). Stepping North strands us.
        obstacles = {
            (0, 1), (0, 2), (0, 3),
            (1, 1), (1, 3),
            (2, 1), (2, 3),
        }
        state = SimState((2, 2), (4, 4), frozenset(), frozenset(obstacles), 5)
        self.assertIn("N", legal_moves(state, "me"))  # the trap is available...
        move = choose_move(state, depth=2, node_budget=5000)
        self.assertNotEqual(move, "N")  # ...but maximin must not take it


class BudgetTests(unittest.TestCase):
    def test_budget_decrements(self) -> None:
        budget = NodeBudget(3)
        self.assertFalse(budget.exhausted())
        budget.spend()
        budget.spend()
        self.assertFalse(budget.exhausted())
        budget.spend()
        self.assertTrue(budget.exhausted())
        self.assertTrue(budget.truncated)

    def test_unspent_budget_is_not_truncated(self) -> None:
        budget = NodeBudget(3)
        self.assertFalse(budget.exhausted())
        self.assertFalse(budget.truncated)


class AdversarialMoveTests(unittest.TestCase):
    def test_entry_point(self) -> None:
        move = adversarial_move(
            size=9,
            me=(4, 4),
            opp=(8, 8),
            trails=[],
            obstacles=[],
            depth=2,
            node_budget=1000,
        )
        self.assertIn(move, ("N", "NE", "E", "SE", "S", "SW", "W", "NW"))


if __name__ == "__main__":
    unittest.main()
