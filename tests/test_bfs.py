"""Tests for :mod:`algorithms.bfs`."""

from __future__ import annotations

import unittest

from algorithms.bfs import (
    PathResult,
    Pathfinder,
    ReachabilityResult,
    reachable_cells,
    shortest_distance,
    shortest_path,
)
from client import BoardState
from core.board_analysis import BoardAnalyzer

ALL_CELLS: frozenset[tuple[int, int]] = frozenset(
    (row, col) for row in range(9) for col in range(9)
)


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    obstacles: frozenset[tuple[int, int]] = frozenset(),
    trails: frozenset[tuple[int, int]] = frozenset(),
    visited: frozenset[tuple[int, int]] = frozenset(),
) -> BoardState:
    """Construct a controlled ``BoardState`` for BFS tests."""
    board = BoardState(size=9, pos=pos, opp=opp)
    board.obstacles.update(obstacles)
    board.trails.update(trails)
    board.visited_vision.update(visited)
    return board


def open_analyzer() -> BoardAnalyzer:
    """Return an analyzer for a fully explored, empty board."""
    return BoardAnalyzer(make_board(visited=ALL_CELLS))


def chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Eight-direction movement distance on an empty board."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class ReachabilityTests(unittest.TestCase):
    """BFS reachability in open, obstructed, and partially known boards."""

    def test_open_area_reaches_every_cell(self) -> None:
        result = reachable_cells(open_analyzer(), (0, 0))

        self.assertIsInstance(result, ReachabilityResult)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, ALL_CELLS)
        self.assertEqual(result.unexplored, frozenset())
        self.assertEqual(result.order[0], (0, 0))
        self.assertEqual(len(result.order), 81)

    def test_open_area_distances_are_chebyshev(self) -> None:
        analyzer = open_analyzer()
        result = reachable_cells(analyzer, (0, 0))

        for target in ALL_CELLS:
            with self.subTest(target=target):
                self.assertEqual(
                    result.distance_to(target),
                    chebyshev((0, 0), target),
                )

    def test_obstacle_wall_disconnects_board(self) -> None:
        wall = frozenset((row, 4) for row in range(9))
        board = make_board(obstacles=wall, visited=ALL_CELLS - wall)
        analyzer = BoardAnalyzer(board)

        result = reachable_cells(analyzer, (0, 0))

        self.assertEqual(len(result.reachable), 36)
        self.assertTrue(all(col < 4 for _, col in result.reachable))
        self.assertFalse(result.is_reachable((0, 8)))
        self.assertNotIn((4, 4), result.reachable)

    def test_trail_wall_disconnects_board(self) -> None:
        wall = frozenset((row, 4) for row in range(9))
        board = make_board(trails=wall, visited=ALL_CELLS - wall)
        analyzer = BoardAnalyzer(board)

        result = reachable_cells(analyzer, (0, 0))

        self.assertEqual(len(result.reachable), 36)
        self.assertFalse(result.is_reachable((8, 8)))
        self.assertNotIn((8, 4), result.reachable)

    def test_opponent_is_never_traversed(self) -> None:
        board = make_board(
            opp=(4, 5),
            visited=ALL_CELLS,
        )
        analyzer = BoardAnalyzer(board)

        result = reachable_cells(analyzer, (4, 4))

        self.assertNotIn((4, 5), result.reachable)
        self.assertNotIn((4, 5), result.known_free)
        self.assertNotIn((4, 5), result.unexplored)

    def test_start_is_seeded_even_when_surrounded(self) -> None:
        ring = frozenset(
            {
                (3, 3),
                (3, 4),
                (3, 5),
                (4, 3),
                (4, 5),
                (5, 3),
                (5, 4),
                (5, 5),
            }
        )
        board = make_board(obstacles=ring, visited=ALL_CELLS - ring)
        analyzer = BoardAnalyzer(board)

        result = reachable_cells(analyzer, (4, 4))

        self.assertEqual(result.reachable, frozenset({(4, 4)}))
        self.assertEqual(result.distance_to((4, 4)), 0)

    def test_out_of_bounds_start_raises(self) -> None:
        analyzer = open_analyzer()

        for start in ((-1, 0), (0, -1), (9, 0), (0, 9)):
            with self.subTest(start=start):
                with self.assertRaises(ValueError):
                    reachable_cells(analyzer, start)


class UnexploredPolicyTests(unittest.TestCase):
    """Callers must opt in before BFS enters unexplored cells."""

    def setUp(self) -> None:
        self.board = make_board(visited=frozenset({(4, 4)}))
        self.analyzer = BoardAnalyzer(self.board)

    def test_unexplored_blocked_by_default(self) -> None:
        result = reachable_cells(self.analyzer, (4, 4))

        self.assertEqual(result.reachable, frozenset({(4, 4)}))
        self.assertEqual(result.known_free, frozenset({(4, 4)}))
        self.assertEqual(result.unexplored, frozenset())
        self.assertFalse(result.allow_unexplored)

    def test_unexplored_allowed_when_requested(self) -> None:
        result = reachable_cells(
            self.analyzer,
            (4, 4),
            allow_unexplored=True,
        )

        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, frozenset({(4, 4)}))
        self.assertEqual(result.unexplored, ALL_CELLS - {(4, 4)})
        self.assertTrue(result.allow_unexplored)

    def test_unexplored_is_distinguishable_from_known_free(self) -> None:
        result = reachable_cells(
            self.analyzer,
            (4, 4),
            allow_unexplored=True,
        )

        self.assertIn((4, 5), result.unexplored)
        self.assertNotIn((4, 5), result.known_free)
        self.assertEqual(result.distance_to((4, 5)), 1)
        self.assertTrue(
            result.known_free.isdisjoint(result.unexplored)
        )

    def test_mixed_known_free_corridor_stops_at_unexplored(self) -> None:
        board = make_board(
            visited=frozenset({(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)})
        )
        analyzer = BoardAnalyzer(board)

        blocked = reachable_cells(analyzer, (0, 0))
        allowed = reachable_cells(
            analyzer,
            (0, 0),
            allow_unexplored=True,
        )

        self.assertEqual(
            blocked.reachable,
            frozenset({(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)}),
        )
        self.assertEqual(allowed.reachable, ALL_CELLS)

    def test_path_obeys_unexplored_policy(self) -> None:
        denied = shortest_path(self.analyzer, (4, 4), (4, 5))
        permitted = shortest_path(
            self.analyzer,
            (4, 4),
            (4, 5),
            allow_unexplored=True,
        )

        self.assertFalse(denied.found)
        self.assertTrue(permitted.found)
        self.assertEqual(permitted.distance, 1)
        self.assertEqual(permitted.path, ((4, 4), (4, 5)))

    def test_distance_obeys_unexplored_policy(self) -> None:
        self.assertIsNone(
            shortest_distance(self.analyzer, (4, 4), (8, 8))
        )
        self.assertEqual(
            shortest_distance(
                self.analyzer,
                (4, 4),
                (8, 8),
                allow_unexplored=True,
            ),
            4,
        )


class BlockedStartReachabilityTests(unittest.TestCase):
    """The seeded start is reachable even when its cell is classified blocked."""

    def assert_start_reachable(
        self, result: ReachabilityResult, start: tuple[int, int]
    ) -> None:
        self.assertEqual(result.start, start)
        self.assertEqual(result.distance_to(start), 0)
        self.assertIn(start, result.reachable)

    def test_start_classified_as_opponent(self) -> None:
        analyzer = BoardAnalyzer(make_board(opp=(4, 4), visited=ALL_CELLS))

        result = reachable_cells(analyzer, (4, 4))

        self.assert_start_reachable(result, (4, 4))
        self.assertNotIn((4, 4), result.known_free)
        self.assertNotIn((4, 4), result.unexplored)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, ALL_CELLS - {(4, 4)})
        self.assertEqual(result.unexplored, frozenset())

    def test_start_classified_as_trail(self) -> None:
        analyzer = BoardAnalyzer(
            make_board(trails=frozenset({(4, 4)}), visited=ALL_CELLS)
        )

        result = reachable_cells(analyzer, (4, 4))

        self.assert_start_reachable(result, (4, 4))
        self.assertNotIn((4, 4), result.known_free)
        self.assertNotIn((4, 4), result.unexplored)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, ALL_CELLS - {(4, 4)})
        self.assertEqual(result.unexplored, frozenset())

    def test_start_classified_as_obstacle(self) -> None:
        analyzer = BoardAnalyzer(
            make_board(obstacles=frozenset({(4, 4)}), visited=ALL_CELLS)
        )

        result = reachable_cells(analyzer, (4, 4))

        self.assert_start_reachable(result, (4, 4))
        self.assertNotIn((4, 4), result.known_free)
        self.assertNotIn((4, 4), result.unexplored)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, ALL_CELLS - {(4, 4)})
        self.assertEqual(result.unexplored, frozenset())

    def test_start_classified_as_known_free(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=ALL_CELLS))

        result = reachable_cells(analyzer, (4, 4))

        self.assert_start_reachable(result, (4, 4))
        self.assertIn((4, 4), result.known_free)
        self.assertNotIn((4, 4), result.unexplored)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.known_free, ALL_CELLS)

    def test_blocked_start_does_not_unblock_other_cells(self) -> None:
        board = make_board(
            opp=(5, 4),
            obstacles=frozenset({(3, 4)}),
            trails=frozenset({(4, 4), (4, 5)}),
            visited=ALL_CELLS,
        )
        analyzer = BoardAnalyzer(board)

        result = reachable_cells(analyzer, (4, 4))

        self.assert_start_reachable(result, (4, 4))
        for blocked in ((3, 4), (4, 5), (5, 4)):
            with self.subTest(blocked=blocked):
                self.assertNotIn(blocked, result.reachable)
                self.assertNotIn(blocked, result.known_free)
                self.assertNotIn(blocked, result.unexplored)


class CachedResultImmutabilityTests(unittest.TestCase):
    """Cached reachability mappings cannot be mutated by callers."""

    def test_cached_distances_cannot_be_mutated(self) -> None:
        pathfinder = Pathfinder(open_analyzer())
        result = pathfinder.reachable_from((0, 0))

        with self.assertRaises(TypeError):
            result.distances[(0, 0)] = 99  # type: ignore[index]
        with self.assertRaises(TypeError):
            del result.distances[(0, 0)]  # type: ignore[attr-defined]

        again = pathfinder.reachable_from((0, 0))
        self.assertIs(result, again)
        self.assertEqual(again.distance_to((0, 0)), 0)
        self.assertEqual(again.distance_to((8, 8)), 8)

    def test_cached_parents_cannot_be_mutated(self) -> None:
        pathfinder = Pathfinder(open_analyzer())
        result = pathfinder.reachable_from((0, 0))

        with self.assertRaises(TypeError):
            result.parents[(0, 0)] = (1, 1)  # type: ignore[index]
        with self.assertRaises(TypeError):
            del result.parents[(0, 0)]  # type: ignore[attr-defined]

        again = pathfinder.reachable_from((0, 0))
        self.assertIs(result, again)
        self.assertIsNone(again.parents[(0, 0)])


class ShortestPathTests(unittest.TestCase):
    """Shortest-path results, reconstruction, and edge cases."""

    def assert_valid_path(
        self,
        path: tuple[tuple[int, int], ...],
        start: tuple[int, int],
        target: tuple[int, int],
    ) -> None:
        self.assertGreaterEqual(len(path), 1)
        self.assertEqual(path[0], start)
        self.assertEqual(path[-1], target)
        self.assertEqual(len(path), len(set(path)))
        for first, second in zip(path, path[1:]):
            self.assertEqual(
                max(
                    abs(first[0] - second[0]),
                    abs(first[1] - second[1]),
                ),
                1,
            )

    def test_open_area_shortest_path(self) -> None:
        analyzer = open_analyzer()
        result = shortest_path(analyzer, (0, 0), (2, 3))

        self.assertTrue(result.found)
        self.assertEqual(result.distance, 3)
        self.assertEqual(len(result.path), 4)
        self.assert_valid_path(result.path, (0, 0), (2, 3))

    def test_start_equals_target(self) -> None:
        result = shortest_path(open_analyzer(), (4, 4), (4, 4))

        self.assertIsInstance(result, PathResult)
        self.assertTrue(result.found)
        self.assertEqual(result.path, ((4, 4),))
        self.assertEqual(result.distance, 0)

    def test_start_equals_target_at_corner(self) -> None:
        result = shortest_path(open_analyzer(), (0, 0), (0, 0))

        self.assertTrue(result.found)
        self.assertEqual(result.distance, 0)
        self.assertEqual(result.path, ((0, 0),))

    def test_start_equals_target_for_unexplored_cell(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=frozenset()))
        result = shortest_path(analyzer, (4, 4), (4, 4))

        self.assertTrue(result.found)
        self.assertEqual(result.distance, 0)

    def test_unreachable_target_returns_clear_result(self) -> None:
        wall = frozenset((row, 4) for row in range(9))
        analyzer = BoardAnalyzer(
            make_board(obstacles=wall, visited=ALL_CELLS - wall)
        )

        result = shortest_path(analyzer, (0, 0), (0, 8))

        self.assertFalse(result.found)
        self.assertEqual(result.path, ())
        self.assertIsNone(result.distance)
        self.assertIsNone(shortest_distance(analyzer, (0, 0), (0, 8)))

    def test_obstacle_target_is_unreachable(self) -> None:
        board = make_board(
            obstacles=frozenset({(0, 1)}),
            visited=ALL_CELLS - {(0, 1)},
        )
        analyzer = BoardAnalyzer(board)

        result = shortest_path(analyzer, (0, 0), (0, 1))

        self.assertFalse(result.found)
        self.assertIsNone(result.distance)

    def test_trail_target_is_unreachable(self) -> None:
        board = make_board(
            trails=frozenset({(0, 1)}),
            visited=ALL_CELLS - {(0, 1)},
        )
        analyzer = BoardAnalyzer(board)

        self.assertFalse(shortest_path(analyzer, (0, 0), (0, 1)).found)

    def test_opponent_target_is_unreachable(self) -> None:
        board = make_board(opp=(0, 1), visited=ALL_CELLS)
        analyzer = BoardAnalyzer(board)

        self.assertFalse(shortest_path(analyzer, (0, 0), (0, 1)).found)

    def test_out_of_bounds_target_raises(self) -> None:
        analyzer = open_analyzer()

        for target in ((-1, 0), (0, 9), (9, 9)):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    shortest_path(analyzer, (0, 0), target)
                with self.assertRaises(ValueError):
                    shortest_distance(analyzer, (0, 0), target)

    def test_detour_around_obstacle_wall(self) -> None:
        wall = frozenset((row, 1) for row in range(8))
        board = make_board(obstacles=wall, visited=ALL_CELLS - wall)
        analyzer = BoardAnalyzer(board)

        result = shortest_path(analyzer, (0, 0), (0, 2))

        self.assertTrue(result.found)
        self.assertEqual(result.distance, 16)
        self.assertEqual(len(result.path), 17)
        self.assertIn((8, 1), result.path)
        self.assertTrue(wall.isdisjoint(result.path))
        self.assert_valid_path(result.path, (0, 0), (0, 2))

    def test_path_across_open_board_stays_in_bounds(self) -> None:
        result = shortest_path(open_analyzer(), (0, 0), (8, 8))

        self.assertTrue(result.found)
        self.assertEqual(result.distance, 8)
        self.assertEqual(len(result.path), 9)
        self.assert_valid_path(result.path, (0, 0), (8, 8))
        self.assertTrue(
            all(0 <= row <= 8 and 0 <= col <= 8 for row, col in result.path)
        )


class PathfinderTests(unittest.TestCase):
    """Caching and repeated-query behavior."""

    def test_repeated_reachability_is_cached(self) -> None:
        pathfinder = Pathfinder(open_analyzer())

        first = pathfinder.reachable_from((0, 0))
        second = pathfinder.reachable_from((0, 0))

        self.assertIs(first, second)

    def test_repeated_distance_queries(self) -> None:
        pathfinder = Pathfinder(open_analyzer())

        self.assertEqual(pathfinder.distance((0, 0), (2, 3)), 3)
        self.assertEqual(pathfinder.distance((0, 0), (2, 3)), 3)
        self.assertEqual(pathfinder.distance((0, 0), (8, 8)), 8)
        self.assertEqual(pathfinder.distance((0, 0), (0, 0)), 0)

    def test_clear_cache(self) -> None:
        pathfinder = Pathfinder(open_analyzer())

        first = pathfinder.reachable_from((0, 0))
        pathfinder.clear_cache()
        second = pathfinder.reachable_from((0, 0))

        self.assertIsNot(first, second)
        self.assertEqual(first.reachable, second.reachable)

    def test_snapshot_ignores_later_board_changes(self) -> None:
        board = make_board(visited=ALL_CELLS)
        analyzer = BoardAnalyzer(board)
        pathfinder = Pathfinder(analyzer)

        board.obstacles.add((0, 1))

        self.assertEqual(
            pathfinder.distance((0, 0), (0, 8)),
            chebyshev((0, 0), (0, 8)),
        )
        self.assertTrue(
            pathfinder.shortest_path((0, 0), (0, 1)).found
        )
        self.assertFalse(
            Pathfinder(analyzer).shortest_path((0, 0), (0, 1)).found
        )

    def test_one_off_functions_agree_with_pathfinder(self) -> None:
        analyzer = open_analyzer()
        pathfinder = Pathfinder(analyzer)

        self.assertEqual(
            reachable_cells(analyzer, (3, 3)).reachable,
            pathfinder.reachable_from((3, 3)).reachable,
        )
        self.assertEqual(
            shortest_path(analyzer, (3, 3), (6, 1)).path,
            pathfinder.shortest_path((3, 3), (6, 1)).path,
        )
        self.assertEqual(
            shortest_distance(analyzer, (3, 3), (6, 1)),
            pathfinder.distance((3, 3), (6, 1)),
        )


if __name__ == "__main__":
    unittest.main()
