"""Phase 4A: lightweight simultaneous-turn simulation.

A minimal, allocation-light model of one Isolation-Arena turn used by the
bounded adversarial search. It implements only the *movement* rules:

* 9x9 grid, 8 compass directions (king moves).
* A move is legal iff the destination is in-bounds, not an obstacle, not a
  trail, and not the opponent's current cell.
* Simultaneous resolution: both agents pick without seeing the other's choice.
  - The origin cell of each mover becomes a trail.
  - Same-destination collision: neither agent moves, and the contested
    destination becomes a blocked trail.

Bombs, pickups, obstacles mutation and belief sets are intentionally out of
scope for 4A (see the Phase 4 design's later sub-phases).
"""

from __future__ import annotations

from dataclasses import dataclass

Coord = tuple[int, int]

# Canonical order: used for deterministic action expansion and tie-breaking.
DIRECTIONS: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

DELTAS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}

WIN: float = 1.0
LOSS: float = -1.0
DRAW: float = 0.0


@dataclass(frozen=True)
class SimState:
    """Immutable turn-local state. Frozen so it is safe to share across nodes."""

    me: Coord
    opp: Coord | None
    trails: frozenset[Coord]
    obstacles: frozenset[Coord]
    size: int = 9


def _target(pos: Coord, direction: str) -> Coord:
    dr, dc = DELTAS[direction]
    return (pos[0] + dr, pos[1] + dc)


def _in_bounds(state: SimState, cell: Coord) -> bool:
    return 0 <= cell[0] < state.size and 0 <= cell[1] < state.size


def _blocked(state: SimState, cell: Coord) -> bool:
    return cell in state.obstacles or cell in state.trails


def legal_moves(state: SimState, who: str) -> tuple[str, ...]:
    """Return legal directions for ``who`` in ``{"me", "opp"}`` in canonical order."""

    pos = state.me if who == "me" else state.opp
    if pos is None:
        return ()
    other = state.opp if who == "me" else state.me
    moves: list[str] = []
    for direction in DIRECTIONS:
        nxt = _target(pos, direction)
        if not _in_bounds(state, nxt):
            continue
        if _blocked(state, nxt):
            continue
        if other is not None and nxt == other:
            continue
        moves.append(direction)
    return tuple(moves)


def terminal_value(state: SimState) -> float | None:
    """Terminal utility from *my* perspective, or ``None`` if not terminal."""

    my_moves = legal_moves(state, "me")
    if not my_moves:
        if state.opp is not None and not legal_moves(state, "opp"):
            return DRAW
        return LOSS
    if state.opp is not None and not legal_moves(state, "opp"):
        return WIN
    return None


def resolve_joint(state: SimState, my_dir: str, opp_dir: str | None) -> SimState:
    """Resolve a simultaneous joint action into the next state."""

    my_dst = _target(state.me, my_dir)
    trails = set(state.trails)

    if state.opp is None or opp_dir is None:
        trails.add(state.me)
        return SimState(my_dst, state.opp, frozenset(trails), state.obstacles, state.size)

    opp_dst = _target(state.opp, opp_dir)
    if my_dst == opp_dst:
        # Same-destination collision: neither moves; destination is blocked.
        trails.add(my_dst)
        return SimState(state.me, state.opp, frozenset(trails), state.obstacles, state.size)

    trails.add(state.me)
    trails.add(state.opp)
    return SimState(my_dst, opp_dst, frozenset(trails), state.obstacles, state.size)


def reachable_area(state: SimState, origin: Coord) -> int:
    """Count free cells reachable from ``origin`` (8-neighbour flood fill)."""

    if _blocked(state, origin):
        return 0
    seen = {origin}
    stack = [origin]
    while stack:
        cur = stack.pop()
        for dr, dc in DELTAS.values():
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in seen or not _in_bounds(state, nxt) or _blocked(state, nxt):
                continue
            seen.add(nxt)
            stack.append(nxt)
    return len(seen)


def evaluate_leaf(state: SimState) -> float:
    """Cheap leaf heuristic from *my* perspective, in ``(-1, 1)``.

    Balances reachable territory and immediate mobility. Positive favours me.
    """

    my_area = reachable_area(state, state.me)
    opp_area = reachable_area(state, state.opp) if state.opp is not None else my_area
    area_total = state.size * state.size
    space = (my_area - opp_area) / area_total

    my_mob = len(legal_moves(state, "me"))
    opp_mob = len(legal_moves(state, "opp")) if state.opp is not None else 8
    mobility = (my_mob - opp_mob) / 8.0

    value = 0.7 * space + 0.3 * mobility
    if value > 0.99:
        return 0.99
    if value < -0.99:
        return -0.99
    return value
