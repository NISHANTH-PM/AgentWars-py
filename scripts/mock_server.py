"""Local, development-only AgentWars WebSocket mock server.

Simulates one complete match so ``play.py`` can be exercised against the real
runner without touching any official server. This module is standalone: it
imports only the standard library and ``websockets`` and deliberately does not
import production code from ``client/``.

Protocol fields are derived from the existing client implementation:

* ``lobby_join``  -> ``client/runner.py`` lines 156-159
* ``start``       -> ``client/runner.py`` lines 38-50
* ``turn``        -> ``client/runner.py`` lines 53-96
* ``act`` (move)  -> ``client/types.py`` lines 54-64
* ``act`` (bomb)  -> ``client/types.py`` lines 54-64
* ``end``         -> ``client/runner.py`` lines 278-286
* ``lobby_done``  -> ``client/runner.py`` lines 332-343

Usage:
    python -B scripts/mock_server.py --once
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from typing import Any

from websockets.asyncio.server import serve

# Mirrors client/types.py DIRECTIONS / DIR_DELTAS without importing client.
DIRECTIONS: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
DIR_DELTAS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}
BOMB_COUNTDOWNS = (2, 3, 4, 5)
BOARD_SIZE = 9


def log(message: str) -> None:
    print(f"[mock] {message}", flush=True)


class MatchSimulator:
    """Authoritative server-side state for a single simulated match."""

    def __init__(self, seat: str = "A") -> None:
        self.seat = seat
        self.match_id = "mock-match-0001"
        self.resume_token = "mock-resume-token"
        self.size = BOARD_SIZE
        self.pos: tuple[int, int] = (4, 4)
        self.opp: tuple[int, int] = (0, 0)
        self.obstacles: set[tuple[int, int]] = set()
        self.trails: set[tuple[int, int]] = set()
        self.pickup = False
        self.has_bomb = False
        self.strikes = 0
        self.turn = 0

    def start_payload(self) -> dict[str, Any]:
        return {
            "op": "start",
            "matchId": self.match_id,
            "resumeToken": self.resume_token,
            "you": self.seat,
            "size": self.size,
            "pos": list(self.pos),
            "oppStart": list(self.opp),
            "obstacles": [list(c) for c in sorted(self.obstacles)],
            "turnTimeoutMs": 3000,
            "maxStrikes": 3,
        }

    def turn_payload(self) -> dict[str, Any]:
        return {
            "op": "turn",
            "t": self.turn,
            "pos": list(self.pos),
            "opp": list(self.opp),
            "trails": [list(c) for c in sorted(self.trails)],
            "pickup": self.pickup,
            "hasBomb": self.has_bomb,
            "placed": None,
            "strikes": self.strikes,
            "deadlineMs": 3000,
        }

    def end_payload(self, reason: str) -> dict[str, Any]:
        return {
            "op": "end",
            "winner": self.seat,
            "reason": reason,
            "t": self.turn,
            "finalBoard": {"you": self.seat, "pos": list(self.pos)},
        }

    def _in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def validate_action(self, msg: dict[str, Any]) -> str | None:
        """Validate an ``act`` message and apply it. Return an error or ``None``."""
        if msg.get("op") != "act":
            return f"expected op='act', got {msg.get('op')!r}"
        if msg.get("t") != self.turn:
            return f"turn mismatch: action t={msg.get('t')!r}, expected {self.turn}"

        if "move" in msg:
            direction = msg["move"]
            if direction not in DIR_DELTAS:
                return f"invalid direction {direction!r}; expected one of {DIRECTIONS}"
            dr, dc = DIR_DELTAS[direction]
            target = (self.pos[0] + dr, self.pos[1] + dc)
            if not self._in_bounds(*target):
                return f"move {direction!r} out of bounds -> {target}"
            if target in self.obstacles:
                return f"move {direction!r} into obstacle at {target}"
            if target in self.trails:
                return f"move {direction!r} into trail at {target}"
            if target == self.opp:
                return f"move {direction!r} onto opponent at {target}"
            self.trails.add(self.pos)
            self.pos = target
            log(f"turn {self.turn}: accepted MOVE {direction} -> {self.pos}")
            return None

        if msg.get("act") == "BOMB":
            countdown = msg.get("cd")
            if countdown not in BOMB_COUNTDOWNS:
                return f"invalid bomb countdown {countdown!r}; expected 2..5"
            if not self.has_bomb:
                return "bomb placed without holding the bomb"
            log(f"turn {self.turn}: accepted BOMB cd={countdown} at {self.pos}")
            return None

        return f"unrecognized action payload: {msg!r}"


async def receive_json(ws: Any, timeout: float) -> dict[str, Any]:
    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError(f"expected JSON object, got {type(msg).__name__}")
    return msg


async def run_match(ws: Any, turns: int, timeout: float) -> bool:
    """Drive one match. Return True only if every check passed."""
    sim = MatchSimulator()

    log("waiting for lobby_join")
    join = await receive_json(ws, timeout)
    if join.get("op") != "lobby_join":
        log(f"FAIL: first message was not lobby_join: {join!r}")
        return False
    token = join.get("token")
    if not isinstance(token, str) or not token.strip():
        log("FAIL: lobby_join missing a non-empty token")
        return False
    log(f"lobby_join accepted (token length={len(token.strip())})")

    await ws.send(json.dumps({"op": "waiting", "matchId": sim.match_id, "you": sim.seat}))
    await ws.send(json.dumps(sim.start_payload()))
    log(f"sent start match={sim.match_id} seat={sim.seat} pos={sim.pos} opp={sim.opp}")

    valid_actions = 0
    for turn in range(turns):
        sim.turn = turn
        payload = sim.turn_payload()
        await ws.send(json.dumps(payload))
        log(f"sent turn t={turn} pos={sim.pos} trails={len(sim.trails)}")

        action = await receive_json(ws, timeout)
        error = sim.validate_action(action)
        if error is not None:
            log(f"FAIL at t={turn}: {error}")
            await ws.send(json.dumps(sim.end_payload("mock_validation_failed")))
            await ws.send(
                json.dumps(
                    {
                        "op": "lobby_done",
                        "played": 1,
                        "wins": 0,
                        "draws": 0,
                        "losses": 1,
                        "points": 0,
                    }
                )
            )
            return False
        valid_actions += 1

    await ws.send(json.dumps(sim.end_payload("mock_match_complete")))
    log(f"sent end winner={sim.seat} reason=mock_match_complete t={sim.turn}")
    await ws.send(
        json.dumps(
            {
                "op": "lobby_done",
                "played": 1,
                "wins": 1,
                "draws": 0,
                "losses": 0,
                "points": 3,
            }
        )
    )
    log("sent lobby_done")

    log(f"RESULT: PASS turns={turns} valid_actions={valid_actions}")
    return True


async def main_async(host: str, port: int, once: bool, turns: int, timeout: float) -> int:
    stop = asyncio.Event()
    outcome = {"ok": False}

    async def handler(ws: Any, *_: Any) -> None:
        peer = getattr(ws, "remote_address", None)
        log(f"connection from {peer}")
        try:
            outcome["ok"] = await run_match(ws, turns=turns, timeout=timeout)
        except Exception:  # noqa: BLE001 - development diagnostic
            outcome["ok"] = False
            log("exception while running mock match:")
            traceback.print_exc()
        finally:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
            stop.set()

    async with serve(handler, host, port):
        log(f"listening on ws://{host}:{port}/ws/agent")
        if once:
            await stop.wait()
        else:
            await asyncio.Future()

    log(f"RESULT: {'PASS' if outcome['ok'] else 'FAIL'}")
    return 0 if outcome["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Local AgentWars mock match server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--once", action="store_true", help="exit after one connection")
    args = parser.parse_args()
    try:
        return asyncio.run(
            main_async(args.host, args.port, args.once, max(1, args.turns), args.timeout)
        )
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
