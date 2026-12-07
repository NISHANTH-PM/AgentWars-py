"""Focused tests for the local match viewer lifecycle.

Covers the post-match retention period, its configuration, the replay
recording, and clean shutdown on Ctrl+C.
"""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

import play
from client import BoardState, EndInfo, PlacedBomb, StartInfo, TurnState


def make_start(**overrides) -> StartInfo:
    params = {
        "match_id": "match1234",
        "resume_token": "resume",
        "you": "A",
        "size": 9,
        "pos": (0, 0),
        "opp_start": (8, 8),
        "obstacles": [(4, 4)],
        "turn_timeout_ms": 3000,
        "max_strikes": 3,
    }
    params.update(overrides)
    return StartInfo(**params)


def make_turn_state(t: int = 1) -> TurnState:
    board = BoardState(size=9, pos=(1, 1), opp=(7, 7), turn=t)
    board.trails.update({(0, 0), (0, 1)})
    board.opp_last_seen = (7, 7)
    return TurnState(
        t=t,
        pos=(1, 1),
        opp=(7, 7),
        trails=[(0, 0), (0, 1)],
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


class FakeViewer:
    """Records viewer calls for assertions."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.calls: list[tuple] = []

    def start(self) -> int:
        return self.port

    def set_mode(self, mode: str) -> None:
        self.calls.append(("set_mode", mode))

    def on_match_start(self, start, board, mode) -> None:
        self.calls.append(("start", start.match_id, mode))

    def on_turn(self, state) -> None:
        self.calls.append(("turn", state.t))

    def on_match_end(self, winner, reason, t, final_board=None) -> None:
        self.calls.append(("end", winner, reason, t))

    def stop(self) -> None:
        self.calls.append(("stop",))

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"


class HoldSecondsTests(unittest.TestCase):
    def test_default_is_300(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(play._viewer_hold_seconds(), 300)

    def test_env_override(self) -> None:
        with mock.patch.dict(os.environ, {"VIEWER_HOLD_SECONDS": "42"}):
            self.assertEqual(play._viewer_hold_seconds(), 42)

    def test_invalid_falls_back_to_default(self) -> None:
        with mock.patch.dict(os.environ, {"VIEWER_HOLD_SECONDS": "abc"}):
            self.assertEqual(play._viewer_hold_seconds(), 300)

    def test_negative_clamped_to_zero(self) -> None:
        with mock.patch.dict(os.environ, {"VIEWER_HOLD_SECONDS": "-5"}):
            self.assertEqual(play._viewer_hold_seconds(), 0)


class RetainViewerTests(unittest.TestCase):
    def test_prints_message_sleeps_and_stops(self) -> None:
        viewer = FakeViewer(3000)
        slept: list[int] = []
        out = io.StringIO()

        with redirect_stdout(out):
            play._retain_viewer(viewer, 300, sleep=slept.append)

        self.assertEqual(slept, [300])
        self.assertIn(("stop",), viewer.calls)
        text = out.getvalue()
        self.assertIn("[viewer] Match finished.", text)
        self.assertIn("Viewer available for 300 seconds at http://127.0.0.1:3000/", text)

    def test_keyboard_interrupt_stops_cleanly(self) -> None:
        viewer = FakeViewer(3000)

        def boom(_seconds):
            raise KeyboardInterrupt

        out = io.StringIO()
        with redirect_stdout(out):
            play._retain_viewer(viewer, 300, sleep=boom)

        self.assertIn(("stop",), viewer.calls)
        self.assertIn("Interrupted", out.getvalue())

    def test_zero_seconds_does_not_sleep_but_stops(self) -> None:
        viewer = FakeViewer(3000)
        slept: list[int] = []
        out = io.StringIO()

        with redirect_stdout(out):
            play._retain_viewer(viewer, 0, sleep=slept.append)

        self.assertEqual(slept, [])
        self.assertIn(("stop",), viewer.calls)

    def test_none_viewer_is_noop(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            play._retain_viewer(None, 300, sleep=lambda *_: None)
        self.assertEqual(out.getvalue(), "")


class StartReplayViewerTests(unittest.TestCase):
    def test_disabled_port_returns_none(self) -> None:
        with mock.patch.object(play, "LocalViewer", FakeViewer):
            self.assertIsNone(
                play._start_replay_viewer(make_start(), "practice", [], {}, 0)
            )

    def test_replays_start_turns_and_end(self) -> None:
        created: list[FakeViewer] = []

        def factory(port):
            viewer = FakeViewer(port)
            created.append(viewer)
            return viewer

        turns = [play._record_turn_snapshot(make_turn_state(t=t)) for t in (1, 2, 3)]
        end = {"winner": "A", "reason": "trail", "t": 3, "final_board": {"x": 1}}

        with mock.patch.object(play, "LocalViewer", factory):
            viewer = play._start_replay_viewer(
                make_start(), "practice", turns, end, 3000
            )

        self.assertIsNotNone(viewer)
        self.assertEqual(
            [call[0] for call in viewer.calls],
            ["set_mode", "start", "turn", "turn", "turn", "end"],
        )
        self.assertIn(("start", "match1234", "practice"), viewer.calls)
        self.assertIn(("turn", 1), viewer.calls)
        self.assertIn(("turn", 3), viewer.calls)
        self.assertIn(("end", "A", "trail", 3), viewer.calls)


class ReplayRecordingTests(unittest.TestCase):
    def test_match_data_is_recorded_across_callbacks(self) -> None:
        state: dict = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}
        start = make_start()
        match_state = play.setup_match(start, state)

        self.assertIs(state["_replay"]["start"], start)
        self.assertEqual(state["_replay"]["turns"], [])
        self.assertIsNone(state["_replay"]["end"])

        play.on_turn(make_turn_state(t=1), match_state, state)
        play.on_turn(make_turn_state(t=2), match_state, state)
        self.assertEqual([snap["t"] for snap in state["_replay"]["turns"]], [1, 2])

        end = EndInfo(winner="A", reason="trail", t=2, you="A")
        play.on_match_end(end, {"agent": None}, state)

        self.assertEqual(state["matches"], 1)
        self.assertEqual(state["wins"], 1)
        self.assertEqual(
            state["_replay"]["end"],
            {"winner": "A", "reason": "trail", "t": 2, "final_board": None},
        )

    def test_turn_snapshot_copies_mutable_board_data(self) -> None:
        state = make_turn_state(t=5)
        snap = play._record_turn_snapshot(state)

        self.assertEqual(snap["t"], 5)
        self.assertEqual(snap["pos"], (1, 1))
        self.assertEqual(snap["oppLastSeen"], (7, 7))
        self.assertEqual(snap["trails"], [(0, 0), (0, 1)])

        state.board.trails.add((5, 5))
        self.assertNotIn((5, 5), snap["trails"])

    def test_no_replay_when_no_match_completed(self) -> None:
        state: dict = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}
        with mock.patch.object(play, "_start_replay_viewer") as starter:
            play._replay_after_match(mock.Mock(viewer_port=3000), state)
        starter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
