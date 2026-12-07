"""Tests for the local viewer's browser schema compatibility adapter."""

from __future__ import annotations

import json
import socket
import unittest
from unittest import mock
from urllib.request import urlopen

import client.runner as client_runner
import play
from client import BoardState, PlacedBomb, StartInfo, TurnState


class BrowserCompatibleViewerTests(unittest.TestCase):
    def setUp(self) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.viewer = play.BrowserCompatibleViewer(port=port)
        self.assertEqual(self.viewer.start(), port)

    def tearDown(self) -> None:
        self.viewer.stop()

    def test_http_state_preserves_python_schema_and_maps_browser_schema(self) -> None:
        start = StartInfo(
            match_id="adapter-match",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[(1, 3)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(
            size=start.size,
            you=start.you,
            pos=start.pos,
            opp_start=start.opp_start,
            obstacles=start.obstacles,
        )
        self.viewer.on_match_start(start, board, "practice")

        turns = [
            TurnState(
                t=1,
                pos=(3, 3),
                opp=(5, 5),
                trails=[(4, 3), (4, 5)],
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
                deadline_ms=3000,
                board=BoardState(size=9, pos=(3, 3), opp=(5, 5)),
            ),
            TurnState(
                t=2,
                pos=(3, 4),
                opp=(5, 4),
                trails=[(4, 3), (4, 5), (3, 3)],
                pickup=True,
                has_bomb=False,
                placed=None,
                strikes=0,
                deadline_ms=3000,
                board=BoardState(size=9, pos=(3, 4), opp=(5, 4)),
            ),
            TurnState(
                t=3,
                pos=(3, 5),
                opp=(5, 3),
                trails=[(4, 3), (4, 5), (3, 3), (3, 4)],
                pickup=False,
                has_bomb=False,
                placed=PlacedBomb(pos=(4, 4), pt=3, cd=2),
                strikes=0,
                deadline_ms=3000,
                board=BoardState(size=9, pos=(3, 5), opp=(5, 3)),
            ),
        ]
        for state in turns:
            state.board.trails.update(state.trails)
            self.viewer.on_turn(state)

        final_board = {
            "t": 4,
            "size": 9,
            "obstacles": [[1, 3]],
            "posA": [3, 5],
            "posB": [5, 3],
            "trails": [[4, 3], [4, 5], [3, 3], [3, 4]],
            "pickup": False,
            "bombOwner": None,
            "placed": {"pos": [4, 4], "pt": 3, "cd": 2},
        }
        self.viewer.on_match_end("A", "NO_MOVES", 3, final_board=final_board)
        self.viewer.log_event("adapter test event")

        with urlopen(f"{self.viewer.url}state", timeout=2) as response:
            state = json.loads(response.read())

        self.assertEqual(len(state["history"]), 4)
        self.assertEqual(state["result"], "Winner A (NO_MOVES) at T=3")
        self.assertEqual(state["finalBoard"], final_board)
        self.assertEqual(len(state["frames"]), 4)

        pickup_frame = state["frames"][2]
        self.assertEqual(pickup_frame["pos"], [3, 4])
        self.assertEqual(pickup_frame["opp"], [5, 4])
        self.assertEqual(pickup_frame["knownTrails"], [[3, 3], [4, 3], [4, 5]])
        self.assertTrue(pickup_frame["pickup"])
        self.assertFalse(pickup_frame["hasBomb"])

        bomb_frame = state["frames"][3]
        self.assertEqual(bomb_frame["placed"], {"pos": [4, 4], "pt": 3, "cd": 2})
        self.assertIsNone(bomb_frame["chosenAction"])
        self.assertEqual(bomb_frame["legalMoves"], [])

        self.assertEqual(
            state["endInfo"],
            {
                "winner": "A",
                "won": True,
                "draw": False,
                "reason": "NO_MOVES",
                "t": 3,
                "result": "Winner A (NO_MOVES) at T=3",
                "finalBoard": final_board,
            },
        )
        event = state["events"][-1]
        self.assertEqual(event["msg"], "adapter test event")
        self.assertEqual(event["message"], "adapter test event")
        self.assertEqual(event["time"], event["ts"])
        self.assertEqual(event["type"], "INFO")

    def test_live_runner_uses_adapter_and_restores_original_viewer(self) -> None:
        original_viewer_class = client_runner.LocalViewer

        def verify_adapter(*args, **kwargs) -> None:
            self.assertIs(client_runner.LocalViewer, play.BrowserCompatibleViewer)

        with mock.patch.object(play, "run_agent", side_effect=verify_adapter):
            play._run_agent_with_browser_compatible_viewer(
                play.setup_match, play.on_turn, play.on_match_end, {}
            )

        self.assertIs(client_runner.LocalViewer, original_viewer_class)
