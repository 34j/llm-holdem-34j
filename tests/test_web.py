"""Tests for the cross-platform PWA web frontend and HTTP API."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from llm_holdem_34j.web import GameSession, make_handler


def test_game_session_flow_2p_and_3p() -> None:
    """GameSession plays complete 2p and 3p hands and tracks stats."""
    sess = GameSession(opponent_spec="calling_station", player_count=2, seed=1)
    st = sess.state_dict()
    assert st["player_count"] == 2
    assert len(st["players"]) == 2

    while not st["is_over"]:
        act = "x" if st["legal"]["can_check"] else "f"
        st = sess.submit_action(act)
    assert st["completed_hands"] == 1

    st3 = sess.configure(player_count=3, opponent="random", reset_stats=True)
    assert st3["player_count"] == 3
    assert len(st3["players"]) == 3


def test_web_http_endpoints() -> None:
    """HTTP server serves HTML, PWA manifest, and JSON game endpoints."""
    sess = GameSession(opponent_spec="random", player_count=2, seed=2)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(sess))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:  # noqa: S310
            html = resp.read().decode("utf-8")
            assert "LLM Hold 'em 34j" in html
        with urllib.request.urlopen(f"{base}/manifest.json") as resp:  # noqa: S310
            manifest = json.loads(resp.read().decode("utf-8"))
            assert manifest["display"] == "standalone"
        with urllib.request.urlopen(f"{base}/api/state") as resp:  # noqa: S310
            st = json.loads(resp.read().decode("utf-8"))
            assert st["hand_number"] == 1

        req = urllib.request.Request(  # noqa: S310
            f"{base}/api/new-hand",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            st2 = json.loads(resp.read().decode("utf-8"))
            assert st2["hand_number"] == 2
    finally:
        server.shutdown()
        server.server_close()
