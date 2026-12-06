"""Tests for the cross-platform PWA web frontend and HTTP API."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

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

    st6 = sess.configure(
        player_count=6,
        opponent="allin_maniac",
        rake_pct=0.05,
        tournament_id="turbo_4k_5m",
        pace=2.0,
        reset_stats=True,
    )
    assert st6["player_count"] == 6
    assert len(st6["players"]) == 6
    assert st6["rake_pct"] == pytest.approx(0.05)
    assert st6["tournament"] is not None
    assert st6["tournament"]["id"] == "turbo_4k_5m"
    assert st6["tournament"]["pace"] == pytest.approx(2.0)
    assert isinstance(st6["recent_actions"], list)
    assert len(st6["table_slots"]) == 6
    assert all(slot["occupied"] for slot in st6["table_slots"])


def test_fixed_seats_moving_dealer_empty_slots_and_persistent_cash() -> None:
    """Seats stay fixed in 6-seat hexagon, D rotates, <6p shows empty seats, cash persists."""
    from llm_holdem_34j.web import INDEX_HTML

    assert "1/3 Pot" not in INDEX_HTML
    assert "felt-stadium" in INDEX_HTML

    sess = GameSession(
        opponent_spec="calling_station", player_count=3, starting_stack_bb=50.0, seed=7
    )
    st1 = sess.state_dict()
    assert len(st1["table_slots"]) == 6
    assert sum(1 for s in st1["table_slots"] if s["occupied"]) == 3
    assert sum(1 for s in st1["table_slots"] if not s["occupied"]) == 3
    # Hero is always fixed at bottom center (slot 0)
    hero1 = next(p for p in st1["players"] if p["is_hero"])
    assert hero1["table_slot"] == 0
    d1 = st1["dealer_slot"]

    # Fold or check to finish hand 1
    while not st1["is_over"]:
        st1 = sess.submit_action("f" if st1["legal"]["can_fold"] else "x")
    payoff1 = next(p for p in st1["players"] if p["is_hero"])["payoff_bb"]

    # Deal hand 2: hero stays at slot 0, dealer_slot rotates, and hero cash preserves payoff
    st2 = sess.new_hand()
    hero2 = next(p for p in st2["players"] if p["is_hero"])
    assert hero2["table_slot"] == 0
    assert st2["dealer_slot"] != d1
    assert sess._cash_stacks_bb[0] == pytest.approx(50.0 + payoff1, abs=0.2)


def test_showdown_reveals_loser_hand_and_cheat_toggle() -> None:
    """Showdown reveals both winner and loser hole cards; cheat toggle reveals live hands."""
    sess = GameSession(opponent_spec="calling_station", player_count=2, seed=9)
    st = sess.state_dict()
    opp = next(p for p in st["players"] if not p["is_hero"])
    assert opp["cards"] == ["??", "??"]

    # Toggling cheat reveals opponent cards immediately without dealing a new hand
    hand_num_before = st["hand_number"]
    st_cheat = sess.configure(show_all_hands=True)
    assert st_cheat["hand_number"] == hand_num_before
    opp_cheat = next(p for p in st_cheat["players"] if not p["is_hero"])
    assert len(opp_cheat["cards"]) == 2
    assert "??" not in opp_cheat["cards"]

    # Turn cheat off and check/call down to showdown: both winner and loser cards are revealed
    st = sess.configure(show_all_hands=False)
    while not st["is_over"]:
        act = "c" if st["legal"]["can_call"] else "x"
        st = sess.submit_action(act)
    for player in st["players"]:
        assert len(player["cards"]) == 2
        assert "??" not in player["cards"]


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
