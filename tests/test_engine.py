"""Tests for HoldemHand engine, SpinGPT encoding, action parsing, and bots."""

from __future__ import annotations

import pytest

from llm_holdem_34j.bots import CallingStationBot, EquityGTOBot, LooseAggressiveBot, RandomBot
from llm_holdem_34j.engine import (
    Action,
    HoldemHand,
    LegalActionInfo,
    parse_action,
    position_names,
    sanitize_action,
)


def test_parse_action_roundtrip() -> None:
    """Compact SpinGPT actions parse and format cleanly."""
    for token in ("f", "x", "c", "a", "b1.5", "b2", "r6.5"):
        act = parse_action(token)
        assert act is not None
        assert act.to_str() == token

    # Strips reasoning tags if emitted
    assert parse_action("<think>good hand</think> r2.5") == Action("r", 2.5)
    assert parse_action("invalid") is None
    assert parse_action("b") is None
    assert parse_action("r0") is None


def test_sanitize_action_fallbacks() -> None:
    """Illegal actions map to closest legal semantic equivalents."""
    facing_bet = LegalActionInfo(
        can_fold=True,
        can_check=False,
        can_call=True,
        call_amount_bb=1.0,
        can_bet=False,
        can_raise=True,
        min_bet_or_raise_bb=2.0,
        max_bet_or_raise_bb=25.0,
        pot_bb=3.0,
        hero_stack_bb=24.0,
        hero_bet_bb=1.0,
    )
    assert sanitize_action(Action("c"), facing_bet) == (Action("c"), True)
    assert sanitize_action(Action("x"), facing_bet) == (Action("c"), False)
    assert sanitize_action(Action("b", 4.0), facing_bet) == (Action("r", 4.0), False)
    assert sanitize_action(Action("r", 30.0), facing_bet) == (Action("a"), False)
    assert sanitize_action(None, facing_bet) == (Action("f"), False)

    no_bet = LegalActionInfo(
        can_fold=False,
        can_check=True,
        can_call=False,
        call_amount_bb=0.0,
        can_bet=True,
        can_raise=False,
        min_bet_or_raise_bb=1.0,
        max_bet_or_raise_bb=20.0,
        pot_bb=4.0,
        hero_stack_bb=20.0,
        hero_bet_bb=0.0,
    )
    assert sanitize_action(Action("c"), no_bet) == (Action("x"), False)
    assert sanitize_action(Action("r", 3.0), no_bet) == (Action("b", 3.0), False)
    assert sanitize_action(Action("f"), no_bet) == (Action("x"), False)


@pytest.mark.parametrize("stacks", [(25.0, 25.0), (25.0, 25.0, 25.0)])
def test_holdem_hand_plays_to_completion_and_zero_sum(stacks: tuple[float, ...]) -> None:
    """Simulated 2p and 3p hands finish cleanly with zero-sum payoffs."""
    hand = HoldemHand(starting_stacks_bb=stacks)
    bot = RandomBot(seed=7)
    prompt = hand.format_prompt()
    assert prompt.startswith("pos:H=BTN stacks:H=")
    assert prompt.endswith(" H:")

    while not hand.is_over:
        action = bot.act(hand)
        _, was_legal = hand.apply(action)
        assert was_legal

    payoffs = hand.payoffs_bb()
    assert len(payoffs) == len(stacks)
    assert abs(sum(payoffs)) < 1e-6


def test_position_names_validation() -> None:
    """Position names cover 2-6 players and reject unsupported counts."""
    assert position_names(2) == ("BB", "BTN")
    assert position_names(3) == ("SB", "BB", "BTN")
    with pytest.raises(ValueError, match="Unsupported player_count"):
        position_names(9)


def test_equity_gto_bot_evaluates_actions() -> None:
    """EquityGTOBot returns finite EVs for all legal candidate actions."""
    hand = HoldemHand(starting_stacks_bb=(25.0, 25.0, 25.0))
    bot = EquityGTOBot(mc_samples=16, temperature=0.0, seed=1)
    evs = bot.evaluate_actions(hand)
    assert "f" in evs
    assert "c" in evs
    assert "a" in evs
    act = bot.act(hand)
    _, was_legal = hand.apply(act)
    assert was_legal


def test_baseline_bots_play_legally() -> None:
    """CallingStationBot and LooseAggressiveBot play valid actions."""
    hand = HoldemHand(starting_stacks_bb=(20.0, 20.0))
    bots = [CallingStationBot(seed=1), LooseAggressiveBot(seed=2)]
    while not hand.is_over:
        act = bots[hand.actor_index].act(hand)
        _, was_legal = hand.apply(act)
        assert was_legal
