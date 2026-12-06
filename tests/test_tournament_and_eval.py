"""Tests for tournament structures, clocks, HUD, rake, PokerBench, and Slumbot."""

from __future__ import annotations

import pytest

from llm_holdem_34j.bots import AllInManiacBot, EquityGTOBot, NitBot
from llm_holdem_34j.engine import Action, HoldemHand
from llm_holdem_34j.pokerbench import convert_pokerbench_row
from llm_holdem_34j.slumbot import action_to_slumbot, slumbot_action_to_prompt
from llm_holdem_34j.tournament import (
    TOURNAMENT_STRUCTURES,
    SessionHUD,
    TournamentClock,
)


def test_tournament_structures_exact_schedules() -> None:
    """Both requested tournament schedules match exact blind levels and durations."""
    turbo = TOURNAMENT_STRUCTURES["turbo_4k_5m"]
    assert turbo.initial_stack_chips == 4_000
    assert turbo.level_duration_sec == 300
    assert turbo.blind_schedule == (
        200,
        400,
        600,
        1_000,
        2_000,
        3_000,
        5_000,
        7_000,
        10_000,
        13_000,
        16_000,
        40_000,
    )

    deep = TOURNAMENT_STRUCTURES["deep_30k_3m"]
    assert deep.initial_stack_chips == 30_000
    assert deep.level_duration_sec == 180
    assert deep.blind_schedule == (
        200,
        280,
        400,
        560,
        780,
        1_100,
        1_640,
        2_500,
        3_800,
        5_700,
        8_600,
        13_000,
        19_600,
        29_500,
        44_300,
        60_000,
    )


@pytest.mark.parametrize("pace", [0.5, 1.0, 2.0])
def test_tournament_clock_timing_and_level_up(pace: float) -> None:
    """TournamentClock applies 15s/2s/4s/10s scaled by pace and advances blind levels."""
    turbo = TOURNAMENT_STRUCTURES["turbo_4k_5m"]
    clock = TournamentClock(structure=turbo, pace=pace)
    assert clock.current_bb == 200
    assert clock.elapsed_sec == pytest.approx(0.0)

    # New hand: 15s * pace
    clock.on_new_hand()
    assert clock.elapsed_sec == pytest.approx(15.0 * pace)
    # Preflop fold/bet: 2s * pace
    before = clock.elapsed_sec
    clock.on_action(0, "f")
    assert clock.elapsed_sec - before == pytest.approx(2.0 * pace)
    before = clock.elapsed_sec
    clock.on_action(0, "b")
    assert clock.elapsed_sec - before == pytest.approx(2.0 * pace)
    # Preflop call/reraise: 4s * pace
    before = clock.elapsed_sec
    clock.on_action(0, "c")
    assert clock.elapsed_sec - before == pytest.approx(4.0 * pace)
    before = clock.elapsed_sec
    clock.on_action(0, "r", is_reraise=True)
    assert clock.elapsed_sec - before == pytest.approx(4.0 * pace)
    # Postflop any action: 10s * pace
    before = clock.elapsed_sec
    clock.on_action(1, "c")
    assert clock.elapsed_sec - before == pytest.approx(10.0 * pace)

    # Advance past 300s to reach level 2 (BB=400)
    clock.elapsed_sec = 305.0
    assert clock.level == 2
    assert clock.current_bb == 400
    assert "tourn:L2" in clock.prompt_tag()


def test_session_hud_and_prompt_injection() -> None:
    """SessionHUD tracks opponent stats and injects opp: tag into HoldemHand prompt."""
    hud = SessionHUD()
    for hand_id in range(5):
        hud.record("maniac", hand_id, 0, "a")
        hud.record("hero", hand_id, 0, "f")

    maniac_stats = hud.get("maniac")
    assert maniac_stats.hands == 5
    assert maniac_stats.shove_pct == 100
    assert "a100" in maniac_stats.to_compact("BTN")

    hand = HoldemHand(
        starting_stacks_bb=(50.0, 50.0),
        rake_pct=0.05,
        rake_cap_bb=3.0,
        tournament_tag="tourn:L1,next=300s,bb=200",
        seat_hud={0: hud.get("hero"), 1: maniac_stats},
    )
    prompt = hand.format_prompt(0)
    assert "rake:5%" in prompt
    assert "tourn:L1" in prompt
    assert "opp:" in prompt


def test_rake_no_flop_no_drop_and_postflop_deduction() -> None:
    """No rake is taken preflop, while postflop pots deduct up to rake_pct/cap."""
    h_pre = HoldemHand(starting_stacks_bb=(50.0, 50.0), rake_pct=0.05, rake_cap_bb=3.0)
    h_pre.apply(Action("f"))
    assert h_pre.is_over
    assert sum(h_pre.payoffs_bb()) == pytest.approx(0.0)

    h_post = HoldemHand(starting_stacks_bb=(50.0, 50.0), rake_pct=0.05, rake_cap_bb=3.0)
    h_post.apply(Action("r", 10.0))
    h_post.apply(Action("c"))
    while not h_post.is_over:
        h_post.apply(Action("x"))
    assert sum(h_post.payoffs_bb()) < -0.5


def test_maniac_and_nit_bots_and_six_player_hand() -> None:
    """AllInManiacBot shoves, NitBot plays tight, and 6-max hands complete cleanly."""
    maniac = AllInManiacBot(seed=1)
    nit = NitBot(seed=2)
    gto = EquityGTOBot(mc_samples=16, seed=3)

    h = HoldemHand(starting_stacks_bb=(100.0,) * 6)
    assert len(h.positions) == 6
    assert set(h.positions) == {"UTG", "HJ", "CO", "BTN", "SB", "BB"}

    bots = [maniac, nit, gto, nit, gto, maniac]
    while not h.is_over:
        actor = h.actor_index
        act = bots[actor].act(h)
        h.apply(act)
    assert h.is_over
    assert sum(h.payoffs_bb()) == pytest.approx(0.0)


def test_convert_pokerbench_row() -> None:
    """PokerBench 6-max solver row converts into a valid SpinGPT DecisionRecord."""
    row = {
        "instruction": (
            "You are a specialist in playing 6-handed No Limit Texas Holdem. "
            "Your position is BTN, and your holding is [King of Spades and Queen of Spades]. "
            "Before the flop, UTG fold, HJ fold, CO raise 2.5 chips. "
            "Now it is your turn to make a move."
        ),
        "output": "raise 8",
    }
    rec = convert_pokerbench_row(row)
    assert rec is not None
    assert rec.player_count == 6
    assert rec.completion == "r8"
    assert "KsQs" in rec.prompt
    assert "pos:H=BTN" in rec.prompt


def test_slumbot_conversion_helpers() -> None:
    """Slumbot action strings convert to prompts and back with deep-stack cap."""
    prompt, street_idx, pot_chips, to_call, last_bet = slumbot_action_to_prompt(
        action_str="b200",
        client_pos=0,
        hole_cards=["As", "Kh"],
        board=[],
    )
    assert street_idx == 0
    assert "AsKh" in prompt
    assert pot_chips == 300
    assert to_call == 100
    assert last_bet == 200

    assert (
        action_to_slumbot(Action("f"), pot_chips=300, to_call_chips=100, last_bet_chips=200) == "f"
    )
    assert (
        action_to_slumbot(Action("c"), pot_chips=300, to_call_chips=100, last_bet_chips=200) == "c"
    )
    capped = action_to_slumbot(
        Action("a"),
        pot_chips=300,
        to_call_chips=100,
        last_bet_chips=200,
        deep_stack_cap=True,
    )
    assert capped.startswith("b")
    assert int(capped[1:]) < 20_000


def test_duplicate_deal_and_p_value() -> None:
    """Duplicate deals produce identical hole cards across paired seats and valid p-values."""
    from llm_holdem_34j.bots import CallingStationBot, RandomBot
    from llm_holdem_34j.metrics import evaluate_match

    h1 = HoldemHand(starting_stacks_bb=(50.0, 50.0), deck_seed=777)
    h2 = HoldemHand(starting_stacks_bb=(50.0, 50.0), deck_seed=777)
    assert h1.hole_cards(0) == h2.hole_cards(0)
    assert h1.hole_cards(1) == h2.hole_cards(1)

    res = evaluate_match(
        hero=CallingStationBot(seed=1),
        opponents=[RandomBot(seed=2)],
        num_hands=20,
        starting_stack_bb=50.0,
        duplicate=True,
        show_progress=False,
    )
    assert res.duplicate is True
    assert res.num_hands == 20
    assert 0.0 <= res.p_value <= 1.0
    assert "dup" in res.format_summary()
