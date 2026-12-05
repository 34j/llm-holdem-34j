"""Poker bots including baseline archetypes and an Equity/EV teacher bot."""

from __future__ import annotations

import math
import random
from typing import Protocol

from pokerkit import Card, Deck, StandardHighHand, calculate_hand_strength

from llm_holdem_34j.engine import Action, HoldemHand, LegalActionInfo

_RANK_VALUE: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}


class Bot(Protocol):
    """Protocol for any Texas Hold'em decision-making agent."""

    name: str

    def act(self, hand: HoldemHand) -> Action:
        """Choose an action at the current decision point."""
        ...


def preflop_chen_strength(cards: list[Card]) -> float:
    """Compute a normalized [0.15, 0.95] preflop hand strength from Chen formula."""
    r1 = _RANK_VALUE[str(cards[0].rank)]
    r2 = _RANK_VALUE[str(cards[1].rank)]
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    suited = cards[0].suit == cards[1].suit
    pair = hi == lo

    base_map = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}
    score = base_map.get(hi, hi / 2.0)
    if pair:
        score = max(5.0, score * 2.0)
    if suited:
        score += 2.0
    gap = hi - lo - 1
    if not pair:
        if gap == 1:
            score -= 1.0
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        elif gap >= 4:
            score -= 5.0
        if gap <= 1 and hi < 12:
            score += 1.0
    # Chen scores range roughly from -1 to 20 -> map smoothly to [0.22, 0.86]
    normalized = 0.22 + 0.64 * (1.0 / (1.0 + math.exp(-(score - 6.5) / 3.2)))
    return min(0.88, max(0.20, normalized))


def candidate_actions(legal: LegalActionInfo) -> list[Action]:
    """Build a compact set of strategically meaningful legal candidate actions."""
    actions: list[Action] = []
    if legal.can_fold:
        actions.append(Action("f"))
    if legal.can_check:
        actions.append(Action("x"))
    if legal.can_call:
        actions.append(Action("c"))

    if (
        legal.can_bet
        and legal.min_bet_or_raise_bb is not None
        and legal.max_bet_or_raise_bb is not None
    ):
        lo, hi = legal.min_bet_or_raise_bb, legal.max_bet_or_raise_bb
        pot = max(1.0, legal.pot_bb)
        sizes = {round(min(max(pot * frac, lo), hi), 1) for frac in (0.33, 0.5, 0.75, 1.0)}
        actions.extend(Action("b", s) for s in sorted(sizes) if s < hi - 0.1)
        actions.append(Action("a"))
    elif (
        legal.can_raise
        and legal.min_bet_or_raise_bb is not None
        and legal.max_bet_or_raise_bb is not None
    ):
        lo, hi = legal.min_bet_or_raise_bb, legal.max_bet_or_raise_bb
        pot = max(1.5, legal.pot_bb)
        current_to_call = legal.hero_bet_bb + legal.call_amount_bb
        raw_sizes = [
            lo,
            current_to_call * 2.5,
            current_to_call + pot * 0.75,
        ]
        sizes = {round(min(max(s, lo), hi), 1) for s in raw_sizes}
        actions.extend(Action("r", s) for s in sorted(sizes) if s < hi - 0.1)
        actions.append(Action("a"))

    return actions


class RandomBot:
    """Uniform random legal-action baseline."""

    def __init__(self, seed: int | None = None, name: str = "random") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def act(self, hand: HoldemHand) -> Action:
        """Choose a uniform random legal candidate action."""
        return self._rng.choice(candidate_actions(hand.legal_info()))


class CallingStationBot:
    """Passive player that almost never folds and rarely raises."""

    def __init__(self, seed: int | None = None, name: str = "calling_station") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def act(self, hand: HoldemHand) -> Action:
        """Check or call almost always, betting occasionally."""
        legal = hand.legal_info()
        if legal.can_check:
            if (
                legal.can_bet
                and self._rng.random() < 0.15
                and legal.min_bet_or_raise_bb is not None
            ):
                return Action("b", round(legal.min_bet_or_raise_bb, 1))
            return Action("x")
        if legal.can_call:
            return Action("c")
        return Action("f")


class LooseAggressiveBot:
    """Aggressive maniac baseline that bets and raises frequently."""

    def __init__(self, seed: int | None = None, name: str = "lag") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def act(self, hand: HoldemHand) -> Action:
        """Bet and raise aggressively on most spots."""
        legal = hand.legal_info()
        r = self._rng.random()
        if (
            legal.can_bet
            and r < 0.65
            and legal.min_bet_or_raise_bb is not None
            and legal.max_bet_or_raise_bb is not None
        ):
            amt = round(
                min(max(legal.pot_bb * 0.75, legal.min_bet_or_raise_bb), legal.max_bet_or_raise_bb),
                1,
            )
            return Action("a") if amt >= legal.max_bet_or_raise_bb - 0.1 else Action("b", amt)
        if (
            legal.can_raise
            and r < 0.45
            and legal.min_bet_or_raise_bb is not None
            and legal.max_bet_or_raise_bb is not None
        ):
            amt = round(
                min(
                    max(legal.min_bet_or_raise_bb * 1.5, legal.min_bet_or_raise_bb),
                    legal.max_bet_or_raise_bb,
                ),
                1,
            )
            return Action("a") if amt >= legal.max_bet_or_raise_bb - 0.1 else Action("r", amt)
        if legal.can_check:
            return Action("x")
        if legal.can_call and r < 0.85:
            return Action("c")
        return Action("f")


class AllInManiacBot:
    """Extreme maniac that shoves all-in on almost every decision (tests HUD adaptation)."""

    def __init__(self, seed: int | None = None, name: str = "allin_maniac") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def act(self, hand: HoldemHand) -> Action:
        """Shove all-in whenever legal, otherwise call."""
        legal = hand.legal_info()
        if (legal.can_bet or legal.can_raise) and self._rng.random() < 0.90:
            return Action("a")
        if legal.can_call:
            return Action("c")
        return Action("x") if legal.can_check else Action("f")


class NitBot:
    """Ultra-tight player that only continues with premium hands."""

    def __init__(self, seed: int | None = None, name: str = "nit") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def act(self, hand: HoldemHand) -> Action:
        """Fold marginal spots and only raise/call with very strong hands."""
        legal = hand.legal_info()
        strength = preflop_chen_strength(hand.hole_cards(hand.actor_index))
        if legal.can_check:
            if strength >= 0.72 and legal.can_bet and legal.min_bet_or_raise_bb is not None:
                return Action("b", round(max(legal.min_bet_or_raise_bb, legal.pot_bb * 0.5), 1))
            return Action("x")
        if strength >= 0.76 and legal.can_raise and legal.min_bet_or_raise_bb is not None:
            return Action("r", round(legal.min_bet_or_raise_bb * 1.2, 1))
        if strength >= 0.66 and legal.can_call:
            return Action("c")
        return Action("f")


class EquityGTOBot:
    """Monte-Carlo equity + pot-odds + position/stack-depth EV teacher bot.

    Computes an estimated EV (in BB) for every candidate legal action, which
    serves both as an SFT expert policy and as a verifiable reward oracle for
    GRPO reinforcement learning.
    """

    def __init__(
        self,
        mc_samples: int = 40,
        temperature: float = 0.15,
        seed: int | None = None,
        name: str = "equity_gto",
    ) -> None:
        self.name = name
        self.mc_samples = mc_samples
        self.temperature = temperature
        self._rng = random.Random(seed)

    def estimate_equity(self, hand: HoldemHand, hero_idx: int) -> float:
        """Estimate hero's win/tie equity against active opponents."""
        hole = hand.hole_cards(hero_idx)
        board = hand.board_cards
        active_opponents = sum(1 for i, s in enumerate(hand.state.statuses) if s and i != hero_idx)
        active_players = max(2, active_opponents + 1)

        if not board:
            eq = preflop_chen_strength(hole)
            # Multiway equity discount preflop
            if active_players > 2:
                eq **= 1.0 + 0.28 * (active_players - 2)
            return min(0.92, max(0.10, eq))

        return float(
            calculate_hand_strength(
                active_players,
                [tuple(hole)],
                board,
                2,
                5,
                Deck.STANDARD,
                (StandardHighHand,),
                sample_count=self.mc_samples,
            )
        )

    def evaluate_actions(self, hand: HoldemHand) -> dict[str, float]:
        """Estimate EV (in BB, relative to folding = 0.0) for each candidate action."""
        hero = hand.actor_index
        legal = hand.legal_info()
        cands = candidate_actions(legal)
        eq = self.estimate_equity(hand, hero)

        pot = max(0.5, legal.pot_bb)
        pos = hand.positions[hero]
        in_position = pos in {"BTN", "CO"}
        pos_bonus = 0.03 if in_position else -0.015

        # Adjust effective equity using rolling opponent HUD stats (if available)
        # Against an always-all-in maniac, their range is wide (~random), so hero's equity holds up.
        # Against a nit, their aggressive range is very tight, so hero needs stronger hands.
        hud_shove_max = 0
        hud_vpip_avg = 0.0
        hud_count = 0
        for idx, stats in hand.seat_hud.items():
            if idx != hero and hand.state.statuses[idx] and stats.hands >= 3:
                hud_shove_max = max(hud_shove_max, stats.shove_pct)
                hud_vpip_avg += stats.vpip_pct
                hud_count += 1
        maniac_factor = max(0.0, (hud_shove_max - 25) / 75.0) if hud_count else 0.0
        nit_factor = max(0.0, (22.0 - hud_vpip_avg / hud_count) / 22.0) if hud_count else 0.0

        # Effective rake multiplier reduces pot won on postflop showdowns
        rake_keep = 1.0 - min(0.15, hand.rake_pct) if hand.street_index > 0 else 1.0
        eff_pot = pot * rake_keep

        # Tournament urgency: when blinds are high relative to stack, tighten/push appropriately
        tourn_short = bool(hand.tournament_tag) and legal.hero_stack_bb <= 12.0
        eff_eq = min(0.98, max(0.02, eq + pos_bonus))
        street = hand.street_index

        evs: dict[str, float] = {}
        for act in cands:
            key = act.to_str()
            if act.kind == "f":
                evs[key] = 0.0
            elif act.kind == "x":
                realization = 0.96 if in_position else 0.88
                evs[key] = round(eff_eq * realization * eff_pot, 3)
            elif act.kind == "c":
                call_amt = legal.call_amount_bb
                # Facing a maniac shove, range narrowing is near zero; facing a nit, it is severe
                base_pressure = min(0.14, 0.06 * (call_amt / max(1.0, pot)))
                facing_pressure = base_pressure * (1.0 - 0.85 * maniac_factor) + 0.12 * nit_factor
                adj_eq = max(0.03, eff_eq - facing_pressure)
                ev = adj_eq * (eff_pot + call_amt * rake_keep) - call_amt
                evs[key] = round(ev, 3)
            elif act.kind in {"b", "r", "a"}:
                if act.kind == "a":
                    added = legal.hero_stack_bb
                else:
                    added = max(0.1, (act.amount_bb or 1.0) - legal.hero_bet_bb)
                rel_size = added / max(1.0, pot)
                prior_raises = sum(
                    1
                    for rec in hand.history
                    if rec.street_idx == street and rec.action.kind in {"b", "r", "a"}
                )
                fold_scale = 0.55**prior_raises
                # Nits fold more; maniacs fold less
                hud_fold_mult = (1.0 + 0.35 * nit_factor) * (1.0 - 0.55 * maniac_factor)
                fold_eq = min(
                    0.55, (0.04 + 0.18 * math.log1p(rel_size)) * fold_scale * hud_fold_mult
                )
                if (
                    street == 0
                    and (legal.hero_stack_bb <= 10.0 or tourn_short)
                    and act.kind == "a"
                    and prior_raises == 0
                ):
                    fold_eq = min(0.58, fold_eq + 0.12)
                range_penalty = min(
                    0.24,
                    (0.08 + 0.06 * prior_raises + 0.05 * math.log1p(rel_size))
                    * (1.0 - 0.65 * maniac_factor)
                    + 0.08 * nit_factor,
                )
                called_eq = max(0.04, eff_eq - range_penalty)
                overbet_penalty = 0.0
                if rel_size > 1.8 and eff_eq < 0.72 and legal.hero_stack_bb > 14.0:
                    overbet_penalty = 0.25 * (rel_size - 1.8) * pot
                ev = (
                    fold_eq * pot
                    + (1.0 - fold_eq) * (called_eq * (eff_pot + 2.0 * added * rake_keep) - added)
                    - overbet_penalty
                )
                evs[key] = round(ev, 3)

        return evs

    def act(self, hand: HoldemHand) -> Action:
        """Select an action using softmax over estimated action EVs."""
        evs = self.evaluate_actions(hand)
        keys = list(evs.keys())
        if self.temperature <= 1e-6 or len(keys) == 1:
            best_key = max(keys, key=lambda k: evs[k])
        else:
            max_ev = max(evs.values())
            pot = max(1.0, hand.legal_info().pot_bb)
            scale = max(0.15, self.temperature * pot)
            weights = [math.exp((evs[k] - max_ev) / scale) for k in keys]
            best_key = self._rng.choices(keys, weights=weights, k=1)[0]

        from llm_holdem_34j.engine import parse_action

        parsed = parse_action(best_key)
        return parsed if parsed is not None else Action("x")
