"""No-Limit Texas Hold'em engine wrapper around PokerKit with SpinGPT encoding."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from pokerkit import Automation, Card, NoLimitTexasHoldem, State

if TYPE_CHECKING:
    from llm_holdem_34j.tournament import OpponentStats

ActionKind = Literal["f", "x", "c", "b", "r", "a"]

CHIPS_PER_BB: int = 10
STREET_NAMES: tuple[str, ...] = ("pre", "flop", "turn", "river")

_AUTOMATIONS: tuple[Automation, ...] = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_DEALING,
    Automation.BOARD_DEALING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)

_ACTION_RE = re.compile(
    r"^\s*(?P<kind>f|x|c|a|b|r)(?P<amount>\d+(?:\.\d+)?)?\b",
    re.IGNORECASE,
)


def chips_to_bb(chips: int) -> float:
    """Convert internal tenth-of-BB chips to big blinds."""
    return chips / CHIPS_PER_BB


def bb_to_chips(bb: float) -> int:
    """Convert big blinds to internal tenth-of-BB integer chips."""
    return max(0, round(bb * CHIPS_PER_BB))


def format_bb(bb: float) -> str:
    """Format a big-blind amount compactly (e.g. 2, 1.5, 25.0)."""
    rounded = round(bb, 1)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.1f}"


def card_to_str(card: Card) -> str:
    """Format a PokerKit Card as two characters like 'Ts' or 'Ah'."""
    return f"{card.rank}{card.suit}"


def position_names(player_count: int) -> tuple[str, ...]:
    """Return position labels indexed by PokerKit player index."""
    if player_count == 2:
        # In PokerKit 2p: index 0 is BB, index 1 is BTN/SB (acts first preflop).
        return ("BB", "BTN")
    if player_count == 3:
        # In PokerKit 3p: index 0 is SB, index 1 is BB, index 2 is BTN.
        return ("SB", "BB", "BTN")
    if player_count == 4:
        return ("SB", "BB", "CO", "BTN")
    if player_count == 5:
        return ("SB", "BB", "UTG", "CO", "BTN")
    if player_count == 6:
        return ("SB", "BB", "UTG", "HJ", "CO", "BTN")
    msg = f"Unsupported player_count={player_count}; expected 2..6."
    raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Action:
    """Compact SpinGPT poker action."""

    kind: ActionKind
    amount_bb: float | None = None

    def to_str(self) -> str:
        """Render action in compact SpinGPT vocabulary."""
        if self.kind in {"b", "r"} and self.amount_bb is not None:
            return f"{self.kind}{format_bb(self.amount_bb)}"
        return self.kind


def parse_action(text: str) -> Action | None:
    """Parse a SpinGPT compact action string (e.g., 'f', 'x', 'c', 'a', 'b1.5', 'r6.5')."""
    # Strip optional thinking tags or whitespace if a reasoning model emits them
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", maxsplit=1)[-1].strip()
    match = _ACTION_RE.match(cleaned)
    if not match:
        return None
    kind = match.group("kind").lower()
    raw_amt = match.group("amount")
    if kind in {"b", "r"}:
        if raw_amt is None:
            return None
        amount = float(raw_amt)
        if amount <= 0:
            return None
        return Action(kind=cast("ActionKind", kind), amount_bb=round(amount, 1))
    return Action(kind=cast("ActionKind", kind), amount_bb=None)


@dataclass(frozen=True, slots=True)
class LegalActionInfo:
    """Summary of legal moves at the current decision point."""

    can_fold: bool
    can_check: bool
    can_call: bool
    call_amount_bb: float
    can_bet: bool
    can_raise: bool
    min_bet_or_raise_bb: float | None
    max_bet_or_raise_bb: float | None
    pot_bb: float
    hero_stack_bb: float
    hero_bet_bb: float

    @property
    def all_in_amount_bb(self) -> float:
        """Total street commitment if hero shoves all-in."""
        return round(self.hero_stack_bb + self.hero_bet_bb, 1)

    def legal_kinds(self) -> set[ActionKind]:
        """Return the set of legal action kinds."""
        kinds: set[ActionKind] = set()
        if self.can_fold:
            kinds.add("f")
        if self.can_check:
            kinds.add("x")
        if self.can_call:
            kinds.add("c")
        if self.can_bet:
            kinds.add("b")
            kinds.add("a")
        if self.can_raise:
            kinds.add("r")
            kinds.add("a")
        return kinds


def sanitize_action(
    action: Action | None,
    legal: LegalActionInfo,
) -> tuple[Action, bool]:
    """Map any predicted action to its closest legal move.

    Returns ``(legal_action, was_strictly_legal)``.
    Follows SpinGPT Section 4.2 semantic fallback rules.
    """
    if action is None:
        fallback = Action("x") if legal.can_check else Action("f")
        return fallback, False

    kind = action.kind

    # Exact legality check first
    if kind == "f" and legal.can_fold:
        return Action("f"), True
    if kind == "x" and legal.can_check:
        return Action("x"), True
    if kind == "c" and legal.can_call:
        return Action("c"), True
    if kind == "a" and (legal.can_bet or legal.can_raise):
        return Action("a"), True
    if kind == "b" and legal.can_bet and action.amount_bb is not None:
        lo = legal.min_bet_or_raise_bb or 1.0
        hi = legal.max_bet_or_raise_bb or lo
        if lo - 1e-6 <= action.amount_bb <= hi + 1e-6:
            return Action("b", round(min(max(action.amount_bb, lo), hi), 1)), True
        if action.amount_bb >= hi:
            return Action("a"), False
        return Action("b", round(lo, 1)), False
    if kind == "r" and legal.can_raise and action.amount_bb is not None:
        lo = legal.min_bet_or_raise_bb or 2.0
        hi = legal.max_bet_or_raise_bb or lo
        if lo - 1e-6 <= action.amount_bb <= hi + 1e-6:
            return Action("r", round(min(max(action.amount_bb, lo), hi), 1)), True
        if action.amount_bb >= hi:
            return Action("a"), False
        return Action("r", round(lo, 1)), False

    # Semantic closest-legal fallbacks (SpinGPT Section 4.2)
    if kind == "r" and legal.can_bet:
        lo = legal.min_bet_or_raise_bb or 1.0
        hi = legal.max_bet_or_raise_bb or lo
        amt = action.amount_bb if action.amount_bb is not None else lo
        if amt >= hi:
            return Action("a"), False
        return Action("b", round(min(max(amt, lo), hi), 1)), False
    if kind == "b" and legal.can_raise:
        lo = legal.min_bet_or_raise_bb or 2.0
        hi = legal.max_bet_or_raise_bb or lo
        amt = action.amount_bb if action.amount_bb is not None else lo
        if amt >= hi:
            return Action("a"), False
        return Action("r", round(min(max(amt, lo), hi), 1)), False
    if kind == "c" and legal.can_check:
        return Action("x"), False
    if kind == "x" and legal.can_call:
        return Action("c"), False
    if kind == "f" and legal.can_check:
        return Action("x"), False
    if kind in {"a", "b", "r"} and legal.can_call:
        return Action("c"), False
    if legal.can_check:
        return Action("x"), False
    if legal.can_call:
        return Action("c"), False
    return Action("f"), False


@dataclass(slots=True)
class _RecordedAction:
    street_idx: int
    player_idx: int
    action: Action


class HoldemHand:
    """Single No-Limit Texas Hold'em hand backed by PokerKit with SpinGPT prompts."""

    def __init__(
        self,
        starting_stacks_bb: tuple[float, ...] = (25.0, 25.0, 25.0),
        ante_bb: float = 0.0,
        rake_pct: float = 0.0,
        rake_cap_bb: float = 3.0,
        tournament_tag: str = "",
        seat_hud: dict[int, OpponentStats] | None = None,
        deck_seed: int | None = None,
    ) -> None:
        self.player_count = len(starting_stacks_bb)
        self.positions = position_names(self.player_count)
        self.starting_stacks_bb = tuple(round(s, 1) for s in starting_stacks_bb)
        self.rake_pct = max(0.0, float(rake_pct))
        self.rake_cap_bb = max(0.0, float(rake_cap_bb))
        self.tournament_tag = tournament_tag
        self.seat_hud: dict[int, OpponentStats] = seat_hud or {}
        starting_chips = tuple(max(CHIPS_PER_BB, bb_to_chips(s)) for s in starting_stacks_bb)
        ante_chips = bb_to_chips(ante_bb)
        cap_chips = bb_to_chips(self.rake_cap_bb)

        def _rake_fn(amount: int, state: State) -> tuple[int, int]:
            # Standard no-flop-no-drop rake capped at rake_cap_bb
            if self.rake_pct <= 0.0 or not state.board_cards:
                return 0, amount
            raked = min(cap_chips, round(amount * self.rake_pct))
            return raked, amount - raked

        prev_rng = random.getstate() if deck_seed is not None else None
        if deck_seed is not None:
            random.seed(deck_seed)
        try:
            self.state: State = NoLimitTexasHoldem.create_state(
                _AUTOMATIONS,
                ante_trimming_status=True,
                raw_antes=ante_chips,
                raw_blinds_or_straddles=(CHIPS_PER_BB // 2, CHIPS_PER_BB),
                min_bet=CHIPS_PER_BB,
                raw_starting_stacks=starting_chips,
                player_count=self.player_count,
                rake=_rake_fn,
            )
        finally:
            if prev_rng is not None:
                random.setstate(prev_rng)
        # Preserve dealt hole cards before PokerKit mucks losing hands at showdown
        self._dealt_hole_cards: tuple[tuple[Card, ...], ...] = tuple(
            tuple(cards) for cards in self.state.hole_cards
        )
        self.history: list[_RecordedAction] = []

    @property
    def is_over(self) -> bool:
        """Whether the hand has reached a terminal state."""
        return not self.state.status or self.state.actor_index is None

    @property
    def actor_index(self) -> int:
        """Index of the player whose turn it is to act."""
        idx = self.state.actor_index
        if idx is None:
            msg = "Hand is already over; no actor_index."
            raise RuntimeError(msg)
        return idx

    @property
    def street_index(self) -> int:
        """Current street index (0=pre, 1=flop, 2=turn, 3=river)."""
        idx = self.state.street_index
        return 0 if idx is None else idx

    @property
    def board_cards(self) -> list[Card]:
        """Flat list of currently dealt community board cards."""
        return [card for group in self.state.board_cards for card in group]

    def hole_cards(self, player_idx: int) -> list[Card]:
        """Return dealt hole cards for the given player (preserved even after showdown muck)."""
        live = self.state.hole_cards[player_idx]
        return list(live) if live else list(self._dealt_hole_cards[player_idx])

    def legal_info(self) -> LegalActionInfo:
        """Return structured legal-action details for the current actor."""
        st = self.state
        actor = self.actor_index
        call_chips = st.checking_or_calling_amount or 0
        facing_bet = call_chips > 0
        can_complete = st.can_complete_bet_or_raise_to()
        min_amt = st.min_completion_betting_or_raising_to_amount
        max_amt = st.max_completion_betting_or_raising_to_amount
        return LegalActionInfo(
            can_fold=st.can_fold() and facing_bet,
            can_check=st.can_check_or_call() and not facing_bet,
            can_call=st.can_check_or_call() and facing_bet,
            call_amount_bb=chips_to_bb(call_chips),
            can_bet=can_complete and not facing_bet,
            can_raise=can_complete and facing_bet,
            min_bet_or_raise_bb=chips_to_bb(min_amt) if min_amt is not None else None,
            max_bet_or_raise_bb=chips_to_bb(max_amt) if max_amt is not None else None,
            pot_bb=chips_to_bb(st.total_pot_amount),
            hero_stack_bb=chips_to_bb(st.stacks[actor]),
            hero_bet_bb=chips_to_bb(st.bets[actor]),
        )

    def apply(self, action: Action) -> tuple[Action, bool]:
        """Apply an action (sanitized to legal move) to the PokerKit state."""
        actor = self.actor_index
        street = self.street_index
        legal = self.legal_info()
        safe_action, was_legal = sanitize_action(action, legal)

        if safe_action.kind == "f":
            self.state.fold()
        elif safe_action.kind in {"x", "c"}:
            self.state.check_or_call()
        elif safe_action.kind == "a":
            max_amt = self.state.max_completion_betting_or_raising_to_amount
            if max_amt is not None and self.state.can_complete_bet_or_raise_to(max_amt):
                self.state.complete_bet_or_raise_to(max_amt)
            else:
                self.state.check_or_call()
        elif safe_action.kind in {"b", "r"}:
            target_chips = bb_to_chips(safe_action.amount_bb or 0.0)
            lo = self.state.min_completion_betting_or_raising_to_amount or target_chips
            hi = self.state.max_completion_betting_or_raising_to_amount or target_chips
            clamped = min(max(target_chips, lo), hi)
            if clamped >= hi and self.state.stacks[actor] <= hi - self.state.bets[actor]:
                safe_action = Action("a")
            else:
                safe_action = Action(safe_action.kind, round(chips_to_bb(clamped), 1))
            self.state.complete_bet_or_raise_to(clamped)

        self.history.append(
            _RecordedAction(street_idx=street, player_idx=actor, action=safe_action)
        )
        return safe_action, was_legal

    def payoffs_bb(self) -> tuple[float, ...]:
        """Return net profit/loss in BB for each player after the hand finishes."""
        return tuple(chips_to_bb(p) for p in self.state.payoffs)

    def format_prompt(self, hero_idx: int | None = None) -> str:
        """Encode the current decision point in SpinGPT's compact instruction format.

        Example:
            ``pos:H=BTN stacks:H=25.0,SB=25.0,BB=25.0 hand:TsQs | pre:H r2,SB c H:``

        """
        hero = self.actor_index if hero_idx is None else hero_idx
        hero_pos = self.positions[hero]

        def label(idx: int) -> str:
            return "H" if idx == hero else self.positions[idx]

        # Order stacks with Hero first, then remaining players in seat order
        stack_parts = [f"H={self.starting_stacks_bb[hero]:.1f}"]
        stack_parts.extend(
            f"{self.positions[idx]}={self.starting_stacks_bb[idx]:.1f}"
            for idx in range(self.player_count)
            if idx != hero
        )

        cards_str = "".join(card_to_str(c) for c in self.hole_cards(hero))
        header_parts = [f"pos:H={hero_pos}", f"stacks:{','.join(stack_parts)}", f"hand:{cards_str}"]
        if self.rake_pct > 0.0:
            header_parts.append(
                f"rake:{round(self.rake_pct * 100):d}%/{format_bb(self.rake_cap_bb)}"
            )
        if self.tournament_tag:
            header_parts.append(self.tournament_tag)
        opp_tags = [
            self.seat_hud[idx].to_compact(self.positions[idx])
            for idx in range(self.player_count)
            if idx != hero and idx in self.seat_hud and self.seat_hud[idx].hands > 0
        ]
        if opp_tags:
            header_parts.append(f"opp:{','.join(opp_tags)}")
        header = " ".join(header_parts)

        board = self.board_cards
        street_boards: dict[int, str] = {
            0: "",
            1: "".join(card_to_str(c) for c in board[:3]),
            2: card_to_str(board[3]) if len(board) >= 4 else "",
            3: card_to_str(board[4]) if len(board) >= 5 else "",
        }

        cur_street = self.street_index
        segments = [header]
        for s_idx in range(cur_street + 1):
            s_name = STREET_NAMES[s_idx]
            s_actions = [
                f"{label(r.player_idx)} {r.action.to_str()}"
                for r in self.history
                if r.street_idx == s_idx
            ]
            board_tok = street_boards[s_idx]
            prefix = f"{s_name}:{board_tok}" if board_tok else f"{s_name}:"
            if s_actions:
                body = (
                    f"{prefix} {','.join(s_actions)}"
                    if board_tok
                    else f"{prefix}{','.join(s_actions)}"
                )
            else:
                body = prefix
            segments.append(body)

        return " | ".join(segments) + " H:"
