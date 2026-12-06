"""Cross-platform (Android + Linux) animated 2-6p + Tournament PWA frontend for LLM Hold 'em 34j."""

from __future__ import annotations

import json
import socket
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from llm_holdem_34j.bots import (
    AllInManiacBot,
    Bot,
    CallingStationBot,
    EquityGTOBot,
    LooseAggressiveBot,
    NitBot,
    RandomBot,
)
from llm_holdem_34j.engine import (
    STREET_NAMES,
    Action,
    HoldemHand,
    card_to_str,
    chips_to_bb,
    parse_action,
)
from llm_holdem_34j.tournament import (
    TOURNAMENT_STRUCTURES,
    OpponentStats,
    SessionHUD,
    TournamentClock,
)

# Physical 6-seat hexagon layout (clockwise starting from Hero at bottom center = 0):
# 0: Bottom Center (Hero), 1: Bottom-Left, 2: Top-Left,
# 3: Top Center, 4: Top-Right, 5: Bottom-Right
HEX_SEAT_SLOTS: dict[int, tuple[int, ...]] = {
    2: (0, 3),
    3: (0, 2, 4),
    4: (0, 1, 3, 5),
    5: (0, 1, 2, 4, 5),
    6: (0, 1, 2, 3, 4, 5),
}


class OpenAICompatBot:
    """Bot backed by an OpenAI-compatible `/v1/completions` server (e.g. llama.cpp on Android)."""

    def __init__(self, base_url: str, model: str = "local", name: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = name or f"api:{model}"

    def act(self, hand: HoldemHand) -> Action:
        """Query the completion endpoint with the SpinGPT prompt."""
        url = (
            f"{self.base_url}/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/completions"
        )
        payload = json.dumps({
            "model": self.model,
            "prompt": hand.format_prompt(),
            "max_tokens": 8,
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data["choices"][0]["text"]).strip()
        first = text.split()[0] if text.split() else ""
        parsed = parse_action(first)
        if parsed is not None:
            return parsed
        return Action("x") if hand.legal_info().can_check else Action("f")


def build_bot(spec: str, seed: int = 42) -> Bot:
    """Resolve a bot spec (built-in name, http(s) OpenAI API URL, or HF/LoRA model path)."""
    if spec == "random":
        return RandomBot(seed=seed)
    if spec == "calling_station":
        return CallingStationBot(seed=seed)
    if spec == "lag":
        return LooseAggressiveBot(seed=seed)
    if spec == "allin_maniac":
        return AllInManiacBot(seed=seed)
    if spec == "nit":
        return NitBot(seed=seed)
    if spec == "equity_gto":
        return EquityGTOBot(seed=seed, temperature=0.05)
    if spec.startswith(("http://", "https://")):
        return OpenAICompatBot(base_url=spec)
    from llm_holdem_34j.llm_bot import LLMBot

    return LLMBot(model_id_or_path=spec, temperature=0.0)


def _action_callout(act: Action) -> str:
    if act.kind == "f":
        return "FOLD"
    if act.kind == "x":
        return "CHECK"
    if act.kind == "c":
        return "CALL"
    if act.kind == "a":
        return "ALL-IN!"
    if act.kind == "b":
        return f"BET {act.amount_bb or 0:.1f} BB"
    return f"RAISE {act.amount_bb or 0:.1f} BB"


@dataclass
class GameSession:
    """Stateful interactive 2-6p Texas Hold'em table with fixed seats, moving D, & persistent cash."""

    opponent_spec: str = "equity_gto"
    player_count: int = 2
    starting_stack_bb: float = 25.0
    rake_pct: float = 0.0
    rake_cap_bb: float = 3.0
    tournament_id: str = "none"
    pace: float = 1.0
    show_all_hands: bool = False
    seed: int = 42
    _bot_cache: dict[str, Bot] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _hud: SessionHUD = field(default_factory=SessionHUD, repr=False)
    _tourn_clock: TournamentClock | None = field(default=None, repr=False)
    _tourn_stacks_chips: list[int] = field(default_factory=list, repr=False)
    _cash_stacks_bb: list[float] = field(default_factory=list, repr=False)
    _pk_to_occ: list[int] = field(default_factory=list, repr=False)
    _occ_to_pk: list[int] = field(default_factory=list, repr=False)
    hand_number: int = 0
    total_bb: float = 0.0
    button_occ: int = 0
    hero_seat: int = 0
    hand: HoldemHand | None = None
    event_log: list[str] = field(default_factory=list)
    recent_actions: list[dict[str, Any]] = field(default_factory=list)
    last_llm_prompt: str = ""
    last_llm_action: str = ""

    def __post_init__(self) -> None:
        """Initialize opponent bot, persistent stacks, and deal the first hand."""
        self._get_bot(self.opponent_spec)
        self._reset_stacks()
        self.new_hand()

    def _reset_stacks(self) -> None:
        self._cash_stacks_bb = [round(self.starting_stack_bb, 1) for _ in range(self.player_count)]
        if self.tournament_id in TOURNAMENT_STRUCTURES:
            struct = TOURNAMENT_STRUCTURES[self.tournament_id]
            self._tourn_clock = TournamentClock(structure=struct, pace=self.pace)
            self._tourn_stacks_chips = [
                struct.initial_stack_chips for _ in range(self.player_count)
            ]
        else:
            self._tourn_clock = None
            self._tourn_stacks_chips = []

    def _get_bot(self, spec: str) -> Bot:
        if spec not in self._bot_cache:
            self._bot_cache[spec] = build_bot(spec, seed=self.seed)
        return self._bot_cache[spec]

    def _player_id(self, occ_idx: int) -> str:
        return "hero" if occ_idx == 0 else f"seat_{occ_idx}"

    def _seat_name(self, occ_idx: int) -> str:
        if occ_idx == 0:
            return "You"
        bot_name = self._get_bot(self.opponent_spec).name
        return f"{bot_name} #{occ_idx}" if self.player_count > 2 else bot_name

    def available_opponents(self) -> list[str]:
        """List loaded custom models plus built-in archetypes."""
        base = ["equity_gto", "calling_station", "lag", "allin_maniac", "nit", "random"]
        extras = [k for k in self._bot_cache if k not in base]
        return extras + base

    def configure(
        self,
        *,
        opponent: str | None = None,
        player_count: int | None = None,
        starting_stack_bb: float | None = None,
        rake_pct: float | None = None,
        tournament_id: str | None = None,
        pace: float | None = None,
        show_all_hands: bool | None = None,
        reset_stats: bool = False,
    ) -> dict[str, Any]:
        """Update table settings (2-6p, rake, tournament, cheat reveal) and refresh state."""
        with self._lock:
            need_new_hand = False
            need_stack_reset = reset_stats
            if opponent is not None and opponent.strip() and opponent.strip() != self.opponent_spec:
                self.opponent_spec = opponent.strip()
                self._get_bot(self.opponent_spec)
                need_new_hand = True
            if player_count is not None and 2 <= player_count <= 6:
                if player_count != self.player_count:
                    need_stack_reset = True
                    need_new_hand = True
                self.player_count = player_count
            if starting_stack_bb is not None and starting_stack_bb >= 4.0:
                new_stack = round(float(starting_stack_bb), 1)
                if abs(new_stack - self.starting_stack_bb) > 1e-6:
                    need_stack_reset = True
                    need_new_hand = True
                self.starting_stack_bb = new_stack
            if rake_pct is not None and 0.0 <= rake_pct <= 0.2:
                if abs(float(rake_pct) - self.rake_pct) > 1e-9:
                    need_new_hand = True
                self.rake_pct = float(rake_pct)
            if pace is not None and pace in {0.5, 1.0, 2.0}:
                self.pace = float(pace)
            if tournament_id is not None and tournament_id != self.tournament_id:
                self.tournament_id = tournament_id
                need_stack_reset = True
                need_new_hand = True
            elif self._tourn_clock is not None:
                self._tourn_clock.pace = self.pace
            if show_all_hands is not None:
                self.show_all_hands = bool(show_all_hands)

            if reset_stats:
                self.hand_number = 0
                self.total_bb = 0.0
                self._hud = SessionHUD()
                need_new_hand = True
            if need_stack_reset or len(self._cash_stacks_bb) != self.player_count:
                self._reset_stacks()
                need_new_hand = True

            if need_new_hand or self.hand is None:
                self._start_new_hand_unlocked()
            return self._snapshot_unlocked()

    def new_hand(self) -> dict[str, Any]:
        """Deal the next hand, rotating the Dealer (D) button clockwise while preserving cash."""
        with self._lock:
            self._start_new_hand_unlocked()
            return self._snapshot_unlocked()

    def _start_new_hand_unlocked(self) -> None:
        self.hand_number += 1
        n = self.player_count
        # Dealer button rotates clockwise around fixed physical seats (occ_idx 0..n-1)
        self.button_occ = (self.hand_number - 1) % n
        # In 2p HU, button is SB (pk_seat=0); in 3-6p, seat after button is SB (pk_seat=0)
        sb_occ = self.button_occ if n == 2 else (self.button_occ + 1) % n
        self._pk_to_occ = [(sb_occ + pk) % n for pk in range(n)]
        self._occ_to_pk = [0] * n
        for pk, occ in enumerate(self._pk_to_occ):
            self._occ_to_pk[occ] = pk
        self.hero_seat = self._occ_to_pk[0]
        self.recent_actions = []

        tourn_tag = ""
        if self._tourn_clock is not None:
            self._tourn_clock.on_new_hand()
            bb_chips = max(1, self._tourn_clock.current_bb)
            stacks_by_occ = [max(2.0, round(ch / bb_chips, 1)) for ch in self._tourn_stacks_chips]
            tourn_tag = self._tourn_clock.prompt_tag()
        else:
            # Preserve cash across hands; auto-rebuy busted seats (< 1.0 BB)
            for occ in range(n):
                if self._cash_stacks_bb[occ] < 1.0:
                    self._cash_stacks_bb[occ] = round(self.starting_stack_bb, 1)
            stacks_by_occ = list(self._cash_stacks_bb)

        pk_stacks = tuple(stacks_by_occ[self._pk_to_occ[pk]] for pk in range(n))
        seat_hud: dict[int, OpponentStats] = {
            pk: self._hud.get(self._player_id(self._pk_to_occ[pk])) for pk in range(n)
        }
        self.hand = HoldemHand(
            starting_stacks_bb=pk_stacks,
            rake_pct=self.rake_pct if self._tourn_clock is None else 0.0,
            rake_cap_bb=self.rake_cap_bb,
            tournament_tag=tourn_tag,
            seat_hud=seat_hud,
        )
        self.event_log = [
            (
                f"Hand #{self.hand_number} ({n}p) "
                f"- You are {self.hand.positions[self.hero_seat]} "
                f"| D: {self._seat_name(self.button_occ)}"
            )
        ]
        self.last_llm_prompt = ""
        self.last_llm_action = ""
        self._advance_bots_unlocked()

    def _record_action_event(
        self,
        *,
        pk_actor: int,
        applied: Action,
        street: int,
        is_hero: bool,
    ) -> None:
        if self.hand is None:
            return
        occ = self._pk_to_occ[pk_actor]
        hex_slots = HEX_SEAT_SLOTS[self.player_count]
        table_slot = hex_slots[occ]
        pos = self.hand.positions[pk_actor]
        self.recent_actions.append({
            "seat": pk_actor,
            "table_slot": table_slot,
            "position": pos,
            "name": self._seat_name(occ),
            "is_hero": is_hero,
            "kind": applied.kind,
            "action": applied.to_str(),
            "callout": _action_callout(applied),
            "street": STREET_NAMES[street],
            "board": [card_to_str(c) for c in self.hand.board_cards],
            "pot_bb": round(chips_to_bb(self.hand.state.total_pot_amount), 1),
            "aggressive": applied.kind in {"b", "r", "a"},
        })

    def _finalize_hand_unlocked(self) -> None:
        if self.hand is None or not self.hand.is_over:
            return
        payoffs = self.hand.payoffs_bb()
        hero_pay = payoffs[self.hero_seat]
        self.total_bb = round(self.total_bb + hero_pay, 1)

        if self._tourn_clock is not None:
            bb_chips = self._tourn_clock.current_bb
            for pk, pay_bb in enumerate(payoffs):
                occ = self._pk_to_occ[pk]
                updated = self._tourn_stacks_chips[occ] + round(pay_bb * bb_chips)
                if updated < bb_chips:
                    self._tourn_stacks_chips[occ] = self._tourn_clock.structure.initial_stack_chips
                    self.event_log.append(f"{self._seat_name(occ)} rebought (tournament)")
                else:
                    self._tourn_stacks_chips[occ] = updated
        else:
            for pk, pay_bb in enumerate(payoffs):
                occ = self._pk_to_occ[pk]
                updated = round(self._cash_stacks_bb[occ] + pay_bb, 1)
                if updated < 1.0:
                    self._cash_stacks_bb[occ] = round(self.starting_stack_bb, 1)
                    self.event_log.append(
                        f"{self._seat_name(occ)} busted -> auto-rebuy {self.starting_stack_bb:.0f} BB"
                    )
                else:
                    self._cash_stacks_bb[occ] = updated

        self.event_log.append(f"Result: You {hero_pay:+.1f} BB (Session: {self.total_bb:+.1f} BB)")

    def _advance_bots_unlocked(self) -> None:
        if self.hand is None:
            return
        bot = self._get_bot(self.opponent_spec)
        while not self.hand.is_over and self.hand.actor_index != self.hero_seat:
            actor = self.hand.actor_index
            occ = self._pk_to_occ[actor]
            street = self.hand.street_index
            pos = self.hand.positions[actor]
            prompt = self.hand.format_prompt(actor)
            prior_raises = sum(
                1
                for rec in self.hand.history
                if rec.street_idx == street and rec.action.kind in {"b", "r", "a"}
            )
            raw_act = bot.act(self.hand)
            applied, was_legal = self.hand.apply(raw_act)
            self._hud.record(self._player_id(occ), self.hand_number, street, applied.kind)
            if self._tourn_clock is not None:
                self._tourn_clock.on_action(street, applied.kind, is_reraise=prior_raises >= 1)

            self.last_llm_prompt = prompt
            self.last_llm_action = applied.to_str()
            self._record_action_event(
                pk_actor=actor,
                applied=applied,
                street=street,
                is_hero=False,
            )
            note = "" if was_legal else f" (sanitized from {raw_act.to_str()})"
            self.event_log.append(f"{pos} ({self._seat_name(occ)}): {applied.to_str()}{note}")

        if self.hand.is_over:
            self._finalize_hand_unlocked()

    def submit_action(self, action_str: str) -> dict[str, Any]:
        """Apply hero's action and advance remaining players consistently step-by-step."""
        with self._lock:
            if self.hand is None or self.hand.is_over:
                return self._snapshot_unlocked()
            if self.hand.actor_index != self.hero_seat:
                return self._snapshot_unlocked()

            self.recent_actions = []
            street = self.hand.street_index
            prior_raises = sum(
                1
                for rec in self.hand.history
                if rec.street_idx == street and rec.action.kind in {"b", "r", "a"}
            )
            parsed = parse_action(action_str)
            applied, was_legal = self.hand.apply(parsed if parsed is not None else Action("f"))
            self._hud.record("hero", self.hand_number, street, applied.kind)
            if self._tourn_clock is not None:
                self._tourn_clock.on_action(street, applied.kind, is_reraise=prior_raises >= 1)

            self._record_action_event(
                pk_actor=self.hero_seat,
                applied=applied,
                street=street,
                is_hero=True,
            )
            pos = self.hand.positions[self.hero_seat]
            note = "" if was_legal else " (adjusted to legal)"
            self.event_log.append(f"You ({pos}): {applied.to_str()}{note}")
            self._advance_bots_unlocked()
            return self._snapshot_unlocked()

    def state_dict(self) -> dict[str, Any]:
        """Return a thread-safe JSON snapshot of the current table."""
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        if self.hand is None:
            msg = "No active hand."
            raise RuntimeError(msg)
        hand = self.hand
        st = hand.state
        is_over = hand.is_over
        hex_slots = HEX_SEAT_SLOTS[self.player_count]
        dealer_slot = hex_slots[self.button_occ]

        # PokerKit sets st.statuses[loser]=False when killing losing hands at showdown,
        # so track non-folded seats from hand.history to reveal both winners and losers.
        folded_pks = {rec.player_idx for rec in hand.history if rec.action.kind == "f"}
        is_showdown = is_over and (hand.player_count - len(folded_pks) >= 2)
        players: list[dict[str, Any]] = []
        slot_map: dict[int, dict[str, Any]] = {}
        for occ in range(self.player_count):
            pk = self._occ_to_pk[occ]
            table_slot = hex_slots[occ]
            is_hero = occ == 0
            # Reveal hero, cheat mode (all hands), or every showdown contender (winner & loser)
            show_cards = is_hero or self.show_all_hands or (is_showdown and pk not in folded_pks)
            cards = [card_to_str(c) for c in hand.hole_cards(pk)] if show_cards else ["??", "??"]
            hud_obj = self._hud.get(self._player_id(occ))
            p_dict: dict[str, Any] = {
                "index": pk,
                "occ_index": occ,
                "table_slot": table_slot,
                "position": hand.positions[pk],
                "is_hero": is_hero,
                "is_dealer": occ == self.button_occ,
                "name": self._seat_name(occ),
                "cards": cards,
                "stack_bb": round(chips_to_bb(st.stacks[pk]), 1),
                "bet_bb": round(chips_to_bb(st.bets[pk]), 1),
                "active": bool(st.statuses[pk]),
                "is_turn": (not is_over) and hand.actor_index == pk,
                "payoff_bb": round(hand.payoffs_bb()[pk], 1) if is_over else None,
                "hud": hud_obj.to_dict(),
                "occupied": True,
            }
            players.append(p_dict)
            slot_map[table_slot] = p_dict

        # Always emit all 6 hexagonal seats so <6 players visibly show empty seats
        table_slots: list[dict[str, Any]] = []
        for slot in range(6):
            if slot in slot_map:
                table_slots.append(slot_map[slot])
            else:
                table_slots.append({
                    "table_slot": slot,
                    "occupied": False,
                    "is_hero": False,
                    "is_dealer": False,
                })

        legal_payload: dict[str, Any] | None = None
        hero_prompt = ""
        if not is_over and hand.actor_index == self.hero_seat:
            info = hand.legal_info()
            legal_payload = {
                "can_fold": info.can_fold,
                "can_check": info.can_check,
                "can_call": info.can_call,
                "call_amount_bb": round(info.call_amount_bb, 1),
                "can_bet": info.can_bet,
                "can_raise": info.can_raise,
                "min_bet_or_raise_bb": info.min_bet_or_raise_bb,
                "max_bet_or_raise_bb": info.max_bet_or_raise_bb,
                "pot_bb": round(info.pot_bb, 1),
                "hero_stack_bb": round(info.hero_stack_bb, 1),
                "street": STREET_NAMES[hand.street_index],
            }
            hero_prompt = hand.format_prompt(self.hero_seat)

        tourn_info: dict[str, Any] | None = None
        if self._tourn_clock is not None:
            tourn_info = {
                "id": self._tourn_clock.structure.id,
                "name": self._tourn_clock.structure.name,
                "level": self._tourn_clock.level,
                "bb_chips": self._tourn_clock.current_bb,
                "next_upgrade_sec": self._tourn_clock.next_upgrade_sec,
                "elapsed_sec": round(self._tourn_clock.elapsed_sec),
                "pace": self._tourn_clock.pace,
            }

        completed_hands = self.hand_number if is_over else max(0, self.hand_number - 1)
        bb_per_100 = (self.total_bb / completed_hands * 100.0) if completed_hands > 0 else 0.0

        return {
            "hand_number": self.hand_number,
            "completed_hands": completed_hands,
            "total_bb": round(self.total_bb, 1),
            "bb_per_100": round(bb_per_100, 1),
            "player_count": self.player_count,
            "starting_stack_bb": self.starting_stack_bb,
            "rake_pct": self.rake_pct,
            "tournament_id": self.tournament_id,
            "tournament": tourn_info,
            "pace": self.pace,
            "show_all_hands": self.show_all_hands,
            "dealer_slot": dealer_slot,
            "opponent": self.opponent_spec,
            "available_opponents": self.available_opponents(),
            "street": STREET_NAMES[hand.street_index] if not is_over else "showdown",
            "pot_bb": round(chips_to_bb(st.total_pot_amount), 1),
            "board": [card_to_str(c) for c in hand.board_cards],
            "is_over": is_over,
            "hero_seat": self.hero_seat,
            "players": players,
            "table_slots": table_slots,
            "legal": legal_payload,
            "hero_prompt": hero_prompt,
            "last_llm_prompt": self.last_llm_prompt,
            "last_llm_action": self.last_llm_action,
            "recent_actions": list(self.recent_actions),
            "event_log": self.event_log[-14:],
        }


MANIFEST_JSON = json.dumps({
    "name": "LLM Hold 'em 34j",
    "short_name": "Hold'em 34j",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#091812",
    "theme_color": "#0d281f",
    "icons": [],
})

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0d281f">
<meta name="apple-mobile-web-app-capable" content="yes">
<link rel="manifest" href="/manifest.json">
<title>LLM Hold 'em 34j</title>
<style>
  :root {
    --bg: #07130f;
    --felt-center: #166041;
    --felt-edge: #0a3524;
    --rail: #231811;
    --rail-hi: #473224;
    --panel: #10261e;
    --border: #235340;
    --text: #eef7f2;
    --muted: #93b8a6;
    --gold: #f5c542;
    --red: #e54d4d;
    --blue: #3b82f6;
    --green: #22c55e;
    --orange: #f97316;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at top, #123628 0%, var(--bg) 70%);
    color: var(--text); min-height: 100dvh; display: flex; flex-direction: column;
    padding: env(safe-area-inset-top) 8px env(safe-area-inset-bottom);
  }
  .wrap {
    width: 100%; max-width: 520px; margin: 0 auto;
    display: flex; flex-direction: column; gap: 8px; padding: 6px 0 18px;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(16,38,30,0.92); border: 1px solid var(--border);
    border-radius: 12px; padding: 8px 12px; gap: 8px;
  }
  .brand { font-weight: 800; font-size: 1rem; letter-spacing: 0.2px; }
  .stats { font-size: 0.8rem; color: var(--muted); text-align: right; }
  .stats b { color: var(--gold); }
  .tourn-bar {
    display: none; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    background: linear-gradient(90deg, rgba(245,197,66,0.16), rgba(249,115,22,0.12));
    border: 1px solid rgba(245,197,66,0.45); border-radius: 10px; padding: 6px 10px;
    font-size: 0.78rem;
  }
  .tourn-bar.show { display: flex; }
  .tourn-bar b { color: var(--gold); }
  .cfg {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
    background: rgba(16,38,30,0.8); border: 1px solid var(--border);
    border-radius: 12px; padding: 8px;
  }
  .cfg label {
    display: flex; flex-direction: column; gap: 2px;
    font-size: 0.66rem; color: var(--muted); text-transform: uppercase;
  }
  select, input[type=number] {
    background: #0a1b15; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 6px; font-size: 0.8rem; width: 100%;
  }

  /* Vertically long stadium (half-disk + rectangle + half-disk) + 6-seat hexagon */
  .poker-stage {
    position: relative;
    width: 100%;
    max-width: 440px;
    height: 560px;
    margin: 4px auto;
  }
  .felt-stadium {
    position: absolute;
    top: 64px;
    bottom: 72px;
    left: 62px;
    right: 62px;
    border-radius: 9999px;
    background: radial-gradient(ellipse at 50% 45%, var(--felt-center) 0%, var(--felt-edge) 100%);
    border: 10px solid var(--rail);
    box-shadow:
      0 0 0 2px var(--rail-hi),
      inset 0 0 0 2px rgba(245,197,66,0.22),
      inset 0 0 36px rgba(0,0,0,0.55),
      0 14px 32px rgba(0,0,0,0.6);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 18px 12px;
  }
  .felt-stadium::before {
    content: "";
    position: absolute;
    inset: 12px;
    border-radius: 9999px;
    border: 1px dashed rgba(245,197,66,0.18);
    pointer-events: none;
  }

  /* 6 hexagonal seat anchor coordinates around the vertically long stadium */
  .seat-slot {
    position: absolute;
    width: 124px;
    z-index: 4;
  }
  .seat-slot.slot-0 { bottom: 0; left: 50%; transform: translateX(-50%); width: 158px; z-index: 6; }
  .seat-slot.slot-1 { bottom: 132px; left: 0; }
  .seat-slot.slot-2 { top: 124px; left: 0; }
  .seat-slot.slot-3 { top: 0; left: 50%; transform: translateX(-50%); width: 146px; }
  .seat-slot.slot-4 { top: 124px; right: 0; }
  .seat-slot.slot-5 { bottom: 132px; right: 0; }

  .seat-card {
    position: relative;
    background: rgba(8,22,17,0.92);
    border: 1.5px solid rgba(147,184,166,0.3);
    border-radius: 12px;
    padding: 6px 7px;
    transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
    backdrop-filter: blur(4px);
  }
  .seat-card.hero { border-color: rgba(59,130,246,0.7); }
  .seat-card.empty {
    background: rgba(8,22,17,0.36);
    border: 1.5px dashed rgba(147,184,166,0.22);
    color: rgba(147,184,166,0.45);
    text-align: center;
    padding: 14px 6px;
    font-size: 0.72rem;
    font-weight: 600;
  }
  .seat-card.folded { opacity: 0.42; }
  .seat-card.turn {
    border-color: var(--gold);
    box-shadow: 0 0 0 2px rgba(245,197,66,0.45);
  }
  .seat-card.acting-bet {
    border-color: var(--orange);
    box-shadow: 0 0 18px rgba(249,115,22,0.8);
    transform: scale(1.06);
  }
  .seat-card.acting-call {
    border-color: var(--blue);
    box-shadow: 0 0 14px rgba(59,130,246,0.65);
    transform: scale(1.04);
  }
  .seat-card.acting-fold {
    border-color: #64748b;
    transform: scale(0.96);
  }

  /* Moving Dealer (D) button puck */
  .dealer-puck {
    position: absolute;
    top: -10px;
    right: -8px;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #fff7cc 0%, var(--gold) 60%, #b47b08 100%);
    color: #1a1200;
    font-weight: 900;
    font-size: 0.78rem;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid #fff;
    box-shadow: 0 3px 8px rgba(0,0,0,0.6);
    z-index: 8;
  }

  .seat-top {
    display: flex; justify-content: space-between; align-items: center; gap: 4px;
    font-size: 0.7rem;
  }
  .seat-name {
    font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 72px;
  }
  .pos-pill {
    background: rgba(255,255,255,0.1); color: var(--gold); font-weight: 800;
    padding: 1px 5px; border-radius: 999px; font-size: 0.62rem;
  }
  .seat-mid {
    display: flex; align-items: center; justify-content: space-between; gap: 4px; margin-top: 4px;
  }
  .stack-txt { font-size: 0.74rem; font-weight: 800; color: #e2f7ec; }
  .bet-pill {
    display: inline-block; background: rgba(249,115,22,0.22); color: #fdba74;
    border: 1px solid rgba(249,115,22,0.45); border-radius: 999px;
    padding: 0 5px; font-size: 0.66rem; font-weight: 800;
  }
  .hud-mini {
    font-size: 0.6rem; color: var(--muted); margin-top: 3px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Animated floating action callout badge */
  .callout-badge {
    position: absolute; top: -15px; left: 50%; transform: translateX(-50%);
    padding: 2px 9px; border-radius: 999px; font-size: 0.68rem; font-weight: 900;
    letter-spacing: 0.4px; white-space: nowrap; pointer-events: none; z-index: 12;
    box-shadow: 0 4px 12px rgba(0,0,0,0.55);
    animation: popBounce 0.32s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .callout-bet { background: linear-gradient(135deg, #f97316, #dc2626); color: #fff; }
  .callout-call { background: linear-gradient(135deg, #2563eb, #1d4ed8); color: #fff; }
  .callout-check { background: linear-gradient(135deg, #16a34a, #15803d); color: #fff; }
  .callout-fold { background: #475569; color: #e2e8f0; }
  @keyframes popBounce {
    0% { opacity: 0; transform: translate(-50%, 8px) scale(0.7); }
    70% { opacity: 1; transform: translate(-50%, -3px) scale(1.08); }
    100% { opacity: 1; transform: translate(-50%, 0) scale(1); }
  }

  .cards { display: flex; gap: 3px; align-items: center; justify-content: center; flex-wrap: nowrap; }
  .card {
    width: 28px; height: 39px; border-radius: 5px; background: #fff; color: #111;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.78rem; line-height: 1;
    box-shadow: 0 2px 5px rgba(0,0,0,0.45);
  }
  .card.board-card { width: 38px; height: 52px; font-size: 0.96rem; border-radius: 7px; }
  .card.hero-card { width: 34px; height: 46px; font-size: 0.9rem; border-radius: 6px; }
  .card.red { color: #c81e1e; }
  .card.back {
    background: repeating-linear-gradient(45deg, #1e3a5f, #1e3a5f 4px, #142842 4px, #142842 8px);
    border: 1.5px solid #93c5fd; color: transparent;
  }

  .pot-pill {
    background: rgba(0,0,0,0.48); border: 1px solid rgba(245,197,66,0.5);
    border-radius: 999px; padding: 4px 12px; font-weight: 800; color: var(--gold);
    font-size: 0.86rem; transition: transform 0.22s;
  }
  .pot-pill.pulse { transform: scale(1.16); background: rgba(249,115,22,0.4); }
  .street-lbl {
    font-size: 0.68rem; text-transform: uppercase; letter-spacing: 1px;
    color: rgba(238,247,242,0.78); font-weight: 700;
  }
  .action-ticker {
    min-height: 22px; text-align: center; font-size: 0.78rem; font-weight: 800;
    color: #fde68a; background: rgba(0,0,0,0.34); border-radius: 999px;
    padding: 3px 10px; max-width: 96%;
  }
  .facing-alert {
    display: none; text-align: center; padding: 6px 10px; border-radius: 10px;
    background: rgba(249,115,22,0.2); border: 1px solid rgba(249,115,22,0.7);
    color: #fed7aa; font-weight: 800; font-size: 0.84rem;
  }
  .facing-alert.show { display: block; }
  .result-banner {
    text-align: center; padding: 8px 12px; border-radius: 12px; font-weight: 800;
    font-size: 0.94rem; background: rgba(245,197,66,0.16); border: 1px solid var(--gold);
    color: var(--gold);
  }
  .controls {
    background: rgba(16,38,30,0.94); border: 1px solid var(--border);
    border-radius: 14px; padding: 10px; display: flex; flex-direction: column; gap: 8px;
  }
  .btn-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; }
  button {
    border: none; border-radius: 11px; padding: 12px 6px; font-weight: 800; font-size: 0.9rem;
    color: #fff; cursor: pointer; touch-action: manipulation; transition: opacity 0.15s;
  }
  button:disabled { opacity: 0.32; cursor: not-allowed; }
  .btn-fold { background: #4b5563; }
  .btn-call { background: var(--blue); }
  .btn-allin { background: var(--red); }
  .btn-bet { background: var(--green); color: #052e16; }
  .btn-next { background: var(--gold); color: #1c1917; width: 100%; font-size: 1rem; }
  .slider-row { display: flex; align-items: center; gap: 8px; }
  input[type=range] { flex: 1; accent-color: var(--gold); height: 28px; }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .presets button {
    flex: 1 1 22%; padding: 7px 4px; font-size: 0.78rem; background: #143628;
    border: 1px solid var(--border); color: var(--text);
  }
  details {
    background: rgba(16,38,30,0.75); border: 1px solid var(--border);
    border-radius: 12px; padding: 8px 10px; font-size: 0.78rem;
  }
  summary { cursor: pointer; color: var(--muted); font-weight: 600; }
  .log {
    margin-top: 6px; font-family: ui-monospace, monospace; font-size: 0.74rem;
    color: #cde3d7; max-height: 150px; overflow-y: auto; line-height: 1.45;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">LLM Hold 'em 34j</div>
    <div class="stats" id="stats">Hand #1 &bull; <b>+0.0 BB</b></div>
  </header>

  <div class="tourn-bar" id="tournBar"></div>

  <div class="cfg">
    <label>Opponent
      <select id="oppSel"></select>
    </label>
    <label>Players
      <select id="playersSel">
        <option value="2">2p (HU)</option>
        <option value="3">3p</option>
        <option value="4">4p</option>
        <option value="5">5p</option>
        <option value="6">6-Max</option>
      </select>
    </label>
    <label>Stack (BB)
      <input id="stackInp" type="number" min="4" max="200" step="5" value="100">
    </label>
    <label>Mode / Tourn
      <select id="tournSel">
        <option value="none">Cash Game</option>
        <option value="turbo_4k_5m">Tourn 4k / 5m</option>
        <option value="deep_30k_3m">Tourn 30k / 3m</option>
      </select>
    </label>
    <label>Rake
      <select id="rakeSel">
        <option value="0">0% (No Rake)</option>
        <option value="0.05">5% (Cap 3BB)</option>
      </select>
    </label>
    <label>Tourn Pace
      <select id="paceSel">
        <option value="0.5">0.5x Fast</option>
        <option value="1">1.0x Normal</option>
        <option value="2">2.0x Slow</option>
      </select>
    </label>
    <label style="grid-column: span 3; flex-direction: row; align-items: center; justify-content: space-between; padding-top: 2px;">
      <span>Show All Hands (Cheat)</span>
      <input id="cheatChk" type="checkbox" style="width: 18px; height: 18px; accent-color: var(--gold);">
    </label>
  </div>

  <div class="poker-stage" id="pokerStage">
    <div class="felt-stadium">
      <div class="street-lbl" id="streetLbl">PREFLOP</div>
      <div class="pot-pill" id="potPill">Pot: 1.5 BB</div>
      <div class="cards" id="boardCards"></div>
      <div class="action-ticker" id="actionTicker">Ready</div>
    </div>
    <div id="hexSeats"></div>
  </div>

  <div class="facing-alert" id="facingAlert"></div>
  <div id="resultBanner" class="result-banner" style="display:none"></div>

  <div class="controls" id="controls">
    <div class="btn-row">
      <button class="btn-fold" id="btnFold" onclick="act('f')">Fold</button>
      <button class="btn-call" id="btnCall" onclick="actCallOrCheck()">Check</button>
      <button class="btn-allin" id="btnAllin" onclick="act('a')">All-In</button>
    </div>
    <div id="betBox">
      <div class="presets" id="presetRow"></div>
      <div class="slider-row" style="margin-top:6px">
        <input type="range" id="betSlider" min="1" max="100" step="0.5" oninput="syncBetLabel()">
        <button class="btn-bet" id="btnBet" style="min-width:128px" onclick="actBet()">Bet</button>
      </div>
    </div>
    <button class="btn-next" id="btnNext" style="display:none" onclick="newHand()">Next Hand</button>
  </div>

  <details>
    <summary>Hand History &amp; LLM Prompt Inspector</summary>
    <div class="log" id="eventLog"></div>
    <div class="log" id="promptBox" style="color:#93c5fd;margin-top:6px"></div>
  </details>
</div>

<script>
const SUITS = { s: "\u2660", h: "\u2665", d: "\u2666", c: "\u2663" };
let STATE = null;
let BUSY = false;

function cardEl(code, extraClass="") {
  if (!code || code === "??") return `<div class="card back ${extraClass}">?</div>`;
  const r = code[0], s = code[1];
  const isRed = (s === "h" || s === "d");
  return `<div class="card ${isRed ? "red" : ""} ${extraClass}"><div>${r}</div><div>${SUITS[s] || s}</div></div>`;
}

function sleep(ms) { return new Promise(res => setTimeout(res, ms)); }

function renderSeats(st, activeEvt=null) {
  const container = document.getElementById("hexSeats");
  const slots = st.table_slots || [];
  container.innerHTML = slots.map(p => {
    const slotCls = `seat-slot slot-${p.table_slot}`;
    if (!p.occupied) {
      return `<div class="${slotCls}"><div class="seat-card empty">Empty Seat</div></div>`;
    }
    const isActing = activeEvt && activeEvt.table_slot === p.table_slot;
    let actCls = "";
    let badge = "";
    if (isActing) {
      if (activeEvt.aggressive) {
        actCls = "acting-bet";
        badge = `<div class="callout-badge callout-bet">${activeEvt.callout}</div>`;
      } else if (activeEvt.kind === "f") {
        actCls = "acting-fold";
        badge = `<div class="callout-badge callout-fold">${activeEvt.callout}</div>`;
      } else if (activeEvt.kind === "x") {
        actCls = "acting-call";
        badge = `<div class="callout-badge callout-check">${activeEvt.callout}</div>`;
      } else {
        actCls = "acting-call";
        badge = `<div class="callout-badge callout-call">${activeEvt.callout}</div>`;
      }
    }
    const dealerHtml = p.is_dealer ? `<div class="dealer-puck" title="Dealer">D</div>` : "";
    const cls = [
      "seat-card",
      p.is_hero ? "hero" : "",
      !p.active ? "folded" : "",
      (p.is_turn && !activeEvt) ? "turn" : "",
      actCls,
    ].filter(Boolean).join(" ");
    const cardCls = p.is_hero ? "hero-card" : "";
    const betHtml = p.bet_bb > 0 ? `<span class="bet-pill">${p.bet_bb.toFixed(1)}</span>` : "";
    const payHtml = p.payoff_bb !== null && !activeEvt
      ? ` <b style="color:${p.payoff_bb >= 0 ? "#4ade80" : "#f87171"}">${p.payoff_bb >= 0 ? "+" : ""}${p.payoff_bb.toFixed(1)}</b>`
      : "";
    const hudTxt = p.hud && p.hud.hands > 0
      ? `VPIP ${p.hud.vpip}% &bull; PFR ${p.hud.pfr}% &bull; AI ${p.hud.shove}%`
      : "No HUD yet";
    return `
      <div class="${slotCls}">
        <div class="${cls}">
          ${dealerHtml}
          ${badge}
          <div class="seat-top">
            <span class="seat-name">${p.name}</span>
            <span class="pos-pill">${p.position}</span>
          </div>
          <div class="seat-mid">
            <div class="cards">${p.cards.map(c => cardEl(c, cardCls)).join("")}</div>
            <div style="text-align:right">
              <div class="stack-txt">${p.stack_bb.toFixed(1)} BB${payHtml}</div>
              ${betHtml}
            </div>
          </div>
          <div class="hud-mini">${hudTxt}</div>
        </div>
      </div>`;
  }).join("");
}

function buildBetPresets(legal) {
  const row = document.getElementById("presetRow");
  const lo = legal.min_bet_or_raise_bb || 1.0;
  const hi = legal.max_bet_or_raise_bb || lo;
  const pot = legal.pot_bb || 1.5;
  const isPre = legal.street === "pre";
  const isRaise = legal.can_raise;

  let candidates = [];
  if (isPre && !isRaise) {
    candidates = [
      { label: "2.5 BB", val: 2.5 },
      { label: "3 BB", val: 3.0 },
      { label: "4 BB", val: 4.0 },
      { label: "Pot", val: pot },
    ];
  } else if (isPre && isRaise) {
    candidates = [
      { label: "Min", val: lo },
      { label: "2.5x", val: Math.max(lo, (legal.call_amount_bb + 1.0) * 2.5) },
      { label: "3x", val: Math.max(lo, (legal.call_amount_bb + 1.0) * 3.0) },
      { label: "Pot", val: pot + legal.call_amount_bb },
    ];
  } else if (isRaise) {
    candidates = [
      { label: "Min", val: lo },
      { label: "2.5x", val: Math.max(lo, lo * 1.25) },
      { label: "Pot", val: pot + legal.call_amount_bb },
    ];
  } else {
    candidates = [
      { label: "1/2 Pot", val: pot * 0.5 },
      { label: "2/3 Pot", val: pot * 0.67 },
      { label: "Pot", val: pot },
    ];
  }

  const seen = new Set();
  const buttons = [];
  for (const c of candidates) {
    const clamped = Math.round(Math.min(hi, Math.max(lo, c.val)) * 2) / 2;
    if (clamped < lo - 1e-6 || clamped > hi + 1e-6) continue;
    const key = clamped.toFixed(1);
    if (seen.has(key)) continue;
    seen.add(key);
    buttons.push(`<button onclick="setBetVal(${clamped})">${c.label} (${key})</button>`);
  }
  row.innerHTML = buttons.join("");
}

function renderStatic(st, hideFinal=false) {
  STATE = st;
  const sign = st.total_bb >= 0 ? "+" : "";
  const rateSign = st.bb_per_100 >= 0 ? "+" : "";
  document.getElementById("stats").innerHTML =
    `Hand #${st.hand_number} &bull; <b>${sign}${st.total_bb.toFixed(1)} BB</b> (${rateSign}${st.bb_per_100.toFixed(0)} BB/100)`;

  const tb = document.getElementById("tournBar");
  if (st.tournament) {
    const t = st.tournament;
    const mm = Math.floor(t.next_upgrade_sec / 60);
    const ss = String(t.next_upgrade_sec % 60).padStart(2, "0");
    tb.className = "tourn-bar show";
    tb.innerHTML = `<span><b>${t.name}</b> &bull; L${t.level} (BB ${t.bb_chips.toLocaleString()})</span><span>Next: <b>${mm}:${ss}</b> (${t.pace}x)</span>`;
  } else {
    tb.className = "tourn-bar";
  }

  const oppSel = document.getElementById("oppSel");
  if (oppSel.options.length !== st.available_opponents.length) {
    oppSel.innerHTML = st.available_opponents.map(o => `<option value="${o}">${o}</option>`).join("");
  }
  oppSel.value = st.opponent;
  document.getElementById("playersSel").value = String(st.player_count);
  document.getElementById("stackInp").value = String(st.starting_stack_bb);
  document.getElementById("tournSel").value = st.tournament_id || "none";
  document.getElementById("rakeSel").value = String(st.rake_pct || 0);
  document.getElementById("paceSel").value = String(st.pace || 1);
  document.getElementById("cheatChk").checked = Boolean(st.show_all_hands);

  document.getElementById("streetLbl").textContent = (st.street || "pre").toUpperCase();
  document.getElementById("potPill").textContent = `Pot: ${st.pot_bb.toFixed(1)} BB` + (st.rake_pct > 0 && !st.tournament ? ` (${Math.round(st.rake_pct*100)}% rake)` : "");
  document.getElementById("boardCards").innerHTML = st.board.length
    ? st.board.map(c => cardEl(c, "board-card")).join("")
    : `<span style="color:rgba(255,255,255,0.45);font-size:0.78rem">Pre-flop</span>`;

  renderSeats(st, null);

  const hero = st.players.find(p => p.is_hero);
  const banner = document.getElementById("resultBanner");
  const facing = document.getElementById("facingAlert");
  if (!hideFinal && st.is_over) {
    const pay = hero ? hero.payoff_bb : 0;
    banner.style.display = "block";
    banner.textContent = pay > 0 ? `You won +${pay.toFixed(1)} BB!` : (pay < 0 ? `You lost ${pay.toFixed(1)} BB` : "Split Pot (0.0 BB)");
    facing.className = "facing-alert";
  } else {
    banner.style.display = "none";
  }

  const legal = hideFinal ? null : st.legal;
  document.getElementById("btnNext").style.display = (!hideFinal && st.is_over) ? "block" : "none";
  document.getElementById("btnFold").disabled = !legal || !legal.can_fold;
  document.getElementById("btnAllin").disabled = !legal || !(legal.can_bet || legal.can_raise);

  const btnCall = document.getElementById("btnCall");
  if (legal && legal.can_call) {
    btnCall.disabled = false;
    btnCall.textContent = `Call ${legal.call_amount_bb.toFixed(1)} BB`;
    facing.className = "facing-alert show";
    facing.textContent = `Facing ${legal.call_amount_bb.toFixed(1)} BB to call (Pot: ${legal.pot_bb.toFixed(1)} BB)`;
  } else if (legal && legal.can_check) {
    btnCall.disabled = false;
    btnCall.textContent = "Check";
    facing.className = "facing-alert";
  } else {
    btnCall.disabled = true;
    btnCall.textContent = "Check";
    facing.className = "facing-alert";
  }

  const betBox = document.getElementById("betBox");
  if (legal && (legal.can_bet || legal.can_raise) && legal.min_bet_or_raise_bb !== null) {
    betBox.style.display = "block";
    const sl = document.getElementById("betSlider");
    sl.min = String(legal.min_bet_or_raise_bb);
    sl.max = String(legal.max_bet_or_raise_bb);
    const defVal = Math.min(legal.max_bet_or_raise_bb, Math.max(legal.min_bet_or_raise_bb, Math.round(legal.pot_bb * 0.67 * 2) / 2));
    sl.value = String(defVal);
    buildBetPresets(legal);
    syncBetLabel();
  } else {
    betBox.style.display = "none";
  }

  document.getElementById("eventLog").innerHTML = st.event_log.map(l => `<div>${l}</div>`).join("");
  document.getElementById("promptBox").textContent = st.hero_prompt ? `Hero prompt: ${st.hero_prompt}` : (st.last_llm_prompt ? `Last Bot prompt: ${st.last_llm_prompt} -> ${st.last_llm_action}` : "");
}

async function renderAnimated(st) {
  const events = st.recent_actions || [];
  if (!events.length) {
    renderStatic(st, false);
    return;
  }
  BUSY = true;
  renderStatic(st, true);
  const ticker = document.getElementById("actionTicker");
  const potPill = document.getElementById("potPill");
  const boardEl = document.getElementById("boardCards");
  const streetEl = document.getElementById("streetLbl");

  for (const ev of events) {
    renderSeats(st, ev);
    streetEl.textContent = (ev.street || "pre").toUpperCase();
    potPill.textContent = `Pot: ${ev.pot_bb.toFixed(1)} BB`;
    if (ev.board && ev.board.length) {
      boardEl.innerHTML = ev.board.map(c => cardEl(c, "board-card")).join("");
    }
    ticker.textContent = `${ev.position} (${ev.name}): ${ev.callout}`;
    if (ev.aggressive) {
      potPill.classList.add("pulse");
      setTimeout(() => potPill.classList.remove("pulse"), 360);
    }
    await sleep(ev.aggressive ? 680 : 460);
  }
  ticker.textContent = st.is_over ? "Hand complete" : "Your turn";
  BUSY = false;
  renderStatic(st, false);
}

function syncBetLabel() {
  if (!STATE || !STATE.legal) return;
  const verb = STATE.legal.can_raise ? "Raise" : "Bet";
  document.getElementById("btnBet").textContent = `${verb} ${Number(document.getElementById("betSlider").value).toFixed(1)} BB`;
}

function setBetVal(val) {
  if (!STATE || !STATE.legal) return;
  const sl = document.getElementById("betSlider");
  sl.value = String(val);
  syncBetLabel();
}

async function api(path, body=null) {
  const opts = body ? { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body) } : {};
  const res = await fetch(path, opts);
  return await res.json();
}

async function act(code) { if (BUSY) return; await renderAnimated(await api("/api/action", { action: code })); }
async function actCallOrCheck() {
  if (!STATE || !STATE.legal || BUSY) return;
  await act(STATE.legal.can_call ? "c" : "x");
}
async function actBet() {
  if (!STATE || !STATE.legal || BUSY) return;
  const verb = STATE.legal.can_raise ? "r" : "b";
  await act(`${verb}${Number(document.getElementById("betSlider").value).toFixed(1)}`);
}
async function newHand() { if (BUSY) return; await renderAnimated(await api("/api/new-hand", {})); }
async function applyConfig() {
  if (BUSY) return;
  const st = await api("/api/config", {
    opponent: document.getElementById("oppSel").value,
    player_count: Number(document.getElementById("playersSel").value),
    starting_stack_bb: Number(document.getElementById("stackInp").value),
    tournament_id: document.getElementById("tournSel").value,
    rake_pct: Number(document.getElementById("rakeSel").value),
    pace: Number(document.getElementById("paceSel").value),
    show_all_hands: document.getElementById("cheatChk").checked,
  });
  await renderAnimated(st);
}

for (const id of ["oppSel", "playersSel", "stackInp", "tournSel", "rakeSel", "paceSel", "cheatChk"]) {
  document.getElementById(id).addEventListener("change", applyConfig);
}

api("/api/state").then(renderAnimated);
</script>
</body>
</html>
"""


def _lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return None


def make_handler(session: GameSession) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to ``session``."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            self._send_bytes(
                json.dumps(data).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/manifest.json":
                self._send_bytes(
                    MANIFEST_JSON.encode("utf-8"),
                    "application/manifest+json; charset=utf-8",
                )
            elif self.path == "/api/state":
                self._send_json(session.state_dict())
            else:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            body = self._read_json()
            if self.path == "/api/action":
                self._send_json(session.submit_action(str(body.get("action", "f"))))
            elif self.path == "/api/new-hand":
                self._send_json(session.new_hand())
            elif self.path == "/api/config":
                self._send_json(
                    session.configure(
                        opponent=str(body["opponent"]) if "opponent" in body else None,
                        player_count=int(body["player_count"]) if "player_count" in body else None,
                        starting_stack_bb=(
                            float(body["starting_stack_bb"])
                            if "starting_stack_bb" in body
                            else None
                        ),
                        rake_pct=float(body["rake_pct"]) if "rake_pct" in body else None,
                        tournament_id=(
                            str(body["tournament_id"]) if "tournament_id" in body else None
                        ),
                        pace=float(body["pace"]) if "pace" in body else None,
                        show_all_hands=(
                            bool(body["show_all_hands"]) if "show_all_hands" in body else None
                        ),
                        reset_stats=bool(body.get("reset_stats", False)),
                    )
                )
            else:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return _Handler


def serve_app(
    host: str = "0.0.0.0",  # noqa: S104
    port: int = 8765,
    opponent: str = "equity_gto",
    player_count: int = 2,
    starting_stack_bb: float = 25.0,
    rake_pct: float = 0.0,
    tournament_id: str = "none",
    pace: float = 1.0,
    seed: int = 42,
) -> None:
    """Start the cross-platform (Android + Linux) animated PWA poker table server."""
    session = GameSession(
        opponent_spec=opponent,
        player_count=player_count,
        starting_stack_bb=starting_stack_bb,
        rake_pct=rake_pct,
        tournament_id=tournament_id,
        pace=pace,
        seed=seed,
    )
    server = ThreadingHTTPServer((host, port), make_handler(session))
    lan = _lan_ip()
    sys.stdout.write(f"LLM Hold 'em 34j Web UI running (opponent: {opponent})\n")
    sys.stdout.write(f"  Linux local : http://127.0.0.1:{port}\n")
    if lan and host == "0.0.0.0":  # noqa: S104
        sys.stdout.write(f"  Android LAN : http://{lan}:{port}\n")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
