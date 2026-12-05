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
    """Stateful interactive 2-6p Texas Hold'em table with rake, HUD, and tournament modes."""

    opponent_spec: str = "equity_gto"
    player_count: int = 2
    starting_stack_bb: float = 25.0
    rake_pct: float = 0.0
    rake_cap_bb: float = 3.0
    tournament_id: str = "none"
    pace: float = 1.0
    seed: int = 42
    _bot_cache: dict[str, Bot] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _hud: SessionHUD = field(default_factory=SessionHUD, repr=False)
    _tourn_clock: TournamentClock | None = field(default=None, repr=False)
    _tourn_stacks_chips: list[int] = field(default_factory=list, repr=False)
    hand_number: int = 0
    total_bb: float = 0.0
    hero_seat: int = 0
    hand: HoldemHand | None = None
    event_log: list[str] = field(default_factory=list)
    recent_actions: list[dict[str, Any]] = field(default_factory=list)
    last_llm_prompt: str = ""
    last_llm_action: str = ""

    def __post_init__(self) -> None:
        """Initialize opponent bot, optional tournament clock, and deal the first hand."""
        self._get_bot(self.opponent_spec)
        self._init_tournament()
        self.new_hand()

    def _init_tournament(self) -> None:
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
        reset_stats: bool = False,
    ) -> dict[str, Any]:
        """Update table settings (2-6p, rake, tournament structure/pace) and deal a fresh hand."""
        with self._lock:
            if opponent is not None and opponent.strip():
                self.opponent_spec = opponent.strip()
                self._get_bot(self.opponent_spec)
            if player_count is not None and 2 <= player_count <= 6:
                self.player_count = player_count
            if starting_stack_bb is not None and starting_stack_bb >= 4.0:
                self.starting_stack_bb = round(float(starting_stack_bb), 1)
            if rake_pct is not None and 0.0 <= rake_pct <= 0.2:
                self.rake_pct = float(rake_pct)
            if pace is not None and pace in {0.5, 1.0, 2.0}:
                self.pace = float(pace)
            if tournament_id is not None:
                self.tournament_id = tournament_id
                self._init_tournament()
            elif self._tourn_clock is not None:
                self._tourn_clock.pace = self.pace
                if len(self._tourn_stacks_chips) != self.player_count:
                    self._init_tournament()
            if reset_stats:
                self.hand_number = 0
                self.total_bb = 0.0
                self._hud = SessionHUD()
                self._init_tournament()
            self._start_new_hand_unlocked()
            return self._snapshot_unlocked()

    def new_hand(self) -> dict[str, Any]:
        """Deal the next hand, rotating hero's seat."""
        with self._lock:
            self._start_new_hand_unlocked()
            return self._snapshot_unlocked()

    def _start_new_hand_unlocked(self) -> None:
        self.hand_number += 1
        self.hero_seat = (self.hand_number - 1) % self.player_count
        self.recent_actions = []

        tourn_tag = ""
        if self._tourn_clock is not None:
            self._tourn_clock.on_new_hand()
            bb_chips = max(1, self._tourn_clock.current_bb)
            stacks = tuple(max(2.0, round(ch / bb_chips, 1)) for ch in self._tourn_stacks_chips)
            tourn_tag = self._tourn_clock.prompt_tag()
        else:
            stacks = tuple(self.starting_stack_bb for _ in range(self.player_count))

        seat_hud: dict[int, OpponentStats] = {
            idx: self._hud.get("hero" if idx == self.hero_seat else f"bot_{idx}")
            for idx in range(self.player_count)
        }
        self.hand = HoldemHand(
            starting_stacks_bb=stacks,
            rake_pct=self.rake_pct if self._tourn_clock is None else 0.0,
            rake_cap_bb=self.rake_cap_bb,
            tournament_tag=tourn_tag,
            seat_hud=seat_hud,
        )
        self.event_log = [
            (
                f"Hand #{self.hand_number} ({self.player_count}p) "
                f"- You are {self.hand.positions[self.hero_seat]}"
            )
        ]
        self.last_llm_prompt = ""
        self.last_llm_action = ""
        self._advance_bots_unlocked()

    def _advance_bots_unlocked(self) -> None:
        if self.hand is None:
            return
        bot = self._get_bot(self.opponent_spec)
        while not self.hand.is_over and self.hand.actor_index != self.hero_seat:
            actor = self.hand.actor_index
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
            self._hud.record(f"bot_{actor}", self.hand_number, street, applied.kind)
            if self._tourn_clock is not None:
                self._tourn_clock.on_action(street, applied.kind, is_reraise=prior_raises >= 1)

            self.last_llm_prompt = prompt
            self.last_llm_action = applied.to_str()
            self.recent_actions.append({
                "seat": actor,
                "position": pos,
                "name": bot.name,
                "kind": applied.kind,
                "action": applied.to_str(),
                "callout": _action_callout(applied),
                "street": STREET_NAMES[street],
                "pot_bb": round(chips_to_bb(self.hand.state.total_pot_amount), 1),
                "aggressive": applied.kind in {"b", "r", "a"},
            })
            note = "" if was_legal else f" (sanitized from {raw_act.to_str()})"
            self.event_log.append(f"{pos} ({bot.name}): {applied.to_str()}{note}")

        if self.hand.is_over:
            payoffs = self.hand.payoffs_bb()
            hero_pay = payoffs[self.hero_seat]
            self.total_bb = round(self.total_bb + hero_pay, 1)
            if self._tourn_clock is not None:
                bb_chips = self._tourn_clock.current_bb
                for idx, pay_bb in enumerate(payoffs):
                    updated = self._tourn_stacks_chips[idx] + round(pay_bb * bb_chips)
                    # Auto-rebuy busted seats in demo play so table keeps running smoothly
                    self._tourn_stacks_chips[idx] = (
                        updated
                        if updated >= bb_chips
                        else self._tourn_clock.structure.initial_stack_chips
                    )
            self.event_log.append(
                f"Result: You {hero_pay:+.1f} BB (Session: {self.total_bb:+.1f} BB)"
            )

    def submit_action(self, action_str: str) -> dict[str, Any]:
        """Apply hero's action and advance opponents until hero's next turn or showdown."""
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
        bot_name = self._get_bot(self.opponent_spec).name

        players: list[dict[str, Any]] = []
        for idx in range(hand.player_count):
            is_hero = idx == self.hero_seat
            show_cards = is_hero or is_over
            cards = [card_to_str(c) for c in hand.hole_cards(idx)] if show_cards else ["??", "??"]
            hud_obj = self._hud.get("hero" if is_hero else f"bot_{idx}")
            players.append({
                "index": idx,
                "position": hand.positions[idx],
                "is_hero": is_hero,
                "name": "You" if is_hero else bot_name,
                "cards": cards,
                "stack_bb": round(chips_to_bb(st.stacks[idx]), 1),
                "bet_bb": round(chips_to_bb(st.bets[idx]), 1),
                "active": bool(st.statuses[idx]),
                "is_turn": (not is_over) and hand.actor_index == idx,
                "payoff_bb": round(hand.payoffs_bb()[idx], 1) if is_over else None,
                "hud": hud_obj.to_dict(),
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
            "opponent": self.opponent_spec,
            "available_opponents": self.available_opponents(),
            "street": STREET_NAMES[hand.street_index] if not is_over else "showdown",
            "pot_bb": round(chips_to_bb(st.total_pot_amount), 1),
            "board": [card_to_str(c) for c in hand.board_cards],
            "players": players,
            "is_over": is_over,
            "hero_payoff_bb": round(hand.payoffs_bb()[self.hero_seat], 1) if is_over else None,
            "legal": legal_payload,
            "recent_actions": list(self.recent_actions),
            "hero_prompt": hero_prompt,
            "last_llm_prompt": self.last_llm_prompt,
            "last_llm_action": self.last_llm_action,
            "log": self.event_log[-18:],
        }


MANIFEST_JSON: str = json.dumps({
    "name": "LLM Hold 'em 34j",
    "short_name": "LLM Hold'em",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#071a14",
    "theme_color": "#0b3d2e",
    "description": "Play 2-6p No-Limit Texas Hold'em & Tournaments against local LLMs.",
})

# ruff: noqa: E501
INDEX_HTML: str = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no" />
<meta name="theme-color" content="#0b3d2e" />
<link rel="manifest" href="/manifest.json" />
<title>LLM Hold 'em 34j</title>
<style>
  :root {
    --bg: #071611;
    --felt: radial-gradient(ellipse at center, #14634a 0%, #0b3d2e 65%, #07261d 100%);
    --panel: rgba(10, 26, 20, 0.94);
    --border: rgba(255, 255, 255, 0.13);
    --gold: #facc15;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --red: #dc2626;
    --blue: #2563eb;
    --green: #16a34a;
    --amber: #ea580c;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100dvh;
    display: flex; flex-direction: column;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 10px 14px; background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 800; font-size: 1rem; color: var(--gold); }
  .stats { display: flex; gap: 10px; font-size: 0.82rem; color: var(--muted); }
  .stats b { color: var(--text); }
  .controls { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  select, button {
    font: inherit; font-size: 0.82rem; border-radius: 10px; border: 1px solid var(--border);
    background: #102a21; color: var(--text); padding: 6px 8px; cursor: pointer;
  }
  .tourn-bar {
    display: none; justify-content: center; gap: 14px; flex-wrap: wrap;
    background: linear-gradient(90deg, #422006, #713f12, #422006);
    color: #fef08a; font-size: 0.82rem; font-weight: 700; padding: 6px 12px;
    border-bottom: 1px solid rgba(250,204,21,0.35);
  }
  main {
    flex: 1; display: flex; flex-direction: column; align-items: center;
    justify-content: space-between; padding: 10px; gap: 10px;
    max-width: 820px; width: 100%; margin: 0 auto;
  }
  .table {
    width: 100%; flex: 1; min-height: 360px; border-radius: 32px;
    background: var(--felt); border: 4px solid #1f4f3e;
    box-shadow: inset 0 0 42px rgba(0,0,0,0.48), 0 12px 32px rgba(0,0,0,0.5);
    padding: 14px; display: flex; flex-direction: column; justify-content: space-between;
    gap: 12px; position: relative;
  }
  .opponents {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
    gap: 8px; width: 100%;
  }
  .seat {
    position: relative; background: rgba(6, 20, 15, 0.78); border: 1.5px solid var(--border);
    border-radius: 14px; padding: 8px 10px; text-align: center;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
  }
  .seat.turn { border-color: var(--gold); box-shadow: 0 0 16px rgba(250,204,21,0.4); }
  .seat.acting-bet {
    border-color: #fb923c !important;
    box-shadow: 0 0 24px rgba(251,146,60,0.85) !important;
    transform: translateY(-4px) scale(1.03);
  }
  .seat.acting-soft {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 18px rgba(56,189,248,0.65) !important;
    transform: translateY(-2px);
  }
  .seat.folded { opacity: 0.42; }
  .callout-badge {
    position: absolute; top: -14px; left: 50%; transform: translateX(-50%);
    padding: 3px 10px; border-radius: 999px; font-weight: 900; font-size: 0.76rem;
    white-space: nowrap; z-index: 10; box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    animation: popIn 0.28s cubic-bezier(0.2, 1.4, 0.4, 1);
  }
  .callout-aggr { background: linear-gradient(135deg, #f97316, #dc2626); color: #fff; }
  .callout-call { background: #2563eb; color: #fff; }
  .callout-fold { background: #475569; color: #e2e8f0; }
  @keyframes popIn {
    0% { opacity: 0; transform: translate(-50%, 8px) scale(0.7); }
    100% { opacity: 1; transform: translate(-50%, 0) scale(1); }
  }
  @keyframes potPulse {
    0% { transform: scale(1); }
    45% { transform: scale(1.14); background: rgba(234,88,12,0.75); }
    100% { transform: scale(1); }
  }
  .pot-pulse { animation: potPulse 0.45s ease; }
  .seat-head { display: flex; justify-content: center; gap: 5px; align-items: center; font-size: 0.78rem; }
  .pos-badge {
    background: var(--gold); color: #111; font-weight: 800; font-size: 0.68rem;
    padding: 1px 6px; border-radius: 999px;
  }
  .hud-pill { font-size: 0.66rem; color: #94a3b8; margin-top: 2px; }
  .stack { font-size: 0.8rem; color: #cbd5e1; margin-top: 3px; font-weight: 700; }
  .bet-pill {
    display: inline-block; margin-top: 4px; font-size: 0.74rem; font-weight: 800;
    background: rgba(250,204,21,0.2); color: var(--gold); padding: 2px 8px; border-radius: 999px;
  }
  .center { text-align: center; display: flex; flex-direction: column; align-items: center; gap: 8px; }
  .pot {
    background: rgba(0,0,0,0.52); border: 1.5px solid rgba(250,204,21,0.55);
    color: var(--gold); font-weight: 800; font-size: 1rem;
    padding: 6px 16px; border-radius: 999px; transition: transform 0.2s;
  }
  .ticker {
    min-height: 24px; font-size: 0.9rem; font-weight: 800; color: #fde68a;
    text-shadow: 0 2px 6px rgba(0,0,0,0.6);
  }
  .cards { display: flex; gap: 6px; justify-content: center; min-height: 54px; align-items: center; }
  .card {
    width: 40px; height: 56px; border-radius: 7px; background: #fff; color: #111;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-weight: 800; font-size: 1rem; line-height: 1; box-shadow: 0 3px 8px rgba(0,0,0,0.42);
  }
  .card.red { color: var(--red); }
  .card.back {
    background: repeating-linear-gradient(45deg, #1e3a8a, #1e3a8a 6px, #1d4ed8 6px, #1d4ed8 12px);
    color: transparent; border: 2px solid #cbd5e1;
  }
  .hero-area { display: flex; justify-content: center; }
  .facing-alert {
    text-align: center; font-weight: 800; font-size: 0.88rem; color: #fed7aa;
    background: rgba(234,88,12,0.28); border: 1px solid rgba(251,146,60,0.6);
    padding: 6px 10px; border-radius: 10px;
  }
  .banner {
    text-align: center; font-weight: 800; font-size: 1rem; padding: 8px 14px;
    border-radius: 12px; background: rgba(0,0,0,0.6);
  }
  .banner.win { color: #4ade80; }
  .banner.lose { color: #f87171; }
  .action-bar {
    width: 100%; background: var(--panel); border: 1px solid var(--border);
    border-radius: 18px; padding: 12px; display: flex; flex-direction: column; gap: 10px;
  }
  .btn-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .btn-act {
    padding: 13px 8px; font-weight: 800; font-size: 0.95rem; border: none;
    border-radius: 12px; color: #fff;
  }
  .btn-fold { background: #7f1d1d; }
  .btn-call { background: var(--blue); }
  .btn-raise { background: var(--green); }
  .btn-allin { background: var(--amber); }
  .btn-next {
    background: var(--gold); color: #111; width: 100%; padding: 14px;
    font-weight: 800; border: none; border-radius: 12px; font-size: 1rem;
  }
  .btn-act:disabled { opacity: 0.35; cursor: not-allowed; }
  .sizing { display: flex; flex-direction: column; gap: 6px; }
  .presets { display: flex; gap: 6px; flex-wrap: wrap; }
  .presets button { flex: 1; font-size: 0.78rem; padding: 6px 4px; background: #14362a; }
  .slider-row { display: flex; align-items: center; gap: 10px; }
  input[type=range] { flex: 1; accent-color: var(--gold); }
  details {
    width: 100%; background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 8px 12px; font-size: 0.8rem; color: var(--muted);
  }
  summary { cursor: pointer; font-weight: 700; color: var(--text); }
  pre { white-space: pre-wrap; word-break: break-word; margin: 6px 0 0; font-size: 0.74rem; color: #cbd5e1; }
</style>
</head>
<body>
<header>
  <div class="brand">♠ LLM Hold 'em 34j</div>
  <div class="stats">
    <span>Hands: <b id="st-hands">0</b></span>
    <span>Net: <b id="st-net">0.0 BB</b></span>
    <span>Rate: <b id="st-rate">0.0 BB/100</b></span>
  </div>
  <div class="controls">
    <select id="sel-opp" title="Opponent"></select>
    <select id="sel-players" title="Players">
      <option value="2">2p HU</option>
      <option value="3">3p</option>
      <option value="4">4p</option>
      <option value="5">5p</option>
      <option value="6">6p Max</option>
    </select>
    <select id="sel-mode" title="Cash or Tournament">
      <option value="none">Cash 0% Rake</option>
      <option value="rake5">Cash 5% Rake</option>
      <option value="turbo_4k_5m">Tourn: 4k / 5m</option>
      <option value="deep_30k_3m">Tourn: 30k / 3m</option>
    </select>
    <select id="sel-pace" title="Tournament Pace">
      <option value="0.5">0.5x</option>
      <option value="1.0" selected>1x</option>
      <option value="2.0">2x</option>
    </select>
    <button id="btn-reset" title="Reset session">Reset</button>
  </div>
</header>

<div class="tourn-bar" id="tourn-bar"></div>

<main>
  <section class="table">
    <div class="opponents" id="opponents"></div>
    <div class="center">
      <div class="pot" id="pot">Pot: 0.0 BB · PRE</div>
      <div class="ticker" id="ticker"></div>
      <div class="cards" id="board"></div>
      <div id="result-banner" class="banner" style="display:none"></div>
    </div>
    <div class="hero-area" id="hero"></div>
  </section>

  <section class="action-bar" id="action-bar"></section>

  <details>
    <summary>Hand Log & SpinGPT Prompt Inspector</summary>
    <pre id="log-box"></pre>
    <pre id="prompt-box"></pre>
  </details>
</main>

<script>
const SUITS = { s: ["♠", false], h: ["♥", true], d: ["♦", true], c: ["♣", false] };
let currentState = null;
let animTimer = null;

function renderCard(code) {
  if (!code || code === "??") return `<div class="card back">??</div>`;
  const rank = code.slice(0, -1), s = code.slice(-1);
  const [sym, isRed] = SUITS[s] || ["?", false];
  return `<div class="card ${isRed ? "red" : ""}"><span>${rank}</span><span>${sym}</span></div>`;
}

function renderSeat(p, activeCallout = null) {
  const isActing = activeCallout && activeCallout.seat === p.index;
  const actCls = isActing ? (activeCallout.aggressive ? "acting-bet" : "acting-soft") : "";
  const cls = ["seat", p.is_turn ? "turn" : "", !p.active ? "folded" : "", actCls].join(" ");
  let calloutHtml = "";
  if (isActing) {
    const cCls = activeCallout.aggressive ? "callout-aggr" : (activeCallout.kind === "f" ? "callout-fold" : "callout-call");
    calloutHtml = `<div class="callout-badge ${cCls}">${activeCallout.callout}</div>`;
  }
  const hud = p.hud && p.hud.hands > 0 ? `<div class="hud-pill">VPIP ${p.hud.vpip}% · PFR ${p.hud.pfr}% · Shove ${p.hud.shove}% (${p.hud.hands})</div>` : "";
  const bet = p.bet_bb > 0 ? `<div class="bet-pill">In: ${p.bet_bb.toFixed(1)} BB</div>` : "";
  const pay = p.payoff_bb !== null ? `<div class="bet-pill">${p.payoff_bb >= 0 ? "+" : ""}${p.payoff_bb.toFixed(1)} BB</div>` : "";
  return `
    <div class="${cls}" id="seat-${p.index}">
      ${calloutHtml}
      <div class="seat-head"><span class="pos-badge">${p.position}</span><b>${p.name}</b></div>
      ${hud}
      <div class="cards" style="margin-top:5px">${p.cards.map(renderCard).join("")}</div>
      <div class="stack">${p.stack_bb.toFixed(1)} BB</div>
      ${bet}${pay}
    </div>`;
}

async function api(path, body = null) {
  if (animTimer) { clearTimeout(animTimer); animTimer = null; }
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const res = await fetch(path, opts);
  currentState = await res.json();
  playWithAnimations(currentState);
}

function playWithAnimations(s) {
  const actions = s.recent_actions || [];
  if (!actions.length) {
    render(s, null, "");
    return;
  }
  let idx = 0;
  function step() {
    const a = actions[idx];
    const msg = `${a.position} (${a.name}) → ${a.callout}`;
    render(s, a, msg, idx < actions.length - 1);
    if (a.aggressive) {
      const potEl = document.getElementById("pot");
      potEl.classList.remove("pot-pulse");
      void potEl.offsetWidth;
      potEl.classList.add("pot-pulse");
    }
    idx += 1;
    if (idx < actions.length) {
      animTimer = setTimeout(step, 680);
    } else {
      animTimer = setTimeout(() => render(s, a, msg, false), 150);
    }
  }
  step();
}

function render(s, activeCallout = null, tickerMsg = "", animating = false) {
  document.getElementById("st-hands").textContent = s.completed_hands;
  document.getElementById("st-net").textContent = `${s.total_bb >= 0 ? "+" : ""}${s.total_bb.toFixed(1)} BB`;
  document.getElementById("st-rate").textContent = `${s.bb_per_100 >= 0 ? "+" : ""}${s.bb_per_100.toFixed(1)} BB/100`;

  const selOpp = document.getElementById("sel-opp");
  if (selOpp.options.length !== s.available_opponents.length) {
    selOpp.innerHTML = s.available_opponents.map(o => `<option value="${o}">${o}</option>`).join("");
  }
  selOpp.value = s.opponent;
  document.getElementById("sel-players").value = String(s.player_count);
  document.getElementById("sel-mode").value = s.tournament_id !== "none" ? s.tournament_id : (s.rake_pct > 0 ? "rake5" : "none");
  document.getElementById("sel-pace").value = String(s.pace);

  const tBar = document.getElementById("tourn-bar");
  if (s.tournament) {
    const t = s.tournament;
    tBar.style.display = "flex";
    tBar.innerHTML = `<span>🏆 ${t.name}</span><span>Level ${t.level} · BB ${t.bb_chips}</span><span>Next Upgrade: ${t.next_upgrade_sec}s</span><span>Pace ${t.pace}x</span>`;
  } else if (s.rake_pct > 0) {
    tBar.style.display = "flex";
    tBar.innerHTML = `<span>💰 Cash Game · Rake ${(s.rake_pct*100).toFixed(0)}% (cap 3 BB)</span>`;
  } else {
    tBar.style.display = "none";
  }

  const opponents = s.players.filter(p => !p.is_hero);
  const hero = s.players.find(p => p.is_hero);
  document.getElementById("opponents").innerHTML = opponents.map(p => renderSeat(p, activeCallout)).join("");
  document.getElementById("hero").innerHTML = hero ? renderSeat(hero, activeCallout) : "";
  document.getElementById("pot").textContent = `Pot: ${s.pot_bb.toFixed(1)} BB · ${s.street.toUpperCase()}`;
  document.getElementById("ticker").textContent = tickerMsg;
  document.getElementById("board").innerHTML = s.board.length ? s.board.map(renderCard).join("") : `<span style="color:rgba(255,255,255,0.35);font-size:0.85rem">Preflop</span>`;

  const banner = document.getElementById("result-banner");
  if (s.is_over && !animating) {
    const p = s.hero_payoff_bb || 0;
    banner.style.display = "block";
    banner.className = "banner " + (p >= 0 ? "win" : "lose");
    banner.textContent = p > 0 ? `You won +${p.toFixed(1)} BB!` : (p < 0 ? `You lost ${p.toFixed(1)} BB` : "Split Pot (0.0 BB)");
  } else {
    banner.style.display = "none";
  }

  const bar = document.getElementById("action-bar");
  if (animating) {
    bar.innerHTML = `<div style="text-align:center;color:var(--gold);font-weight:700;padding:10px">Opponent acting...</div>`;
  } else if (s.is_over) {
    bar.innerHTML = `<button class="btn-next" onclick="api('/api/new-hand', {})">Deal Next Hand</button>`;
  } else if (s.legal) {
    const L = s.legal;
    const canAggr = L.can_bet || L.can_raise;
    const kind = L.can_raise ? "r" : "b";
    const lo = L.min_bet_or_raise_bb ?? 1.0;
    const hi = L.max_bet_or_raise_bb ?? lo;
    const defAmt = Math.min(hi, Math.max(lo, Math.round((L.can_raise ? lo * 1.5 : L.pot_bb * 0.5) * 10) / 10));
    const callLabel = L.can_check ? "Check" : `Call ${L.call_amount_bb.toFixed(1)}`;
    const callAct = L.can_check ? "x" : "c";
    const aggrLabel = L.can_raise ? "Raise" : "Bet";
    const facingHtml = L.call_amount_bb > 0 ? `<div class="facing-alert">⚡ Opponent bet — ${L.call_amount_bb.toFixed(1)} BB to call</div>` : "";

    bar.innerHTML = `
      ${facingHtml}
      <div class="btn-row">
        <button class="btn-act btn-fold" ${L.can_fold ? "" : "disabled"} onclick="api('/api/action',{action:'f'})">Fold</button>
        <button class="btn-act btn-call" onclick="api('/api/action',{action:'${callAct}'})">${callLabel}</button>
        <button class="btn-act btn-allin" ${canAggr ? "" : "disabled"} onclick="api('/api/action',{action:'a'})">All-In (${L.hero_stack_bb.toFixed(1)})</button>
      </div>
      ${canAggr ? `
      <div class="sizing">
        <div class="presets">
          <button onclick="setAmt(${Math.min(hi, Math.max(lo, Math.round(L.pot_bb*0.33*10)/10))})">1/3 Pot</button>
          <button onclick="setAmt(${Math.min(hi, Math.max(lo, Math.round(L.pot_bb*0.5*10)/10))})">1/2 Pot</button>
          <button onclick="setAmt(${Math.min(hi, Math.max(lo, Math.round(L.pot_bb*0.75*10)/10))})">3/4 Pot</button>
          <button onclick="setAmt(${Math.min(hi, Math.max(lo, Math.round(L.pot_bb*10)/10))})">Pot</button>
        </div>
        <div class="slider-row">
          <input id="amt-slider" type="range" min="${lo}" max="${hi}" step="0.1" value="${defAmt}" oninput="syncAmt(this.value)" />
          <button class="btn-act btn-raise" style="min-width:130px;padding:10px" id="btn-aggr" onclick="submitAggr('${kind}')">${aggrLabel} ${defAmt.toFixed(1)}</button>
        </div>
      </div>` : ""}`;
  }

  document.getElementById("log-box").textContent = s.log.join("\\n");
  const promptLines = [];
  if (s.hero_prompt) promptLines.push("Hero prompt: " + s.hero_prompt);
  if (s.last_llm_prompt) promptLines.push("Last LLM prompt: " + s.last_llm_prompt + " -> " + s.last_llm_action);
  document.getElementById("prompt-box").textContent = promptLines.join("\\n");
}

function setAmt(v) { const sl = document.getElementById("amt-slider"); if (sl) { sl.value = v; syncAmt(v); } }
function syncAmt(v) {
  const btn = document.getElementById("btn-aggr");
  if (btn && currentState?.legal) btn.textContent = `${currentState.legal.can_raise ? "Raise" : "Bet"} ${Number(v).toFixed(1)}`;
}
function submitAggr(kind) {
  const sl = document.getElementById("amt-slider");
  api("/api/action", { action: `${kind}${sl ? Number(sl.value).toFixed(1) : "1.0"}` });
}

document.getElementById("sel-opp").addEventListener("change", e => api("/api/config", { opponent: e.target.value }));
document.getElementById("sel-players").addEventListener("change", e => api("/api/config", { player_count: Number(e.target.value) }));
document.getElementById("sel-mode").addEventListener("change", e => {
  const v = e.target.value;
  if (v === "none") api("/api/config", { tournament_id: "none", rake_pct: 0.0 });
  else if (v === "rake5") api("/api/config", { tournament_id: "none", rake_pct: 0.05 });
  else api("/api/config", { tournament_id: v, rake_pct: 0.0 });
});
document.getElementById("sel-pace").addEventListener("change", e => api("/api/config", { pace: Number(e.target.value) }));
document.getElementById("btn-reset").addEventListener("click", () => api("/api/config", { reset_stats: true }));

api("/api/state");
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
