"""Live Heads-Up 200 BB evaluation client for the public Slumbot API (slumbot.com)."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from llm_holdem_34j.engine import Action, format_bb, parse_action

if TYPE_CHECKING:
    from llm_holdem_34j.bots import Bot

SLUMBOT_HOST = "https://slumbot.com"
SLUMBOT_BB_CHIPS = 100
SLUMBOT_STACK_CHIPS = 20_000
SLUMBOT_STACK_BB = 200.0

_SLUM_ACT_RE = re.compile(r"(b\d+|c|k|f)")


@dataclass(frozen=True, slots=True)
class SlumbotResult:
    """Summary of a live match against Slumbot with 95% CI and two-sided p-value."""

    hero_name: str
    num_hands: int
    bb_per_100: float
    ci95_bb_per_100: float
    deep_stack_cap: bool
    p_value: float = 1.0

    def format_summary(self) -> str:
        """Render a concise Slumbot match summary."""
        mode = "capped-shove" if self.deep_stack_cap else "raw"
        sig = (
            "p<0.001"
            if self.p_value < 0.001
            else (f"p={self.p_value:.3f}" if self.p_value < 0.05 else f"n.s. p={self.p_value:.2f}")
        )
        return (
            f"{self.hero_name} vs Slumbot ({self.num_hands} hands, 200BB HU, {mode}): "
            f"{self.bb_per_100:+.1f} ± {self.ci95_bb_per_100:.1f} BB/100 [{sig}]"
        )


def _post_slumbot(
    endpoint: str,
    payload: dict[str, Any],
    *,
    delay_sec: float = 0.0,
) -> dict[str, Any]:
    if delay_sec > 0.0:
        time.sleep(delay_sec)
    req = urllib.request.Request(  # noqa: S310
        f"{SLUMBOT_HOST}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
        return dict(json.loads(resp.read().decode("utf-8")))


def slumbot_action_to_prompt(
    action_str: str,
    client_pos: int,
    hole_cards: list[str],
    board: list[str],
) -> tuple[str, int, int, int, int]:
    """Convert a Slumbot state into a SpinGPT prompt plus betting context.

    Returns ``(prompt, street_idx, pot_chips, to_call_chips, last_bet_chips)``.
    In Slumbot: ``client_pos == 1`` is BTN/SB (acts first preflop), ``0`` is BB.
    """
    hero_pos = "BTN" if client_pos == 1 else "BB"
    opp_pos = "BB" if client_pos == 1 else "BTN"

    streets_raw = action_str.split("/")
    street_idx = len(streets_raw) - 1
    street_names = ("pre", "flop", "turn", "river")
    street_boards = {
        0: "",
        1: "".join(board[:3]),
        2: board[3] if len(board) >= 4 else "",
        3: board[4] if len(board) >= 5 else "",
    }

    pot_chips = 150  # SB 50 + BB 100
    segments = [f"pos:H={hero_pos} stacks:H=200.0,{opp_pos}=200.0 hand:{''.join(hole_cards)}"]

    to_call_chips = 50
    last_bet_chips = 100
    for s_idx, s_raw in enumerate(streets_raw):
        tokens = _SLUM_ACT_RE.findall(s_raw)
        # Preflop: BTN (1) acts first; Postflop: BB (0) acts first
        actor = 1 if s_idx == 0 else 0
        bets = {0: 100, 1: 50} if s_idx == 0 else {0: 0, 1: 0}
        last_bet_chips = 100 if s_idx == 0 else 0
        rendered: list[str] = []

        for tok in tokens:
            who = "H" if actor == client_pos else opp_pos
            if tok == "f":
                rendered.append(f"{who} f")
            elif tok == "k":
                rendered.append(f"{who} x")
            elif tok == "c":
                diff = max(0, max(bets.values()) - bets[actor])
                bets[actor] += diff
                pot_chips += diff
                rendered.append(f"{who} c")
            elif tok.startswith("b"):
                amt_chips = int(tok[1:])
                diff = max(0, amt_chips - bets[actor])
                bets[actor] = amt_chips
                pot_chips += diff
                if amt_chips >= SLUMBOT_STACK_CHIPS:
                    rendered.append(f"{who} a")
                else:
                    verb = "r" if last_bet_chips > 0 else "b"
                    rendered.append(f"{who} {verb}{format_bb(amt_chips / SLUMBOT_BB_CHIPS)}")
                last_bet_chips = amt_chips
            actor = 1 - actor

        to_call_chips = max(0, max(bets.values()) - bets[client_pos])
        b_tok = street_boards.get(s_idx, "")
        s_name = street_names[min(s_idx, 3)]
        prefix = f"{s_name}:{b_tok}" if b_tok else f"{s_name}:"
        if rendered:
            body = f"{prefix} {','.join(rendered)}" if b_tok else f"{prefix}{','.join(rendered)}"
        else:
            body = prefix
        segments.append(body)

    prompt = " | ".join(segments) + " H:"
    return prompt, street_idx, pot_chips, to_call_chips, last_bet_chips


def action_to_slumbot(
    action: Action | None,
    *,
    pot_chips: int,
    to_call_chips: int,
    last_bet_chips: int,
    deep_stack_cap: bool = True,
) -> str:
    """Translate a SpinGPT Action into a legal Slumbot API action string."""
    if action is None:
        return "k" if to_call_chips == 0 else "f"
    kind = action.kind
    if kind == "f":
        return "k" if to_call_chips == 0 else "f"
    if kind == "x":
        return "k" if to_call_chips == 0 else "c"
    if kind == "c":
        return "c" if to_call_chips > 0 else "k"

    # SpinGPT Section 4.4 deep-stack patch: replace all-in shove at 200 BB with 2/3 pot or 3x raise
    if kind == "a" and deep_stack_cap and pot_chips < 8_000:
        if to_call_chips == 0:
            target = max(SLUMBOT_BB_CHIPS, round(pot_chips * 2 / 3))
        else:
            target = max(last_bet_chips * 2, round(last_bet_chips * 3))
        return f"b{min(SLUMBOT_STACK_CHIPS, target)}"

    if kind == "a":
        return f"b{SLUMBOT_STACK_CHIPS}"

    # Bet / raise
    target_chips = round((action.amount_bb or 2.0) * SLUMBOT_BB_CHIPS)
    min_legal = max(SLUMBOT_BB_CHIPS, last_bet_chips * 2) if to_call_chips > 0 else SLUMBOT_BB_CHIPS
    clamped = min(SLUMBOT_STACK_CHIPS, max(min_legal, target_chips))
    return f"b{clamped}"


def evaluate_slumbot(
    hero: Bot,
    num_hands: int = 100,
    *,
    deep_stack_cap: bool = True,
    request_delay_sec: float = 0.4,
    checkpoint_path: str | Path | None = None,
    show_progress: bool = True,
) -> SlumbotResult:
    """Play ``num_hands`` polite sequential 200 BB HU hands against Slumbot.

    Uses ``request_delay_sec`` between HTTP calls to respect Slumbot's free public
    research server, and optionally checkpoints per-hand payoffs to JSONL for resume.
    """
    from llm_holdem_34j.llm_bot import LLMBot

    token: str | None = None
    payoffs_bb: list[float] = []
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt is not None and ckpt.exists():
        payoffs_bb.extend(
            float(json.loads(line)["payoff_bb"])
            for line in ckpt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    remaining = max(0, num_hands - len(payoffs_bb))
    pbar = tqdm(range(remaining), desc=f"{hero.name} vs Slumbot", disable=not show_progress)

    for _ in pbar:
        resp = _post_slumbot(
            "/api/new_hand",
            {"token": token} if token else {},
            delay_sec=request_delay_sec,
        )
        token = resp.get("token", token)
        while "winnings" not in resp:
            action_str = str(resp.get("action", ""))
            client_pos = int(resp["client_pos"])
            hole = [str(c) for c in resp["hole_cards"]]
            board = [str(c) for c in resp.get("board", [])]
            prompt, _street, pot_c, to_call_c, last_bet_c = slumbot_action_to_prompt(
                action_str,
                client_pos,
                hole,
                board,
            )

            if isinstance(hero, LLMBot):
                raw = hero.predict_batch([prompt], batch_size=1)[0]
                act = parse_action(raw)
            else:
                act = Action("c") if to_call_c > 0 else Action("x")

            slum_act = action_to_slumbot(
                act,
                pot_chips=pot_c,
                to_call_chips=to_call_c,
                last_bet_chips=last_bet_c,
                deep_stack_cap=deep_stack_cap,
            )
            resp = _post_slumbot(
                "/api/act",
                {"token": token, "incr": slum_act},
                delay_sec=request_delay_sec,
            )
            token = resp.get("token", token)

        payoff = float(resp["winnings"]) / SLUMBOT_BB_CHIPS
        payoffs_bb.append(payoff)
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"payoff_bb": payoff}) + "\n")

    mean_bb = sum(payoffs_bb) / len(payoffs_bb) if payoffs_bb else 0.0
    if len(payoffs_bb) > 1:
        var = sum((x - mean_bb) ** 2 for x in payoffs_bb) / (len(payoffs_bb) - 1)
        se = math.sqrt(var / len(payoffs_bb))
    else:
        se = 0.0
    p_val = float(math.erfc(abs(mean_bb / se) / math.sqrt(2.0))) if se > 1e-12 else 1.0
    return SlumbotResult(
        hero_name=hero.name,
        num_hands=len(payoffs_bb),
        bb_per_100=mean_bb * 100.0,
        ci95_bb_per_100=1.96 * se * 100.0,
        deep_stack_cap=deep_stack_cap,
        p_value=p_val,
    )
