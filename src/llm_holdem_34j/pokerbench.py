"""Convert Hugging Face RZ412/PokerBench (6-max 100 BB GTO solver) to SpinGPT format."""

from __future__ import annotations

import re
from typing import Any

from llm_holdem_34j.dataset import DecisionRecord
from llm_holdem_34j.engine import format_bb

_RANK_WORD: dict[str, str] = {
    "ace": "A",
    "king": "K",
    "queen": "Q",
    "jack": "J",
    "ten": "T",
    "nine": "9",
    "eight": "8",
    "seven": "7",
    "six": "6",
    "five": "5",
    "four": "4",
    "three": "3",
    "two": "2",
    "deuce": "2",
}
_SUIT_WORD: dict[str, str] = {
    "spade": "s",
    "spades": "s",
    "heart": "h",
    "hearts": "h",
    "diamond": "d",
    "diamonds": "d",
    "club": "c",
    "clubs": "c",
}
_CARD_RE = re.compile(
    r"\b(Ace|King|Queen|Jack|Ten|Nine|Eight|Seven|Six|Five|Four|Three|Two|Deuce)\s+of\s+"
    r"(Spades?|Hearts?|Diamonds?|Clubs?)\b",
    re.IGNORECASE,
)
_POS_RE = re.compile(r"your position is\s+(UTG|HJ|CO|BTN|SB|BB)\b", re.IGNORECASE)
_HOLDING_RE = re.compile(r"your holding is\s*\[([^\]]+)\]", re.IGNORECASE)
_POT_RE = re.compile(r"current pot size is\s+([0-9]+(?:\.[0-9]+)?)\s*chips", re.IGNORECASE)
_ACT_RE = re.compile(
    r"\b(UTG|HJ|CO|BTN|SB|BB)\s+(fold|check|call|bet|raise|all[- ]?in)"
    r"(?:\s+([0-9]+(?:\.[0-9]+)?))?",
    re.IGNORECASE,
)
_OUT_RE = re.compile(
    r"^\s*(fold|check|call|bet|raise|all[- ]?in)(?:\s+([0-9]+(?:\.[0-9]+)?))?",
    re.IGNORECASE,
)

_SIX_MAX_POS: tuple[str, ...] = ("SB", "BB", "UTG", "HJ", "CO", "BTN")


def _parse_cards(text: str) -> str:
    return "".join(
        _RANK_WORD[m.group(1).lower()] + _SUIT_WORD[m.group(2).lower()]
        for m in _CARD_RE.finditer(text)
    )


def _format_pb_action(verb: str, amt: str | None) -> str:
    v = verb.lower().replace("-", "").replace(" ", "")
    if v == "fold":
        return "f"
    if v == "check":
        return "x"
    if v == "call":
        return "c"
    if v == "allin":
        return "a"
    if v == "bet" and amt is not None:
        val = float(amt)
        return "a" if val >= 99.5 else f"b{format_bb(val)}"
    if v == "raise" and amt is not None:
        val = float(amt)
        return "a" if val >= 99.5 else f"r{format_bb(val)}"
    return "x"


def _parse_street_actions(sentence: str, hero_pos: str) -> str:
    tokens: list[str] = []
    for m in _ACT_RE.finditer(sentence):
        pos = m.group(1).upper()
        who = "H" if pos == hero_pos else pos
        act = _format_pb_action(m.group(2), m.group(3))
        tokens.append(f"{who} {act}")
    return ",".join(tokens)


def convert_pokerbench_row(row: dict[str, Any]) -> DecisionRecord | None:
    """Convert one ``RZ412/PokerBench`` row into a SpinGPT ``DecisionRecord``."""
    instr = str(row.get("instruction", ""))
    out_raw = str(row.get("output", "")).strip()

    pos_m = _POS_RE.search(instr)
    hold_m = _HOLDING_RE.search(instr)
    out_m = _OUT_RE.match(out_raw)
    if not pos_m or not hold_m or not out_m:
        return None

    hero_pos = pos_m.group(1).upper()
    hand_cards = _parse_cards(hold_m.group(1))
    if len(hand_cards) != 4:
        return None

    completion = _format_pb_action(out_m.group(1), out_m.group(2))
    pot_m = _POT_RE.search(instr)
    pot_bb = round(float(pot_m.group(1)), 1) if pot_m else 1.5

    stack_parts = ["H=100.0"] + [f"{p}=100.0" for p in _SIX_MAX_POS if p != hero_pos]
    segments = [f"pos:H={hero_pos} stacks:{','.join(stack_parts)} hand:{hand_cards}"]

    street = 0
    lines = [ln.strip() for ln in instr.splitlines() if ln.strip()]
    pre_acts = ""
    flop_seg = ""
    turn_seg = ""
    river_seg = ""

    for ln in lines:
        low = ln.lower()
        if low.startswith("before the flop"):
            pre_acts = _parse_street_actions(ln, hero_pos)
        elif low.startswith("the flop comes"):
            street = 1
            bc = _parse_cards(ln)
            acts = _parse_street_actions(ln, hero_pos)
            flop_seg = f"flop:{bc} {acts}".strip()
        elif low.startswith("the turn comes"):
            street = 2
            bc = _parse_cards(ln)
            acts = _parse_street_actions(ln, hero_pos)
            turn_seg = f"turn:{bc} {acts}".strip()
        elif low.startswith("the river comes"):
            street = 3
            bc = _parse_cards(ln)
            acts = _parse_street_actions(ln, hero_pos)
            river_seg = f"river:{bc} {acts}".strip()

    segments.append(f"pre:{pre_acts}")
    if flop_seg:
        segments.append(flop_seg)
    if turn_seg:
        segments.append(turn_seg)
    if river_seg:
        segments.append(river_seg)

    prompt = " | ".join(segments) + " H:"
    comp_kind = completion[0]
    legal_kinds = (
        ["a", "c", "f", "r"] if comp_kind in {"f", "c", "r"} else ["a", "b", "x"]
    )
    if comp_kind not in legal_kinds:
        legal_kinds.append(comp_kind)

    return DecisionRecord(
        prompt=prompt,
        completion=completion,
        action_evs={completion: 1.0},
        legal_kinds=sorted(legal_kinds),
        min_bet_bb=1.0,
        max_bet_bb=100.0,
        pot_bb=pot_bb,
        player_count=6,
        street=street,
    )


def load_pokerbench_records(
    split: str = "train",
    max_examples: int | None = None,
    seed: int = 42,
) -> list[DecisionRecord]:
    """Load and convert ``RZ412/PokerBench`` records from Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset("RZ412/PokerBench", split=split)
    if max_examples is not None and max_examples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_examples))

    records: list[DecisionRecord] = []
    for row in ds:
        rec = convert_pokerbench_row(dict(row))
        if rec is not None:
            records.append(rec)
    return records
