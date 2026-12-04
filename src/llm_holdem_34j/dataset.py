"""Dataset generation and JSONL I/O for SpinGPT-style SFT and GRPO training."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from llm_holdem_34j.bots import Bot, CallingStationBot, EquityGTOBot, LooseAggressiveBot, RandomBot
from llm_holdem_34j.engine import HoldemHand


@dataclass(slots=True)
class DecisionRecord:
    """One poker decision point with expert action and verifiable EV metadata."""

    prompt: str
    completion: str
    action_evs: dict[str, float]
    legal_kinds: list[str]
    min_bet_bb: float | None
    max_bet_bb: float | None
    pot_bb: float
    player_count: int
    street: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionRecord:
        """Deserialize from a dictionary."""
        return cls(
            prompt=str(data["prompt"]),
            completion=str(data["completion"]),
            action_evs={str(k): float(v) for k, v in data["action_evs"].items()},
            legal_kinds=[str(k) for k in data["legal_kinds"]],
            min_bet_bb=float(data["min_bet_bb"]) if data.get("min_bet_bb") is not None else None,
            max_bet_bb=float(data["max_bet_bb"]) if data.get("max_bet_bb") is not None else None,
            pot_bb=float(data["pot_bb"]),
            player_count=int(data["player_count"]),
            street=int(data["street"]),
        )


def _sample_stacks(rng: random.Random, player_count: int) -> tuple[float, ...]:
    """Sample Spin & Go style stack depths (3 BB to 45 BB, centered around 25 BB)."""
    regime = rng.random()
    if regime < 0.45:
        # Classic Spin & Go 25 BB starting or mid-game stacks
        return tuple(round(rng.uniform(12.0, 35.0), 1) for _ in range(player_count))
    if regime < 0.75:
        # Short-stack push/fold / late-stage Spin & Go
        return tuple(round(rng.uniform(4.0, 15.0), 1) for _ in range(player_count))
    # Deeper stacks (30–60 BB)
    return tuple(round(rng.uniform(25.0, 60.0), 1) for _ in range(player_count))


def generate_dataset(
    num_decisions: int = 10_000,
    seed: int = 42,
    mc_samples: int = 32,
    three_handed_ratio: float = 0.65,
    show_progress: bool = True,
) -> list[DecisionRecord]:
    """Generate SpinGPT-formatted decisions with per-action EV annotations.

    Simulates a mix of 3-player Spin & Go and 2-player Heads-Up hands where
    the teacher (`EquityGTOBot`) plays against itself and diverse archetypes
    so the dataset covers realistic human-like lines as well as GTO spots.
    """
    rng = random.Random(seed)
    teacher_greedy = EquityGTOBot(mc_samples=mc_samples, temperature=0.0, seed=seed)
    teacher_mixed = EquityGTOBot(mc_samples=mc_samples, temperature=0.18, seed=seed + 1)
    opponents: list[Bot] = [
        teacher_mixed,
        CallingStationBot(seed=seed + 2),
        LooseAggressiveBot(seed=seed + 3),
        RandomBot(seed=seed + 4),
    ]

    records: list[DecisionRecord] = []
    pbar = tqdm(total=num_decisions, desc="Generating decisions", disable=not show_progress)

    while len(records) < num_decisions:
        player_count = 3 if rng.random() < three_handed_ratio else 2
        stacks = _sample_stacks(rng, player_count)
        hand = HoldemHand(starting_stacks_bb=stacks)

        # Assign table seats: at least one seat is the teacher, others mix teacher & archetypes
        seat_bots: list[Bot] = []
        for idx in range(player_count):
            if idx == 0 or rng.random() < 0.65:
                seat_bots.append(teacher_mixed)
            else:
                seat_bots.append(rng.choice(opponents))
        rng.shuffle(seat_bots)

        while not hand.is_over and len(records) < num_decisions:
            actor = hand.actor_index
            bot = seat_bots[actor]

            # Record decisions whenever the teacher (or 35% of opponent spots, labeled by teacher) acts
            should_record = bot is teacher_mixed or rng.random() < 0.35
            if should_record:
                legal = hand.legal_info()
                evs = teacher_greedy.evaluate_actions(hand)
                best_action_str = max(evs, key=lambda k: evs[k])
                records.append(
                    DecisionRecord(
                        prompt=hand.format_prompt(actor),
                        completion=best_action_str,
                        action_evs=evs,
                        legal_kinds=sorted(legal.legal_kinds()),
                        min_bet_bb=legal.min_bet_or_raise_bb,
                        max_bet_bb=legal.max_bet_or_raise_bb,
                        pot_bb=round(legal.pot_bb, 1),
                        player_count=player_count,
                        street=hand.street_index,
                    )
                )
                pbar.update(1)

            action = bot.act(hand)
            hand.apply(action)

    pbar.close()
    return records


def save_jsonl(records: list[DecisionRecord], path: str | Path) -> Path:
    """Write decision records to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: str | Path) -> list[DecisionRecord]:
    """Load decision records from a JSONL file."""
    in_path = Path(path)
    records: list[DecisionRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(DecisionRecord.from_dict(json.loads(stripped)))
    return records
