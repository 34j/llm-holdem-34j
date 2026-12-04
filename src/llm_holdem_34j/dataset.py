"""Dataset generation and JSONL I/O for SpinGPT-style SFT and GRPO training."""

from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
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
    """Sample Spin & Go style stack depths (4 BB to 60 BB, centered around 25 BB)."""
    regime = rng.random()
    if regime < 0.45:
        return tuple(round(rng.uniform(12.0, 35.0), 1) for _ in range(player_count))
    if regime < 0.75:
        return tuple(round(rng.uniform(4.0, 15.0), 1) for _ in range(player_count))
    return tuple(round(rng.uniform(25.0, 60.0), 1) for _ in range(player_count))


def _generate_chunk(
    args: tuple[int, int, int, float, float, bool],
) -> list[DecisionRecord]:
    num_decisions, seed, mc_samples, three_handed_ratio, min_ev_spread, show_progress = args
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
        hand = HoldemHand(starting_stacks_bb=_sample_stacks(rng, player_count))

        seat_bots: list[Bot] = [
            teacher_mixed if (idx == 0 or rng.random() < 0.65) else rng.choice(opponents)
            for idx in range(player_count)
        ]
        rng.shuffle(seat_bots)

        while not hand.is_over and len(records) < num_decisions:
            actor = hand.actor_index
            bot = seat_bots[actor]

            if bot is teacher_mixed or rng.random() < 0.35:
                legal = hand.legal_info()
                evs = teacher_greedy.evaluate_actions(hand)
                ev_spread = max(evs.values()) - min(evs.values()) if evs else 0.0
                if ev_spread >= min_ev_spread:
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

            hand.apply(bot.act(hand))

    pbar.close()
    return records


def generate_dataset(
    num_decisions: int = 10_000,
    seed: int = 42,
    mc_samples: int = 64,
    three_handed_ratio: float = 0.65,
    min_ev_spread: float = 0.0,
    workers: int = 1,
    *,
    show_progress: bool = True,
) -> list[DecisionRecord]:
    """Generate SpinGPT-formatted decisions with per-action EV annotations."""
    if workers <= 1 or num_decisions < 200:
        return _generate_chunk((
            num_decisions,
            seed,
            mc_samples,
            three_handed_ratio,
            min_ev_spread,
            show_progress,
        ))

    base = num_decisions // workers
    rem = num_decisions % workers
    tasks = [
        (
            base + (1 if i < rem else 0),
            seed + i * 1000,
            mc_samples,
            three_handed_ratio,
            min_ev_spread,
            False,
        )
        for i in range(workers)
        if base + (1 if i < rem else 0) > 0
    ]
    records: list[DecisionRecord] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in tqdm(
            pool.map(_generate_chunk, tasks),
            total=len(tasks),
            desc=f"Generating ({workers} workers)",
            disable=not show_progress,
        ):
            records.extend(chunk)
    return records


def generate_dagger_dataset(
    policy_bot: Bot,
    num_decisions: int = 5_000,
    seed: int = 777,
    mc_samples: int = 64,
    three_handed_ratio: float = 0.65,
    *,
    show_progress: bool = True,
) -> list[DecisionRecord]:
    """Collect on-policy decisions visited by ``policy_bot``, labeled by EquityGTOBot.

    Reduces train/play covariate shift (DAgger) by focusing teacher labels on the
    exact game states reached by the current LLM policy.
    """
    rng = random.Random(seed)
    teacher = EquityGTOBot(mc_samples=mc_samples, temperature=0.0, seed=seed)
    opponents: list[Bot] = [
        EquityGTOBot(mc_samples=mc_samples, temperature=0.15, seed=seed + 1),
        CallingStationBot(seed=seed + 2),
        LooseAggressiveBot(seed=seed + 3),
        RandomBot(seed=seed + 4),
    ]

    records: list[DecisionRecord] = []
    pbar = tqdm(total=num_decisions, desc="DAgger on-policy collection", disable=not show_progress)

    while len(records) < num_decisions:
        player_count = 3 if rng.random() < three_handed_ratio else 2
        hand = HoldemHand(starting_stacks_bb=_sample_stacks(rng, player_count))
        hero_seat = rng.randrange(player_count)
        seat_bots: list[Bot] = [
            policy_bot if idx == hero_seat else rng.choice(opponents) for idx in range(player_count)
        ]

        while not hand.is_over and len(records) < num_decisions:
            actor = hand.actor_index
            if actor == hero_seat:
                legal = hand.legal_info()
                evs = teacher.evaluate_actions(hand)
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
            hand.apply(seat_bots[actor].act(hand))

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
