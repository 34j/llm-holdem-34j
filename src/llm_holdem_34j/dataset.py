"""Dataset generation (2-6p cash, rake, opponent HUD, tournaments) and JSONL I/O."""

from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from llm_holdem_34j.bots import (
    AllInManiacBot,
    Bot,
    CallingStationBot,
    EquityGTOBot,
    LooseAggressiveBot,
    NitBot,
    RandomBot,
)
from llm_holdem_34j.engine import HoldemHand
from llm_holdem_34j.tournament import (
    TOURNAMENT_STRUCTURES,
    OpponentStats,
    SessionHUD,
    TournamentClock,
)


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
    """Sample stacks spanning short Spin & Go (4 BB) through deep cash (200 BB)."""
    regime = rng.random()
    if regime < 0.25:
        return tuple(round(rng.uniform(4.0, 18.0), 1) for _ in range(player_count))
    if regime < 0.60:
        return tuple(round(rng.uniform(18.0, 60.0), 1) for _ in range(player_count))
    return tuple(round(rng.uniform(60.0, 200.0), 1) for _ in range(player_count))


def _generate_chunk(
    args: tuple[int, int, int, tuple[int, ...], float, bool],
) -> list[DecisionRecord]:
    num_decisions, seed, mc_samples, player_counts, min_ev_spread, show_progress = args
    rng = random.Random(seed)
    teacher_greedy = EquityGTOBot(mc_samples=mc_samples, temperature=0.0, seed=seed)
    teacher_mixed = EquityGTOBot(mc_samples=mc_samples, temperature=0.16, seed=seed + 1)

    def _make_pool(s: int) -> list[Bot]:
        return [
            teacher_mixed,
            CallingStationBot(seed=s + 2),
            LooseAggressiveBot(seed=s + 3),
            RandomBot(seed=s + 4),
            AllInManiacBot(seed=s + 5),
            NitBot(seed=s + 6),
        ]

    records: list[DecisionRecord] = []
    pbar = tqdm(total=num_decisions, desc="Generating decisions", disable=not show_progress)
    session_idx = 0

    while len(records) < num_decisions:
        session_idx += 1
        player_count = rng.choice(player_counts)
        pool = _make_pool(seed + session_idx * 17)
        seat_bots: list[Bot] = [
            teacher_mixed if (idx == 0 or rng.random() < 0.45) else rng.choice(pool)
            for idx in range(player_count)
        ]
        rng.shuffle(seat_bots)

        # Session mode: 45% cash (half 5% rake), 30% tournament (struct 1/2), 25% HU/Spin
        mode_r = rng.random()
        tourn_clock: TournamentClock | None = None
        rake_pct = 0.0
        rake_cap_bb = 3.0
        if mode_r < 0.30:
            struct = rng.choice(list(TOURNAMENT_STRUCTURES.values()))
            pace = rng.choice((0.5, 1.0, 2.0))
            tourn_clock = TournamentClock(
                structure=struct,
                pace=pace,
                elapsed_sec=rng.uniform(
                    0.0, struct.level_duration_sec * (len(struct.blind_schedule) - 2)
                ),
            )
            tourn_stacks_chips = [
                max(
                    tourn_clock.current_bb * 2,
                    round(struct.initial_stack_chips * rng.uniform(0.3, 2.2)),
                )
                for _ in range(player_count)
            ]
        elif mode_r < 0.65:
            rake_pct = 0.05 if rng.random() < 0.65 else 0.0
            rake_cap_bb = rng.choice((2.0, 3.0, 5.0))
            tourn_stacks_chips = []
        else:
            tourn_stacks_chips = []

        # Run a multi-hand mini-session (8-20 hands) so SessionHUD accumulates real opponent stats
        hud = SessionHUD()
        use_hud = rng.random() < 0.75
        n_session_hands = rng.randint(8, 18)

        for hand_id in range(n_session_hands):
            if len(records) >= num_decisions:
                break

            if tourn_clock is not None:
                tourn_clock.on_new_hand()
                bb_chips = max(1, tourn_clock.current_bb)
                stacks = tuple(max(2.0, round(chips / bb_chips, 1)) for chips in tourn_stacks_chips)
                tourn_tag = tourn_clock.prompt_tag()
            else:
                stacks = _sample_stacks(rng, player_count)
                tourn_tag = ""

            seat_hud: dict[int, OpponentStats] = (
                {i: hud.get(f"seat_{i}") for i in range(player_count)} if use_hud else {}
            )
            hand = HoldemHand(
                starting_stacks_bb=stacks,
                rake_pct=rake_pct,
                rake_cap_bb=rake_cap_bb,
                tournament_tag=tourn_tag,
                seat_hud=seat_hud,
            )

            while not hand.is_over and len(records) < num_decisions:
                actor = hand.actor_index
                bot = seat_bots[actor]
                street = hand.street_index

                if bot is teacher_mixed or rng.random() < 0.30:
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
                                street=street,
                            )
                        )
                        pbar.update(1)

                prior_raises = sum(
                    1
                    for rec in hand.history
                    if rec.street_idx == street and rec.action.kind in {"b", "r", "a"}
                )
                applied, _ = hand.apply(bot.act(hand))
                hud.record(f"seat_{actor}", hand_id, street, applied.kind)
                if tourn_clock is not None:
                    tourn_clock.on_action(street, applied.kind, is_reraise=prior_raises >= 1)

    pbar.close()
    return records


def generate_dataset(
    num_decisions: int = 10_000,
    seed: int = 42,
    mc_samples: int = 48,
    three_handed_ratio: float = 0.65,
    min_ev_spread: float = 0.0,
    workers: int = 1,
    player_counts: tuple[int, ...] = (2, 3, 4, 5, 6),
    *,
    show_progress: bool = True,
) -> list[DecisionRecord]:
    """Generate SpinGPT-formatted 2-6p decisions (cash, rake, HUD, tournaments)."""
    _ = three_handed_ratio
    if workers <= 1 or num_decisions < 200:
        return _generate_chunk((
            num_decisions,
            seed,
            mc_samples,
            player_counts,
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
            player_counts,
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
    mc_samples: int = 48,
    three_handed_ratio: float = 0.65,
    *,
    show_progress: bool = True,
) -> list[DecisionRecord]:
    """Collect on-policy decisions visited by ``policy_bot``, labeled by EquityGTOBot."""
    _ = three_handed_ratio
    rng = random.Random(seed)
    teacher = EquityGTOBot(mc_samples=mc_samples, temperature=0.0, seed=seed)
    opponents: list[Bot] = [
        EquityGTOBot(mc_samples=mc_samples, temperature=0.15, seed=seed + 1),
        CallingStationBot(seed=seed + 2),
        LooseAggressiveBot(seed=seed + 3),
        RandomBot(seed=seed + 4),
        AllInManiacBot(seed=seed + 5),
        NitBot(seed=seed + 6),
    ]

    records: list[DecisionRecord] = []
    pbar = tqdm(total=num_decisions, desc="DAgger on-policy collection", disable=not show_progress)

    while len(records) < num_decisions:
        player_count = rng.choice((2, 3, 4, 5, 6))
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
