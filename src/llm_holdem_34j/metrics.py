"""SpinGPT evaluation metrics (offline accuracy/F1/MAE/MAPE and live BB/100)."""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tqdm import tqdm

from llm_holdem_34j.engine import Action, HoldemHand, parse_action
from llm_holdem_34j.tournament import SessionHUD

if TYPE_CHECKING:
    from llm_holdem_34j.bots import Bot
    from llm_holdem_34j.dataset import DecisionRecord

ACTION_CLASSES: tuple[str, ...] = ("f", "x", "c", "b", "r", "a")


@dataclass(frozen=True, slots=True)
class OfflineMetrics:
    """Offline evaluation metrics matching SpinGPT Section 4.1."""

    num_examples: int
    exact_accuracy: float
    tolerant_accuracy: float
    macro_f1: float
    mae_bb: float
    mape: float
    illegal_rate: float
    mean_ev_regret_bb: float

    def format_summary(self) -> str:
        """Render a concise human-readable summary table."""
        return (
            f"n={self.num_examples} | "
            f"Exact={self.exact_accuracy * 100:.1f}% | "
            f"Tolerant(±0.5BB)={self.tolerant_accuracy * 100:.1f}% | "
            f"MacroF1={self.macro_f1 * 100:.1f}% | "
            f"MAE={self.mae_bb:.2f}BB | "
            f"MAPE={self.mape * 100:.1f}% | "
            f"Illegal={self.illegal_rate * 100:.1f}% | "
            f"EVRegret={self.mean_ev_regret_bb:.3f}BB"
        )


def _is_legally_valid(pred: Action | None, rec: DecisionRecord) -> bool:
    if pred is None:
        return False
    if pred.kind not in rec.legal_kinds:
        return False
    if pred.kind in {"b", "r"}:
        if pred.amount_bb is None or rec.min_bet_bb is None or rec.max_bet_bb is None:
            return False
        return rec.min_bet_bb - 1e-6 <= pred.amount_bb <= rec.max_bet_bb + 1e-6
    return True


def _lookup_ev(pred: Action | None, rec: DecisionRecord) -> float:
    """Find the closest candidate EV in rec.action_evs for a predicted action."""
    if not rec.action_evs:
        return 0.0
    if pred is None:
        return min(rec.action_evs.values())
    key = pred.to_str()
    if key in rec.action_evs:
        return rec.action_evs[key]
    # For bet/raise sizes not in exact candidate grid, interpolate by nearest size of same kind
    if pred.kind in {"b", "r"} and pred.amount_bb is not None:
        same_kind: list[tuple[float, float]] = []
        for k, ev in rec.action_evs.items():
            parsed = parse_action(k)
            if parsed is not None and parsed.kind == pred.kind and parsed.amount_bb is not None:
                same_kind.append((abs(parsed.amount_bb - pred.amount_bb), ev))
        if same_kind:
            same_kind.sort(key=operator.itemgetter(0))
            return same_kind[0][1]
    return min(rec.action_evs.values())


def compute_offline_metrics(
    records: list[DecisionRecord],
    predictions: list[str],
    tolerance_bb: float = 0.5,
) -> OfflineMetrics:
    """Compute Exact Acc, Tolerant Acc, Macro F1, MAE, MAPE, Illegal Rate, and EV Regret."""
    if len(records) != len(predictions):
        msg = f"Length mismatch: {len(records)} records vs {len(predictions)} predictions."
        raise ValueError(msg)
    if not records:
        return OfflineMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    exact_hits = 0
    tolerant_hits = 0
    illegal_count = 0
    abs_errors: list[float] = []
    pct_errors: list[float] = []
    regrets: list[float] = []

    tp: dict[str, int] = dict.fromkeys(ACTION_CLASSES, 0)
    fp: dict[str, int] = dict.fromkeys(ACTION_CLASSES, 0)
    fn: dict[str, int] = dict.fromkeys(ACTION_CLASSES, 0)
    support: dict[str, int] = dict.fromkeys(ACTION_CLASSES, 0)

    for rec, pred_raw in zip(records, predictions, strict=True):
        gold = parse_action(rec.completion)
        pred = parse_action(pred_raw)

        if not _is_legally_valid(pred, rec):
            illegal_count += 1

        if gold is not None:
            support[gold.kind] += 1
            if pred is not None and pred.kind == gold.kind:
                tp[gold.kind] += 1
            else:
                fn[gold.kind] += 1
                if pred is not None:
                    fp[pred.kind] += 1

            if pred is not None and pred.to_str() == gold.to_str():
                exact_hits += 1
                tolerant_hits += 1
            elif pred is not None and pred.kind == gold.kind:
                if (
                    gold.kind in {"b", "r"}
                    and gold.amount_bb is not None
                    and pred.amount_bb is not None
                ):
                    if abs(pred.amount_bb - gold.amount_bb) <= tolerance_bb + 1e-6:
                        tolerant_hits += 1
                else:
                    tolerant_hits += 1

            if (
                gold.kind in {"b", "r"}
                and pred is not None
                and pred.kind == gold.kind
                and gold.amount_bb is not None
                and pred.amount_bb is not None
            ):
                err = abs(pred.amount_bb - gold.amount_bb)
                abs_errors.append(err)
                pct_errors.append(err / max(1e-6, gold.amount_bb))

        if rec.action_evs:
            best_ev = max(rec.action_evs.values())
            pred_ev = _lookup_ev(pred, rec)
            regrets.append(max(0.0, best_ev - pred_ev))

    f1_scores: list[float] = []
    for cls in ACTION_CLASSES:
        if support[cls] == 0:
            continue
        denom = 2 * tp[cls] + fp[cls] + fn[cls]
        f1_scores.append((2 * tp[cls] / denom) if denom > 0 else 0.0)

    n = len(records)
    return OfflineMetrics(
        num_examples=n,
        exact_accuracy=exact_hits / n,
        tolerant_accuracy=tolerant_hits / n,
        macro_f1=(sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0,
        mae_bb=(sum(abs_errors) / len(abs_errors)) if abs_errors else 0.0,
        mape=(sum(pct_errors) / len(pct_errors)) if pct_errors else 0.0,
        illegal_rate=illegal_count / n,
        mean_ev_regret_bb=(sum(regrets) / len(regrets)) if regrets else 0.0,
    )


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Head-to-head or 3-handed gameplay evaluation result."""

    hero_name: str
    opponent_name: str
    num_hands: int
    player_count: int
    bb_per_100: float
    ci95_bb_per_100: float
    hero_illegal_rate: float
    hero_decisions: int

    def format_summary(self) -> str:
        """Render a concise match summary."""
        return (
            f"{self.hero_name} vs {self.opponent_name} "
            f"({self.player_count}p, {self.num_hands} hands): "
            f"{self.bb_per_100:+.1f} ± {self.ci95_bb_per_100:.1f} BB/100 "
            f"(illegal={self.hero_illegal_rate * 100:.2f}%, decisions={self.hero_decisions})"
        )


def evaluate_match(
    hero: Bot,
    opponents: Sequence[Bot],
    num_hands: int = 200,
    starting_stack_bb: float = 25.0,
    seed: int = 42,
    *,
    rake_pct: float = 0.0,
    rake_cap_bb: float = 3.0,
    use_hud: bool = True,
    show_progress: bool = True,
) -> MatchResult:
    """Evaluate a hero bot against 1-5 opponents (2p to 6-max).

    Rotates seats every hand so positional advantage cancels out, tracks
    rolling per-player opponent HUD statistics across hands, and reports
    BB/100 with a 95% confidence interval.
    """
    player_count = 1 + len(opponents)
    rng = random.Random(seed)
    payoffs: list[float] = []
    hero_decisions = 0
    hero_illegal = 0
    hud = SessionHUD() if use_hud else None

    opp_label = "+".join(o.name for o in opponents)
    pbar = tqdm(range(num_hands), desc=f"{hero.name} vs {opp_label}", disable=not show_progress)
    for hand_idx in pbar:
        hero_seat = hand_idx % player_count
        opp_iter = iter(opponents)
        seats: list[Bot] = [hero if s == hero_seat else next(opp_iter) for s in range(player_count)]
        seat_ids: list[str] = []
        opp_counter = 0
        for s in range(player_count):
            if s == hero_seat:
                seat_ids.append("hero")
            else:
                seat_ids.append(f"opp_{opp_counter}")
                opp_counter += 1

        if hud is not None:
            seat_hud = {s: hud.get(seat_ids[s]) for s in range(player_count)}
        else:
            seat_hud = None

        # Slight stack variation around starting_stack_bb for realistic coverage
        jitter = rng.uniform(0.8, 1.2)
        stack = round(starting_stack_bb * jitter, 1)
        hand = HoldemHand(
            starting_stacks_bb=tuple(stack for _ in range(player_count)),
            rake_pct=rake_pct,
            rake_cap_bb=rake_cap_bb,
            seat_hud=seat_hud,
        )

        while not hand.is_over:
            actor = hand.actor_index
            street_idx = hand.street_index
            action = seats[actor].act(hand)
            applied, was_legal = hand.apply(action)
            if hud is not None:
                hud.record(seat_ids[actor], hand_idx, street_idx, applied.kind)
            if actor == hero_seat:
                hero_decisions += 1
                if not was_legal:
                    hero_illegal += 1

        payoffs.append(hand.payoffs_bb()[hero_seat])

    mean_bb = sum(payoffs) / len(payoffs) if payoffs else 0.0
    if len(payoffs) > 1:
        var = sum((x - mean_bb) ** 2 for x in payoffs) / (len(payoffs) - 1)
        se = math.sqrt(var / len(payoffs))
    else:
        se = 0.0

    return MatchResult(
        hero_name=hero.name,
        opponent_name=opp_label,
        num_hands=num_hands,
        player_count=player_count,
        bb_per_100=mean_bb * 100.0,
        ci95_bb_per_100=1.96 * se * 100.0,
        hero_illegal_rate=(hero_illegal / hero_decisions) if hero_decisions else 0.0,
        hero_decisions=hero_decisions,
    )
