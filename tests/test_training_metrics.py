"""Tests for dataset generation, SpinGPT offline metrics, match evaluation, and GRPO rewards."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_holdem_34j.bots import CallingStationBot, EquityGTOBot, RandomBot
from llm_holdem_34j.dataset import (
    generate_dagger_dataset,
    generate_dataset,
    load_jsonl,
    save_jsonl,
)
from llm_holdem_34j.metrics import compute_offline_metrics, evaluate_match
from llm_holdem_34j.training import _latest_checkpoint, score_poker_completion


def test_dataset_generate_and_jsonl_roundtrip(tmp_path: Path) -> None:
    """Dataset generator produces valid records that round-trip through JSONL."""
    records = generate_dataset(num_decisions=25, seed=123, mc_samples=8, show_progress=False)
    assert len(records) == 25
    out = save_jsonl(records, tmp_path / "decisions.jsonl")
    loaded = load_jsonl(out)
    assert len(loaded) == 25
    assert loaded[0].prompt == records[0].prompt
    assert loaded[0].completion == records[0].completion
    assert loaded[0].action_evs == records[0].action_evs


def test_offline_metrics_perfect_and_imperfect() -> None:
    """OfflineMetrics computes exact, tolerant, F1, MAE, MAPE, illegal rate, and EV regret."""
    records = generate_dataset(num_decisions=20, seed=7, mc_samples=8, show_progress=False)
    perfect = compute_offline_metrics(records, [r.completion for r in records])
    assert perfect.exact_accuracy == pytest.approx(1.0)
    assert perfect.tolerant_accuracy == pytest.approx(1.0)
    assert perfect.illegal_rate == pytest.approx(0.0)
    assert perfect.mean_ev_regret_bb == pytest.approx(0.0)

    garbage = compute_offline_metrics(records, ["not_an_action"] * len(records))
    assert garbage.exact_accuracy == pytest.approx(0.0)
    assert garbage.illegal_rate == pytest.approx(1.0)


def test_grpo_verifiable_reward() -> None:
    """Verifiable poker reward ranks optimal > suboptimal > illegal > unparsable."""
    evs = {"f": 0.0, "c": 0.8, "r2": 1.2, "a": -4.0}
    legal = ["a", "c", "f", "r"]

    r_opt = score_poker_completion("r2", evs, legal, 2.0, 25.0, 1.5, "r2")
    r_sub = score_poker_completion("c", evs, legal, 2.0, 25.0, 1.5, "r2")
    r_bad_size = score_poker_completion("r99", evs, legal, 2.0, 25.0, 1.5, "r2")
    r_illegal = score_poker_completion("x", evs, legal, 2.0, 25.0, 1.5, "r2")
    r_unparse = score_poker_completion("hello", evs, legal, 2.0, 25.0, 1.5, "r2")

    assert r_opt > r_sub > r_bad_size > r_illegal
    assert r_illegal == r_unparse


def test_evaluate_match_runs_cleanly() -> None:
    """Live match evaluator computes BB/100 and 95% CI with 0% illegal moves for valid bots."""
    res = evaluate_match(
        hero=EquityGTOBot(mc_samples=8, temperature=0.0, seed=1),
        opponents=[RandomBot(seed=2), CallingStationBot(seed=3)],
        num_hands=15,
        seed=42,
        show_progress=False,
    )
    assert res.num_hands == 15
    assert res.player_count == 3
    assert res.hero_illegal_rate == pytest.approx(0.0)
    assert "BB/100" in res.format_summary()


def test_latest_checkpoint_and_dagger(tmp_path: Path) -> None:
    """Checkpoint discovery picks highest step and DAgger collects valid on-policy records."""
    assert _latest_checkpoint(tmp_path / "missing") is None
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    (tmp_path / "checkpoint-100").mkdir()
    assert _latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-200")

    recs = generate_dagger_dataset(
        policy_bot=CallingStationBot(seed=5),
        num_decisions=12,
        seed=5,
        mc_samples=8,
        show_progress=False,
    )
    assert len(recs) == 12
    assert all(r.prompt.endswith(" H:") for r in recs)
