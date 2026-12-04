# ruff: noqa: INP001
"""Resumable 10+ hour Qwen/Qwen3.5-0.8B Texas Hold'em experiment for Google Colab L4.

Features:
- Persists all datasets, checkpoints, and logs to Google Drive (if mounted at
  ``/content/drive/MyDrive``) or ``./l4_experiment`` so no progress is lost on
  Colab disconnects.
- Automatically resumes any interrupted SFT or GRPO stage from the latest
  ``checkpoint-*`` directory and skips already-completed phases via ``.DONE``
  markers.
- Multi-stage SpinGPT + DAgger curriculum:
    Phase 0: High-precision dataset generation (80k SFT + 12k high-EV GRPO + 1.5k test)
    Phase 1: Stage 1 LoRA SFT (r=32, alpha=64, 3 epochs on 80k decisions)
    Phase 2: Stage 2 Online Verifiable-Reward GRPO (1,200 steps on 12k high-EV spots)
    Phase 3: On-policy DAgger collection (10k spots) + Refinement SFT + 400-step GRPO
    Phase 4: Comprehensive Offline + 500-hand Live PokerKit Benchmark
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from llm_holdem_34j.bots import CallingStationBot, EquityGTOBot, LooseAggressiveBot, RandomBot
from llm_holdem_34j.dataset import (
    generate_dagger_dataset,
    generate_dataset,
    load_jsonl,
    save_jsonl,
)
from llm_holdem_34j.llm_bot import LLMBot
from llm_holdem_34j.metrics import compute_offline_metrics, evaluate_match
from llm_holdem_34j.training import GRPOTrainConfig, SFTTrainConfig, train_grpo, train_sft

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def _log(msg: str, log_path: Path) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _resolve_work_dir() -> Path:
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "llm-holdem-34j-l4"
    return Path("l4_experiment").resolve()


def _eval_and_record(
    label: str,
    model_path: str,
    test_path: Path,
    results: dict[str, object],
    results_path: Path,
    log_path: Path,
    *,
    run_live: bool = False,
    live_hands: int = 300,
) -> None:
    records = load_jsonl(test_path)
    bot = LLMBot(model_id_or_path=model_path, name=label)
    preds = bot.predict_batch([r.prompt for r in records], batch_size=32, show_progress=True)
    off = compute_offline_metrics(records, preds)
    _log(f"[OFFLINE] {label}: {off.format_summary()}", log_path)

    entry: dict[str, object] = {"offline": asdict(off)}
    if run_live:
        live: dict[str, object] = {}
        matchups = [
            ("hu_random", [RandomBot(seed=101)]),
            ("hu_calling_station", [CallingStationBot(seed=102)]),
            ("hu_lag", [LooseAggressiveBot(seed=103)]),
            ("3p_random_lag", [RandomBot(seed=104), LooseAggressiveBot(seed=105)]),
            ("hu_equity_gto", [EquityGTOBot(mc_samples=64, temperature=0.0, seed=106)]),
        ]
        for m_name, opponents in matchups:
            res = evaluate_match(
                hero=bot,
                opponents=opponents,
                num_hands=live_hands,
                starting_stack_bb=25.0,
                seed=200,
                show_progress=True,
            )
            _log(f"[LIVE] {label} | {res.format_summary()}", log_path)
            live[m_name] = asdict(res)
        entry["live"] = live

    results[label] = entry
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    """Run the resumable 10+ hour Qwen3.5-0.8B L4 experiment."""
    work_dir = _resolve_work_dir()
    data_dir = work_dir / "data"
    runs_dir = work_dir / "runs"
    log_path = work_dir / "experiment.log"
    results_path = work_dir / "summary.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = (
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    )
    workers = max(1, min(8, (os.cpu_count() or 2)))
    _log(f"Work dir: {work_dir} | Model: {MODEL_ID} | CPU workers: {workers}", log_path)

    sft_path = data_dir / "train_sft_80k.jsonl"
    grpo_path = data_dir / "train_grpo_12k.jsonl"
    test_path = data_dir / "test_1500.jsonl"
    dagger_path = data_dir / "train_dagger_10k.jsonl"

    # Phase 0: High-precision datasets
    if not sft_path.exists():
        _log("Phase 0a: Generating 80,000 SFT decisions (mc_samples=80)...", log_path)
        save_jsonl(
            generate_dataset(num_decisions=80_000, seed=42, mc_samples=80, workers=workers),
            sft_path,
        )
    if not grpo_path.exists():
        _log("Phase 0b: Generating 12,000 high-EV-spread GRPO spots (mc_samples=80)...", log_path)
        save_jsonl(
            generate_dataset(
                num_decisions=12_000,
                seed=100,
                mc_samples=80,
                min_ev_spread=0.5,
                workers=workers,
            ),
            grpo_path,
        )
    if not test_path.exists():
        _log("Phase 0c: Generating 1,500 held-out test decisions (mc_samples=80)...", log_path)
        save_jsonl(
            generate_dataset(num_decisions=1_500, seed=999, mc_samples=80, workers=workers),
            test_path,
        )

    if "zero_shot" not in results:
        _eval_and_record("zero_shot", MODEL_ID, test_path, results, results_path, log_path)

    # Phase 1: Stage 1 LoRA SFT (3 epochs on 80k decisions, ~7,500 steps)
    sft_dir = runs_dir / "stage1_sft"
    sft_done = sft_dir / ".DONE"
    if not sft_done.exists():
        _log("Phase 1: Stage 1 LoRA SFT (r=32, alpha=64, 3 epochs on 80k decisions)...", log_path)
        train_sft(
            train_path=sft_path,
            eval_path=test_path,
            config=SFTTrainConfig(
                model_id=MODEL_ID,
                output_dir=str(sft_dir),
                epochs=3.0,
                batch_size=16,
                grad_accum=2,
                learning_rate=2e-4,
                lora_r=32,
                lora_alpha=64,
                logging_steps=50,
                save_steps=500,
                seed=42,
            ),
            resume=True,
        )
        sft_done.write_text("ok\n", encoding="utf-8")
    if "stage1_sft" not in results:
        _eval_and_record(
            "stage1_sft",
            str(sft_dir),
            test_path,
            results,
            results_path,
            log_path,
            run_live=True,
            live_hands=300,
        )

    # Phase 2: Stage 2 Online Verifiable-Reward GRPO (1,200 steps on 12k high-EV spots)
    grpo_dir = runs_dir / "stage2_grpo"
    grpo_done = grpo_dir / ".DONE"
    if not grpo_done.exists():
        _log("Phase 2: Stage 2 Online GRPO (1,200 steps, num_gen=8, beta=0.10)...", log_path)
        train_grpo(
            train_path=grpo_path,
            config=GRPOTrainConfig(
                model_id=MODEL_ID,
                sft_adapter_dir=str(sft_dir),
                output_dir=str(grpo_dir),
                batch_size=8,
                grad_accum=2,
                num_generations=8,
                learning_rate=1e-5,
                beta=0.10,
                lora_r=32,
                lora_alpha=64,
                logging_steps=20,
                save_steps=100,
                max_steps=1_200,
                seed=42,
            ),
            resume=True,
        )
        grpo_done.write_text("ok\n", encoding="utf-8")
    if "stage2_grpo" not in results:
        _eval_and_record(
            "stage2_grpo",
            str(grpo_dir),
            test_path,
            results,
            results_path,
            log_path,
            run_live=True,
            live_hands=300,
        )

    # Phase 3: On-policy DAgger collection + Refinement SFT + Refinement GRPO
    if not dagger_path.exists():
        _log(
            "Phase 3a: Collecting 10,000 on-policy DAgger decisions using Stage 2 LLM...", log_path
        )
        policy_bot = LLMBot(model_id_or_path=str(grpo_dir), temperature=0.1, name="stage2_grpo")
        save_jsonl(
            generate_dagger_dataset(
                policy_bot=policy_bot,
                num_decisions=10_000,
                seed=777,
                mc_samples=80,
            ),
            dagger_path,
        )

    dagger_sft_dir = runs_dir / "stage3_dagger_sft"
    dagger_sft_done = dagger_sft_dir / ".DONE"
    if not dagger_sft_done.exists():
        _log("Phase 3b: DAgger refinement SFT (1 epoch on 10k on-policy spots)...", log_path)
        train_sft(
            train_path=dagger_path,
            eval_path=test_path,
            config=SFTTrainConfig(
                model_id=str(grpo_dir),
                output_dir=str(dagger_sft_dir),
                epochs=1.0,
                batch_size=16,
                grad_accum=2,
                learning_rate=5e-5,
                lora_r=16,
                lora_alpha=32,
                logging_steps=25,
                save_steps=200,
                seed=777,
            ),
            resume=True,
        )
        dagger_sft_done.write_text("ok\n", encoding="utf-8")

    final_dir = runs_dir / "stage4_final_grpo"
    final_done = final_dir / ".DONE"
    if not final_done.exists():
        _log("Phase 3c: Final GRPO alignment (400 steps on high-EV spots)...", log_path)
        train_grpo(
            train_path=grpo_path,
            config=GRPOTrainConfig(
                model_id=str(grpo_dir),
                sft_adapter_dir=str(dagger_sft_dir),
                output_dir=str(final_dir),
                batch_size=8,
                grad_accum=2,
                num_generations=8,
                learning_rate=8e-6,
                beta=0.12,
                lora_r=16,
                lora_alpha=32,
                logging_steps=20,
                save_steps=100,
                max_steps=400,
                seed=778,
            ),
            resume=True,
        )
        final_done.write_text("ok\n", encoding="utf-8")

    # Phase 4: Final 500-hand benchmark
    if "stage4_final_grpo" not in results:
        _eval_and_record(
            "stage4_final_grpo",
            str(final_dir),
            test_path,
            results,
            results_path,
            log_path,
            run_live=True,
            live_hands=500,
        )

    _log(f"ALL PHASES COMPLETE! Summary saved to {results_path}", log_path)


if __name__ == "__main__":
    main()
