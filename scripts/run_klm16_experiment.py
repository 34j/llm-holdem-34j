# ruff: noqa: INP001
"""Full 2-6p No-Limitation KLM-1.6-Chat (99M) Poker Experiment (1.5h RTX 4070 SUPER budget).

Combines:
- 120,000 real CFR/GTO 6-max 100 BB solver decisions from RZ412/PokerBench
- 45,000 2-6p Cash (4-200 BB, rake), Opponent HUD (AllInManiac/Nit/LAG/Station),
  and Tournament (Turbo 4k/5m & Deep 30k/3m across 0.5x/1x/2x pace) decisions
- Stage 1: Full BF16 Fine-Tuning of all 99M parameters of MinimaLabs/KLM-1.6-Chat
- Stage 2: Online Verifiable-Reward GRPO on 8,000 high-EV-spread 2-6p/HUD/rake/tourn spots
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

from llm_holdem_34j.dataset import generate_dataset, load_jsonl, save_jsonl
from llm_holdem_34j.llm_bot import LLMBot
from llm_holdem_34j.metrics import compute_offline_metrics
from llm_holdem_34j.pokerbench import load_pokerbench_records
from llm_holdem_34j.training import GRPOTrainConfig, SFTTrainConfig, train_grpo, train_sft

MODEL_ID = "MinimaLabs/KLM-1.6-Chat"


def _log(msg: str, log_path: Path) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _eval_offline(
    label: str,
    model_path: str,
    test_path: Path,
    log_path: Path,
) -> dict[str, object]:
    records = load_jsonl(test_path)
    bot = LLMBot(model_id_or_path=model_path, name=label)
    preds = bot.predict_batch([r.prompt for r in records], batch_size=16, show_progress=True)
    off = compute_offline_metrics(records, preds)
    _log(f"[OFFLINE] {label} ({test_path.name}): {off.format_summary()}", log_path)
    return asdict(off)


def main() -> None:
    """Run the 1.5h full-FT KLM-1.6-Chat 2-6p + PokerBench + Rake + HUD + Tournament pipeline."""
    work_dir = Path("klm16_experiment").resolve()
    data_dir = work_dir / "data"
    runs_dir = work_dir / "runs"
    log_path = work_dir / "experiment.log"
    results_path = work_dir / "summary.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = (
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    )
    workers = max(1, min(8, (os.cpu_count() or 2)))
    _log(f"Work dir: {work_dir} | Model: {MODEL_ID} | Workers: {workers}", log_path)

    sft_path = data_dir / "train_sft_mixed.jsonl"
    grpo_path = data_dir / "train_grpo_8k.jsonl"
    test_pb_path = data_dir / "test_pokerbench_1500.jsonl"
    test_pk_path = data_dir / "test_pokerkit_1000.jsonl"

    # Phase 0: Build combined GTO (PokerBench) + 2-6p Cash/Rake/HUD/Tournament datasets
    if not sft_path.exists():
        _log("Phase 0a: Loading 120,000 RZ412/PokerBench 6-max GTO solver decisions...", log_path)
        pb_train = load_pokerbench_records(split="train", max_examples=120_000, seed=42)
        _log(f"Loaded {len(pb_train)} PokerBench 6-max GTO records.", log_path)

        _log("Phase 0b: Generating 45,000 2-6p Cash/Rake/HUD/Tournament decisions...", log_path)
        pk_train = generate_dataset(
            num_decisions=45_000,
            seed=42,
            mc_samples=48,
            workers=workers,
        )
        combined = pb_train + pk_train
        random.Random(42).shuffle(combined)
        save_jsonl(combined, sft_path)
        _log(f"Saved {len(combined)} combined SFT decisions to {sft_path}", log_path)

    if not grpo_path.exists():
        _log(
            "Phase 0c: Generating 8,000 high-EV-spread 2-6p/Rake/HUD/Tournament GRPO spots...",
            log_path,
        )
        save_jsonl(
            generate_dataset(
                num_decisions=8_000,
                seed=100,
                mc_samples=48,
                min_ev_spread=0.5,
                workers=workers,
            ),
            grpo_path,
        )

    if not test_pb_path.exists():
        _log("Phase 0d: Converting 1,500 held-out PokerBench test spots...", log_path)
        save_jsonl(
            load_pokerbench_records(split="test", max_examples=1_500, seed=999),
            test_pb_path,
        )

    if not test_pk_path.exists():
        _log("Phase 0e: Generating 1,000 held-out 2-6p/Rake/HUD/Tournament test spots...", log_path)
        save_jsonl(
            generate_dataset(num_decisions=1_000, seed=999, mc_samples=64, workers=workers),
            test_pk_path,
        )

    # Phase 1: Stage 1 Full BF16 SFT of all 99M params of KLM-1.6-Chat
    sft_dir = runs_dir / "stage1_sft"
    sft_done = sft_dir / ".DONE"
    if not sft_done.exists():
        _log("Phase 1: Full BF16 SFT of MinimaLabs/KLM-1.6-Chat (99M, 200 steps x 24)...", log_path)
        train_sft(
            train_path=sft_path,
            eval_path=test_pb_path,
            config=SFTTrainConfig(
                model_id=MODEL_ID,
                output_dir=str(sft_dir),
                epochs=1.0,
                max_steps=200,
                batch_size=12,
                grad_accum=2,
                learning_rate=4e-4,
                max_length=160,
                full_finetune=True,
                logging_steps=20,
                save_steps=100,
                seed=42,
            ),
            resume=True,
        )
        sft_done.write_text("ok\n", encoding="utf-8")

    if "stage1_sft" not in results:
        results["stage1_sft"] = {
            "pokerbench": _eval_offline("stage1_sft", str(sft_dir), test_pb_path, log_path),
            "pokerkit_2to6p": _eval_offline("stage1_sft", str(sft_dir), test_pk_path, log_path),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Phase 2: Stage 2 Verifiable-Reward GRPO (40 steps on high-EV 2-6p/HUD/Rake/Tourn spots)
    grpo_dir = runs_dir / "stage2_grpo"
    grpo_done = grpo_dir / ".DONE"
    if not grpo_done.exists():
        _log("Phase 2: Stage 2 Online GRPO (40 steps, full-FT, beta=0.10)...", log_path)
        train_grpo(
            train_path=grpo_path,
            config=GRPOTrainConfig(
                model_id=MODEL_ID,
                sft_adapter_dir=str(sft_dir),
                output_dir=str(grpo_dir),
                batch_size=4,
                grad_accum=2,
                num_generations=4,
                learning_rate=1e-5,
                beta=0.10,
                full_finetune=True,
                logging_steps=5,
                save_steps=20,
                max_steps=20,
                seed=42,
            ),
            resume=True,
        )
        grpo_done.write_text("ok\n", encoding="utf-8")

    if "stage2_grpo" not in results:
        results["stage2_grpo"] = {
            "pokerbench": _eval_offline("stage2_grpo", str(grpo_dir), test_pb_path, log_path),
            "pokerkit_2to6p": _eval_offline("stage2_grpo", str(grpo_dir), test_pk_path, log_path),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _log(f"KLM-1.6 TRAINING COMPLETE! Summary saved to {results_path}", log_path)


if __name__ == "__main__":
    main()
