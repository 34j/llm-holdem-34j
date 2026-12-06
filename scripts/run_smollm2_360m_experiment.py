"""Round 2 Scientific Full-BF16 Pipeline for HuggingFaceTB/SmolLM2-360M-Instruct.

Trains all 362M parameters on the full 165k mixed corpus (120k RZ412/PokerBench
6-max GTO + 45k 2-6p Cash/Rake/HUD/Tournament) across 3 stages:
  1. Stage 1: Full-BF16 SFT (2 epochs = 330k examples, Liger-Kernel + FlashAttention)
  2. Stage 2: On-Policy DAgger (10k on-policy 2-6p/Rake/HUD/Tourn + 15k PokerBench, 1 epoch)
  3. Stage 3: Online Verifiable-Reward GRPO (250 steps, beta=0.10, strict legality + EV)
"""

from __future__ import annotations

import datetime
import json
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path

from llm_holdem_34j.dataset import (
    generate_dagger_dataset,
    load_jsonl,
    save_jsonl,
)
from llm_holdem_34j.llm_bot import LLMBot
from llm_holdem_34j.metrics import compute_offline_metrics
from llm_holdem_34j.training import (
    GRPOTrainConfig,
    SFTTrainConfig,
    train_grpo,
    train_sft,
)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.datetime.now(tz=datetime.UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _eval_offline(
    label: str,
    model_dir: str,
    test_path: Path,
    log_path: Path,
) -> dict[str, float | int]:
    import gc

    import torch

    records = load_jsonl(test_path)
    bot = LLMBot(model_id_or_path=model_dir)
    preds = bot.predict_batch([r.prompt for r in records], batch_size=64, show_progress=True)
    m = compute_offline_metrics(records, preds)
    _log(f"[OFFLINE] {label} ({test_path.name}): {m.format_summary()}", log_path)
    del bot
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return asdict(m)


def main() -> None:
    """Run Round 2 SmolLM2-360M full-BF16 SFT -> DAgger -> GRPO experiment."""
    work_dir = Path(os.environ.get("WORK_DIR", "smollm2_360m_experiment")).resolve()
    data_dir = Path(os.environ.get("DATA_DIR", "klm16_experiment/data")).resolve()
    raw_wall = os.environ.get("MAX_WALL_TIME_SEC", "")
    max_wall_time_sec: float | None = float(raw_wall) if raw_wall.strip() else None
    sft_epochs = float(os.environ.get("SFT_EPOCHS", "1.0"))
    runs_dir = work_dir / "runs"
    work_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "experiment.log"
    results_path = work_dir / "summary.json"
    results: dict[str, object] = (
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    )

    sft_path = data_dir / "train_sft_mixed.jsonl"
    grpo_path = data_dir / "train_grpo_8k.jsonl"
    test_pb_path = data_dir / "test_pokerbench_1500.jsonl"
    test_pk_path = data_dir / "test_pokerkit_1000.jsonl"

    _log(f"Work dir: {work_dir} | Model: {MODEL_ID} | Data: {data_dir}", log_path)

    # Stage 1: Full BF16 SFT on all 165,000 mixed GTO + 2-6p/Rake/HUD/Tournament examples (2 epochs)
    sft_dir = runs_dir / "stage1_sft"
    sft_done = sft_dir / ".DONE"
    if not sft_done.exists():
        _log(
            f"Stage 1: Full BF16 SFT of SmolLM2-360M-Instruct (165k x {sft_epochs} epochs)...",
            log_path,
        )
        train_sft(
            train_path=sft_path,
            eval_path=test_pb_path,
            config=SFTTrainConfig(
                model_id=MODEL_ID,
                output_dir=str(sft_dir),
                epochs=sft_epochs,
                batch_size=32,
                grad_accum=2,
                learning_rate=2e-4,
                max_length=192,
                full_finetune=True,
                use_liger_kernel=True,
                logging_steps=100,
                save_steps=500,
                max_wall_time_sec=max_wall_time_sec,
                seed=42,
            ),
            resume=True,
        )
        # Only mark .DONE if trainer reached full epochs (not stopped early by wall-clock chunk)
        state_files = sorted(sft_dir.glob("checkpoint-*/trainer_state.json"))
        finished = True
        if max_wall_time_sec is not None and state_files:
            st = json.loads(state_files[-1].read_text(encoding="utf-8"))
            if float(st.get("epoch", 0.0)) < sft_epochs - 0.02:
                finished = False
                _log(
                    f"Stage 1 chunk paused cleanly at epoch={st.get('epoch', 0.0):.3f} "
                    f"(step {st.get('global_step')}) for Colab keepalive.",
                    log_path,
                )
        if not finished:
            return
        sft_done.write_text("ok\n", encoding="utf-8")

    if "stage1_sft" not in results:
        results["stage1_sft"] = {
            "pokerbench": _eval_offline("stage1_sft", str(sft_dir), test_pb_path, log_path),
            "pokerkit_2to6p": _eval_offline("stage1_sft", str(sft_dir), test_pk_path, log_path),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Stage 2: On-Policy DAgger (10k on-policy 2-6p/Rake/HUD/Tourn + 15k PokerBench, 1 epoch)
    dagger_path = work_dir / "train_dagger_mixed.jsonl"
    if not dagger_path.exists():
        import gc

        import torch

        _log("Stage 2a: Collecting 10,000 on-policy DAgger decisions from stage1_sft...", log_path)
        policy_bot = LLMBot(model_id_or_path=str(sft_dir))
        on_policy = generate_dagger_dataset(
            policy_bot=policy_bot,
            num_decisions=10_000,
            seed=777,
            mc_samples=48,
        )
        del policy_bot
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        pb_mix = [r for r in load_jsonl(sft_path) if r.player_count == 6][:15_000]
        combined_dagger = on_policy + pb_mix
        random.Random(777).shuffle(combined_dagger)
        save_jsonl(combined_dagger, dagger_path)
        _log(f"Saved {len(combined_dagger)} DAgger+GTO records to {dagger_path}", log_path)

    dagger_dir = runs_dir / "stage2_dagger"
    dagger_done = dagger_dir / ".DONE"
    if not dagger_done.exists():
        _log("Stage 2b: Full BF16 DAgger fine-tuning (25k x 1 epoch, lr=5e-5)...", log_path)
        train_sft(
            train_path=dagger_path,
            eval_path=test_pk_path,
            config=SFTTrainConfig(
                model_id=str(sft_dir),
                output_dir=str(dagger_dir),
                epochs=1.0,
                batch_size=32,
                grad_accum=2,
                learning_rate=5e-5,
                max_length=192,
                full_finetune=True,
                use_liger_kernel=True,
                logging_steps=50,
                save_steps=200,
                max_wall_time_sec=max_wall_time_sec,
                seed=777,
            ),
            resume=True,
        )
        state_files = sorted(dagger_dir.glob("checkpoint-*/trainer_state.json"))
        if max_wall_time_sec is not None and state_files:
            st = json.loads(state_files[-1].read_text(encoding="utf-8"))
            if float(st.get("epoch", 0.0)) < 0.98:
                _log(
                    f"Stage 2 DAgger chunk paused cleanly at epoch={st.get('epoch', 0.0):.3f} "
                    "for Colab keepalive.",
                    log_path,
                )
                return
        dagger_done.write_text("ok\n", encoding="utf-8")

    if "stage2_dagger" not in results:
        results["stage2_dagger"] = {
            "pokerbench": _eval_offline("stage2_dagger", str(dagger_dir), test_pb_path, log_path),
            "pokerkit_2to6p": _eval_offline(
                "stage2_dagger", str(dagger_dir), test_pk_path, log_path
            ),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Stage 3: Online Verifiable-Reward GRPO (250 steps, beta=0.10, strict legality + EV)
    grpo_dir = runs_dir / "stage3_grpo"
    grpo_done = grpo_dir / ".DONE"
    if not grpo_done.exists():
        _log("Stage 3: Online Verifiable-Reward GRPO (250 steps, beta=0.10)...", log_path)
        train_grpo(
            train_path=grpo_path,
            config=GRPOTrainConfig(
                model_id=str(dagger_dir),
                sft_adapter_dir=str(dagger_dir),
                output_dir=str(grpo_dir),
                batch_size=8,
                grad_accum=2,
                num_generations=8,
                learning_rate=1e-5,
                beta=0.10,
                full_finetune=True,
                use_liger_kernel=True,
                logging_steps=25,
                save_steps=125,
                max_steps=250,
                max_wall_time_sec=max_wall_time_sec,
                seed=42,
            ),
            resume=True,
        )
        state_files = sorted(grpo_dir.glob("checkpoint-*/trainer_state.json"))
        if max_wall_time_sec is not None and state_files:
            st = json.loads(state_files[-1].read_text(encoding="utf-8"))
            if int(st.get("global_step", 0)) < 250:
                _log(
                    f"Stage 3 GRPO chunk paused cleanly at step={st.get('global_step')} "
                    "for Colab keepalive.",
                    log_path,
                )
                return
        grpo_done.write_text("ok\n", encoding="utf-8")

    if "stage3_grpo" not in results:
        results["stage3_grpo"] = {
            "pokerbench": _eval_offline("stage3_grpo", str(grpo_dir), test_pb_path, log_path),
            "pokerkit_2to6p": _eval_offline("stage3_grpo", str(grpo_dir), test_pk_path, log_path),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _log(f"ROUND 2 SMOLLM2-360M COMPLETE! Summary saved to {results_path}", log_path)


if __name__ == "__main__":
    main()
