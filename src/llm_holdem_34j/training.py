"""Two-stage SpinGPT-inspired training: LoRA SFT + verifiable-reward GRPO via TRL (Qwen3.5)."""

from __future__ import annotations

import json
import operator
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_holdem_34j.dataset import DecisionRecord, load_jsonl
from llm_holdem_34j.engine import Action, parse_action

DEFAULT_MODEL_ID: str = "Qwen/Qwen3.5-0.8B"


@dataclass(slots=True)
class SFTTrainConfig:
    """Configuration for Stage 1 Supervised Fine-Tuning (LoRA)."""

    model_id: str = DEFAULT_MODEL_ID
    output_dir: str = "runs/sft"
    epochs: float = 2.0
    batch_size: int = 16
    grad_accum: int = 2
    learning_rate: float = 2e-4
    max_length: int = 160
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_liger_kernel: bool = True
    bf16: bool = True
    seed: int = 42
    logging_steps: int = 25
    save_steps: int = 200
    max_steps: int = -1


@dataclass(slots=True)
class GRPOTrainConfig:
    """Configuration for Stage 2 Online RL (TRL GRPOTrainer + verifiable poker rewards)."""

    model_id: str = DEFAULT_MODEL_ID
    sft_adapter_dir: str | None = "runs/sft"
    output_dir: str = "runs/grpo"
    epochs: float = 1.0
    batch_size: int = 8
    grad_accum: int = 2
    num_generations: int = 8
    learning_rate: float = 1e-5
    beta: float = 0.10
    max_completion_length: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    use_liger_kernel: bool = True
    bf16: bool = True
    seed: int = 42
    logging_steps: int = 10
    save_steps: int = 100
    max_steps: int = -1


def score_poker_completion(
    completion: str,
    action_evs: dict[str, float],
    legal_kinds: list[str],
    min_bet_bb: float | None,
    max_bet_bb: float | None,
    pot_bb: float,
    gold_action: str,
) -> float:
    """Score a poker action completion for GRPO verifiable reward.

    Returns a monotonic score in [-1.0, 1.0]:
    - Unparsable or illegal action kind: -1.0
    - Legal kind but out-of-range bet/raise sizing: -0.5
    - Legal action: 0.2 + 0.8 * normalized EV advantage in [0, 1], with a small
      penalty (-0.15) if extra trailing tokens are emitted.
    """
    _ = (pot_bb, gold_action)
    raw = completion.strip().splitlines()[0].strip() if completion.strip() else ""
    parsed: Action | None = parse_action(raw)
    if parsed is None or parsed.kind not in legal_kinds:
        return -1.0

    if parsed.kind in {"b", "r"}:
        if parsed.amount_bb is None or min_bet_bb is None or max_bet_bb is None:
            return -1.0
        if not (min_bet_bb - 1e-6 <= parsed.amount_bb <= max_bet_bb + 1e-6):
            return -0.5

    ev_adv = 1.0
    if action_evs:
        best_ev = max(action_evs.values())
        worst_ev = min(action_evs.values())
        key = parsed.to_str()
        if key in action_evs:
            pred_ev = action_evs[key]
        elif parsed.kind in {"b", "r"} and parsed.amount_bb is not None:
            same_kind = [
                (abs(p.amount_bb - parsed.amount_bb), ev)
                for k, ev in action_evs.items()
                if (p := parse_action(k)) is not None
                and p.kind == parsed.kind
                and p.amount_bb is not None
            ]
            pred_ev = min(same_kind, key=operator.itemgetter(0))[1] if same_kind else worst_ev
        else:
            pred_ev = worst_ev

        spread = best_ev - worst_ev
        ev_adv = 1.0 if spread <= 1e-6 else max(0.0, min(1.0, (pred_ev - worst_ev) / spread))

    trailing_penalty = 0.0 if raw.lower() == parsed.to_str().lower() else 0.15
    return round(0.2 + 0.8 * ev_adv - trailing_penalty, 4)


def _require_train_deps() -> tuple[Any, ...]:
    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl
    except ImportError as exc:
        msg = (
            "Training dependencies are not installed. "
            "Install with: pip install 'llm-holdem-34j[train]' (or uv sync --extra train)."
        )
        raise ImportError(msg) from exc
    return datasets, peft, torch, transformers, trl


def _default_lora_config(peft_mod: Any, r: int, alpha: int, dropout: float = 0.05) -> Any:
    return peft_mod.LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


def _can_use_liger(*, requested: bool, torch_mod: Any, model: Any) -> bool:
    if not requested or not torch_mod.cuda.is_available():
        return False
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    if "qwen3_5" in str(model_type):
        return False
    cc = os.environ.get("CC")
    if cc and Path(cc).exists():
        return True
    return any(shutil.which(c) is not None for c in ("gcc", "clang", "cc"))


def _supports_native_bf16(torch_mod: Any) -> bool:
    return bool(
        torch_mod.cuda.is_available() and torch_mod.cuda.get_device_capability()[0] >= 8,
    )


def _records_to_sft_dataset(
    datasets_mod: Any,
    records: list[DecisionRecord],
    eos_token: str,
) -> Any:
    rows = [
        {"prompt": rec.prompt, "completion": f" {rec.completion}{eos_token}"} for rec in records
    ]
    return datasets_mod.Dataset.from_list(rows)


def _latest_checkpoint(output_dir: Path) -> str | None:
    """Return the latest Hugging Face trainer checkpoint directory, if any."""
    if not output_dir.exists():
        return None
    ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: (
            int(p.name.rsplit("-", maxsplit=1)[-1])
            if p.name.rsplit("-", maxsplit=1)[-1].isdigit()
            else -1
        ),
    )
    return str(ckpts[-1]) if ckpts else None


def train_sft(
    train_path: str | Path,
    eval_path: str | Path | None = None,
    config: SFTTrainConfig | None = None,
    *,
    resume: bool = True,
) -> Path:
    """Run Stage 1 LoRA Supervised Fine-Tuning with TRL SFTTrainer."""
    cfg = config or SFTTrainConfig()
    datasets_mod, peft_mod, torch_mod, transformers_mod, trl_mod = _require_train_deps()

    train_records = load_jsonl(train_path)
    eval_records = load_jsonl(eval_path) if eval_path is not None else None

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_token = tokenizer.eos_token or ""

    train_ds = _records_to_sft_dataset(datasets_mod, train_records, eos_token)
    eval_ds = (
        _records_to_sft_dataset(datasets_mod, eval_records, eos_token) if eval_records else None
    )

    use_bf16 = cfg.bf16 and _supports_native_bf16(torch_mod)
    use_fp16 = not use_bf16 and torch_mod.cuda.is_available()
    dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float32
    model = transformers_mod.AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=dtype)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = trl_mod.SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        max_length=cfg.max_length,
        completion_only_loss=True,
        bf16=use_bf16,
        fp16=use_fp16,
        use_liger_kernel=_can_use_liger(
            requested=cfg.use_liger_kernel,
            torch_mod=torch_mod,
            model=model,
        ),
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=cfg.save_steps if eval_ds is not None else None,
        report_to="none",
        seed=cfg.seed,
    )

    trainer = trl_mod.SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=_default_lora_config(peft_mod, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout),
    )
    resume_ckpt = _latest_checkpoint(out_dir) if resume else None
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return out_dir


def train_grpo(
    train_path: str | Path,
    config: GRPOTrainConfig | None = None,
    *,
    resume: bool = True,
) -> Path:
    """Run Stage 2 online RL with TRL GRPOTrainer and verifiable poker rewards."""
    cfg = config or GRPOTrainConfig()
    datasets_mod, peft_mod, torch_mod, transformers_mod, trl_mod = _require_train_deps()

    records = load_jsonl(train_path)
    rows = [
        {
            "prompt": rec.prompt,
            "action_evs_json": json.dumps(rec.action_evs),
            "legal_kinds": rec.legal_kinds,
            "min_bet_bb": rec.min_bet_bb if rec.min_bet_bb is not None else -1.0,
            "max_bet_bb": rec.max_bet_bb if rec.max_bet_bb is not None else -1.0,
            "pot_bb": rec.pot_bb,
            "gold_action": rec.completion,
        }
        for rec in records
    ]
    train_ds = datasets_mod.Dataset.from_list(rows)

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_bf16 = cfg.bf16 and _supports_native_bf16(torch_mod)
    use_fp16 = not use_bf16 and torch_mod.cuda.is_available()
    dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float32
    base_model = transformers_mod.AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=dtype)

    if cfg.sft_adapter_dir is not None and Path(cfg.sft_adapter_dir).exists():
        sft_model = peft_mod.PeftModel.from_pretrained(base_model, cfg.sft_adapter_dir)
        model = sft_model.merge_and_unload()
    else:
        model = base_model

    def poker_reward_func(
        completions: list[str],
        action_evs_json: list[str],
        legal_kinds: list[list[str]],
        min_bet_bb: list[float],
        max_bet_bb: list[float],
        pot_bb: list[float],
        gold_action: list[str],
        **_kwargs: Any,
    ) -> list[float]:
        scores: list[float] = []
        for comp, evs_s, lk, lo, hi, pot, gold in zip(
            completions,
            action_evs_json,
            legal_kinds,
            min_bet_bb,
            max_bet_bb,
            pot_bb,
            gold_action,
            strict=True,
        ):
            scores.append(
                score_poker_completion(
                    completion=comp,
                    action_evs=json.loads(evs_s),
                    legal_kinds=lk,
                    min_bet_bb=None if lo < 0 else float(lo),
                    max_bet_bb=None if hi < 0 else float(hi),
                    pot_bb=float(pot),
                    gold_action=gold,
                )
            )
        return scores

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grpo_args = trl_mod.GRPOConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_completion_length,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        beta=cfg.beta,
        bf16=use_bf16,
        fp16=use_fp16,
        use_liger_kernel=_can_use_liger(
            requested=cfg.use_liger_kernel,
            torch_mod=torch_mod,
            model=model,
        ),
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=cfg.seed,
    )

    trainer = trl_mod.GRPOTrainer(
        model=model,
        reward_funcs=[poker_reward_func],
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=_default_lora_config(peft_mod, cfg.lora_r, cfg.lora_alpha, dropout=0.0),
    )
    resume_ckpt = _latest_checkpoint(out_dir) if resume else None
    trainer.train(resume_from_checkpoint=resume_ckpt)

    if cfg.sft_adapter_dir is not None and Path(cfg.sft_adapter_dir).exists():
        merged = trainer.model.merge_and_unload()  # type: ignore[union-attr]
        merged.save_pretrained(str(out_dir))
    else:
        trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return out_dir
