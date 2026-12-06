"""Command-line interface for LLM Hold 'em 34j."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from cyclopts import App

from llm_holdem_34j.bots import (
    AllInManiacBot,
    Bot,
    CallingStationBot,
    EquityGTOBot,
    LooseAggressiveBot,
    NitBot,
    RandomBot,
)
from llm_holdem_34j.dataset import (
    generate_dagger_dataset,
    generate_dataset,
    load_jsonl,
    save_jsonl,
)
from llm_holdem_34j.engine import Action, HoldemHand, parse_action
from llm_holdem_34j.metrics import compute_offline_metrics, evaluate_match
from llm_holdem_34j.pokerbench import load_pokerbench_records
from llm_holdem_34j.slumbot import evaluate_slumbot
from llm_holdem_34j.training import (
    DEFAULT_MODEL_ID,
    GRPOTrainConfig,
    SFTTrainConfig,
    train_grpo,
    train_sft,
)
from llm_holdem_34j.web import serve_app

app = App(name="llm-holdem-34j", help="Let LLMs play Texas hold 'em (SpinGPT-inspired).")

BotName = Literal[
    "random",
    "calling_station",
    "lag",
    "allin_maniac",
    "nit",
    "equity_gto",
]


def _echo(msg: str) -> None:
    sys.stdout.write(f"{msg}\n")
    sys.stdout.flush()


def _make_bot(spec: str, seed: int = 42, temperature: float = 0.0) -> Bot:
    """Create a built-in bot by name or load an LLMBot from a model/checkpoint path.

    Returns
    -------
    Bot
        Instantiated poker agent.

    """
    if spec == "random":
        return RandomBot(seed=seed)
    if spec == "calling_station":
        return CallingStationBot(seed=seed)
    if spec == "lag":
        return LooseAggressiveBot(seed=seed)
    if spec == "allin_maniac":
        return AllInManiacBot(seed=seed)
    if spec == "nit":
        return NitBot(seed=seed)
    if spec == "equity_gto":
        return EquityGTOBot(seed=seed, temperature=temperature)
    from llm_holdem_34j.llm_bot import LLMBot

    return LLMBot(model_id_or_path=spec, temperature=temperature)


@app.command
def generate(
    output: Path = Path("data/train.jsonl"),
    num_decisions: int = 10_000,
    seed: int = 42,
    mc_samples: int = 64,
    three_handed_ratio: float = 0.65,
    min_ev_spread: float = 0.0,
    workers: int = 1,
) -> None:
    """Generate a SpinGPT-formatted Texas Hold'em dataset with EV annotations."""
    records = generate_dataset(
        num_decisions=num_decisions,
        seed=seed,
        mc_samples=mc_samples,
        three_handed_ratio=three_handed_ratio,
        min_ev_spread=min_ev_spread,
        workers=workers,
    )
    saved = save_jsonl(records, output)
    _echo(f"Saved {len(records)} decisions to {saved}")


@app.command(name="generate-dagger")
def generate_dagger_cmd(
    model_path: str,
    output: Path = Path("data/dagger.jsonl"),
    num_decisions: int = 5_000,
    seed: int = 777,
    mc_samples: int = 64,
    three_handed_ratio: float = 0.65,
) -> None:
    """Collect on-policy DAgger decisions visited by a trained model, labeled by EquityGTOBot."""
    policy_bot = _make_bot(model_path, seed=seed)
    records = generate_dagger_dataset(
        policy_bot=policy_bot,
        num_decisions=num_decisions,
        seed=seed,
        mc_samples=mc_samples,
        three_handed_ratio=three_handed_ratio,
    )
    saved = save_jsonl(records, output)
    _echo(f"Saved {len(records)} DAgger decisions to {saved}")


@app.command(name="train-sft")
def train_sft_cmd(
    *,
    train_path: Path = Path("data/train.jsonl"),
    eval_path: Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    output_dir: str = "runs/sft",
    epochs: float = 2.0,
    batch_size: int = 16,
    grad_accum: int = 2,
    learning_rate: float = 2e-4,
    full_finetune: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    use_liger_kernel: bool = True,
    max_steps: int = -1,
    seed: int = 42,
) -> None:
    """Run Stage 1 Supervised Fine-Tuning (Full BF16 FT or LoRA via TRL SFTTrainer)."""
    cfg = SFTTrainConfig(
        model_id=model_id,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        full_finetune=full_finetune,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        use_liger_kernel=use_liger_kernel,
        max_steps=max_steps,
        seed=seed,
    )
    out = train_sft(train_path=train_path, eval_path=eval_path, config=cfg)
    _echo(f"Saved SFT checkpoint to {out}")


@app.command(name="train-grpo")
def train_grpo_cmd(
    *,
    train_path: Path = Path("data/grpo.jsonl"),
    model_id: str = DEFAULT_MODEL_ID,
    sft_adapter_dir: str | None = "runs/sft",
    output_dir: str = "runs/grpo",
    epochs: float = 1.0,
    batch_size: int = 8,
    grad_accum: int = 2,
    num_generations: int = 8,
    learning_rate: float = 1e-5,
    beta: float = 0.10,
    full_finetune: bool = True,
    use_liger_kernel: bool = True,
    max_steps: int = -1,
    seed: int = 42,
) -> None:
    """Run Stage 2 online RL with TRL GRPOTrainer and verifiable poker rewards."""
    cfg = GRPOTrainConfig(
        model_id=model_id,
        sft_adapter_dir=sft_adapter_dir,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        num_generations=num_generations,
        learning_rate=learning_rate,
        beta=beta,
        full_finetune=full_finetune,
        use_liger_kernel=use_liger_kernel,
        max_steps=max_steps,
        seed=seed,
    )
    out = train_grpo(train_path=train_path, config=cfg)
    _echo(f"Saved GRPO checkpoint to {out}")


@app.command(name="eval-offline")
def eval_offline_cmd(
    model_path: str,
    test_path: Path = Path("data/test.jsonl"),
    adapter_path: str | None = None,
    batch_size: int = 32,
) -> None:
    """Evaluate a model checkpoint on SpinGPT offline metrics."""
    from llm_holdem_34j.llm_bot import LLMBot

    records = load_jsonl(test_path)
    bot = LLMBot(model_id_or_path=model_path, adapter_path=adapter_path)
    preds = bot.predict_batch(
        [r.prompt for r in records],
        batch_size=batch_size,
        show_progress=True,
    )
    metrics = compute_offline_metrics(records, preds)
    _echo(metrics.format_summary())


@app.command(name="eval-pokerbench")
def eval_pokerbench_cmd(
    model_path: str,
    max_samples: int = 1500,
    adapter_path: str | None = None,
    batch_size: int = 64,
    seed: int = 42,
) -> None:
    """Evaluate a model checkpoint on held-out RZ412/PokerBench 6-max GTO spots."""
    from llm_holdem_34j.llm_bot import LLMBot

    records = load_pokerbench_records(split="test", max_examples=max_samples, seed=seed)
    bot = LLMBot(model_id_or_path=model_path, adapter_path=adapter_path)
    preds = bot.predict_batch(
        [r.prompt for r in records],
        batch_size=batch_size,
        show_progress=True,
    )
    metrics = compute_offline_metrics(records, preds)
    _echo(metrics.format_summary())


@app.command(name="eval-slumbot")
def eval_slumbot_cmd(
    model_path: str,
    num_hands: int = 100,
    adapter_path: str | None = None,
    *,
    deep_stack_cap: bool = True,
    request_delay_sec: float = 0.4,
    checkpoint_path: Path | None = None,
) -> None:
    """Evaluate a model or bot politely against Slumbot (200 BB HU GTO benchmark)."""
    bot = (
        _make_bot(model_path)
        if adapter_path is None
        else __import__("llm_holdem_34j.llm_bot", fromlist=["LLMBot"]).LLMBot(
            model_id_or_path=model_path,
            adapter_path=adapter_path,
        )
    )
    res = evaluate_slumbot(
        bot,
        num_hands=num_hands,
        deep_stack_cap=deep_stack_cap,
        request_delay_sec=request_delay_sec,
        checkpoint_path=checkpoint_path,
    )
    _echo(res.format_summary())


@app.command(name="eval-play")
def eval_play_cmd(
    hero: str = "equity_gto",
    opponents: tuple[str, ...] = ("random",),
    num_hands: int = 200,
    starting_stack_bb: float = 25.0,
    rake_pct: float = 0.0,
    seed: int = 42,
    *,
    duplicate: bool = True,
) -> None:
    """Run a live PokerKit match (2p to 6-max, HUD, rake, duplicate deals) and report BB/100."""
    hero_bot = _make_bot(hero, seed=seed)
    opp_bots = [_make_bot(o, seed=seed + 100 + i) for i, o in enumerate(opponents)]
    result = evaluate_match(
        hero=hero_bot,
        opponents=opp_bots,
        num_hands=num_hands,
        starting_stack_bb=starting_stack_bb,
        rake_pct=rake_pct,
        duplicate=duplicate,
        seed=seed,
    )
    _echo(result.format_summary())


@app.command
def play(
    opponent: str = "equity_gto",
    hands: int = 5,
    starting_stack_bb: float = 25.0,
    seed: int = 42,
) -> None:
    """Play interactive Heads-Up Texas Hold'em against a bot or trained LLM."""
    opp_bot = _make_bot(opponent, seed=seed)
    total_bb = 0.0
    for hand_idx in range(hands):
        hero_seat = hand_idx % 2
        hand = HoldemHand(starting_stacks_bb=(starting_stack_bb, starting_stack_bb))
        _echo(f"\n=== Hand {hand_idx + 1}/{hands} (You are {hand.positions[hero_seat]}) ===")
        while not hand.is_over:
            actor = hand.actor_index
            if actor == hero_seat:
                legal = hand.legal_info()
                _echo(hand.format_prompt(hero_seat))
                _echo(
                    f"Legal: {sorted(legal.legal_kinds())} | "
                    f"pot={legal.pot_bb:.1f}BB | call={legal.call_amount_bb:.1f}BB"
                )
                raw = input("Your action (f/x/c/a/b<amt>/r<amt>): ").strip()
                parsed = parse_action(raw)
                applied, ok = hand.apply(parsed if parsed is not None else Action("f"))
                if not ok:
                    _echo(f"  (sanitized to legal move: {applied.to_str()})")
            else:
                act = opp_bot.act(hand)
                applied, _ = hand.apply(act)
                _echo(f"  {opp_bot.name} plays: {applied.to_str()}")
        payoff = hand.payoffs_bb()[hero_seat]
        total_bb += payoff
        _echo(f"Hand result: {payoff:+.1f} BB (session total: {total_bb:+.1f} BB)")


@app.command
def serve(
    opponent: str = "equity_gto",
    host: str = "0.0.0.0",  # noqa: S104
    port: int = 8765,
    players: int = 2,
    starting_stack_bb: float = 25.0,
    rake_pct: float = 0.0,
    tournament: str = "none",
    pace: float = 1.0,
    seed: int = 42,
) -> None:
    """Launch the cross-platform (Android + Linux) animated PWA web frontend."""
    serve_app(
        host=host,
        port=port,
        opponent=opponent,
        player_count=players,
        starting_stack_bb=starting_stack_bb,
        rake_pct=rake_pct,
        tournament_id=tournament,
        pace=pace,
        seed=seed,
    )
