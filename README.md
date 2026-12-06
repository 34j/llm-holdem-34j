# LLM Hold 'em 34j

<p align="center">
  <a href="https://github.com/34j/llm-holdem-34j/actions/workflows/ci.yml?query=branch%3Amain">
    <img src="https://img.shields.io/github/actions/workflow/status/34j/llm-holdem-34j/ci.yml?branch=main&label=CI&logo=github&style=flat-square" alt="CI Status" >
  </a>
  <a href="https://llm-holdem-34j.readthedocs.io">
    <img src="https://img.shields.io/readthedocs/llm-holdem-34j.svg?logo=read-the-docs&logoColor=fff&style=flat-square" alt="Documentation Status">
  </a>
</p>
<p align="center">
  <a href="https://codecov.io/gh/34j/llm-holdem-34j">
    <img src="https://img.shields.io/codecov/c/github/34j/llm-holdem-34j.svg?logo=codecov&logoColor=fff&style=flat-square" alt="Test coverage percentage">
  </a>
  <a href="https://github.com/astral-sh/uv">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv">
  </a>
  <a href="https://github.com/astral-sh/ruff">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff">
  </a>
  <a href="https://github.com/j178/prek">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json" alt="prek">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/llm-holdem-34j/">
    <img src="https://img.shields.io/pypi/v/llm-holdem-34j.svg?logo=python&logoColor=fff&style=flat-square" alt="PyPI Version">
  </a>
  <img src="https://img.shields.io/pypi/pyversions/llm-holdem-34j.svg?style=flat-square&logo=python&amp;logoColor=fff" alt="Supported Python versions">
  <img src="https://img.shields.io/pypi/l/llm-holdem-34j.svg?style=flat-square" alt="License">
</p>

---

**Documentation**: <a href="https://llm-holdem-34j.readthedocs.io" target="_blank">https://llm-holdem-34j.readthedocs.io </a>

**Source Code**: <a href="https://github.com/34j/llm-holdem-34j" target="_blank">https://github.com/34j/llm-holdem-34j </a>

---

Let LLMs play Texas hold 'em — a lightweight, SpinGPT-inspired toolkit for training compact open-weight LLMs (default: `MinimaLabs/KLM-1.6-Chat` 99M full BF16 fine-tuning; also supports `Qwen/Qwen3.5-0.8B` LoRA) on **full 2–6 player No-Limit Texas Hold'em** with **rake**, **rolling opponent HUD history**, **escalating-blind tournaments**, **PokerBench 6-max GTO solver data**, **live Slumbot API evaluation**, and an **animated cross-platform (Android + Linux) PWA web UI**.

## Highlights

- **Full 2–6 Player Poker Engine**: Built on [PokerKit](https://github.com/uoftcprg/pokerkit) (`NoLimitTexasHoldem`) with exact hand evaluation, side pots, 2–6 player tables (`BTN/BB` up to `UTG/HJ/CO/BTN/SB/BB`), deep stacks (4–200 BB), **no-flop-no-drop rake** (`rake_pct` + `rake_cap_bb`), **rolling per-seat opponent HUD stats** (`VPIP`, `PFR`, `All-In%`), and SpinGPT compact prompts.
- **Tournament Mode & Action-Based Pacing**: Built-in escalating-blind schedules (`turbo_4k_5m`: 4k stack / 5 min levels `200→40k`; `deep_30k_3m`: 30k stack / 3 min levels `200→60k`) with realistic action timing (`15s` new hand, `2s` preflop fold/bet, `4s` preflop call/3-bet, `10s` postflop) scaled by `0.5x`, `1x`, or `2x` pace.
- **Animated Cross-Platform PWA GUI**: Mobile-first Android + Linux web table (`llm-holdem-34j serve`) with sequential animated opponent bet/raise/all-in callout badges, seat glow, pot pulse, facing-bet alerts, live 2–6p layout, rake/tournament/pace controls, and per-seat HUD badges.
- **Real GTO + Verifiable RL Stack**: Combines `RZ412/PokerBench` (6-max 100 BB CFR/GTO solver data) with 2–6p cash/rake/HUD/tournament self-play via TRL `SFTTrainer` + `GRPOTrainer`, plus live **Slumbot 200 BB HU API** (`eval-slumbot`) and `eval-pokerbench`.

## Installation

Core package (PokerKit engine, bots, dataset generator, metrics, CLI):

```shell
pip install llm-holdem-34j
```

With GPU training & LLM inference dependencies (`torch`, `transformers`, `trl`, `peft`, `liger-kernel`, `datasets`, `accelerate`):

```shell
pip install "llm-holdem-34j[train]"
```

## Quickstart

```shell
# 1. Generate SpinGPT-formatted datasets with per-action EV annotations
llm-holdem-34j generate --output data/train_sft.jsonl --num-decisions 10000 --seed 42 --mc-samples 64 --workers 4
llm-holdem-34j generate --output data/train_grpo.jsonl --num-decisions 1500 --seed 100 --mc-samples 64 --min-ev-spread 0.5 --workers 4
llm-holdem-34j generate --output data/test.jsonl --num-decisions 500 --seed 999 --mc-samples 64 --workers 4

# 2. Stage 1: LoRA SFT (default: Qwen/Qwen3.5-0.8B, all-linear LoRA)
llm-holdem-34j train-sft --train-path data/train_sft.jsonl --eval-path data/test.jsonl --output-dir runs/sft

# 3. Stage 2: Online GRPO with verifiable monotonic EV-advantage poker rewards
llm-holdem-34j train-grpo --train-path data/train_grpo.jsonl --sft-adapter-dir runs/sft --output-dir runs/grpo --max-steps 80

# 4. Evaluate offline metrics and live PokerKit gameplay
llm-holdem-34j eval-offline runs/sft --test-path data/test.jsonl
llm-holdem-34j eval-play --hero runs/sft --opponents calling_station --num-hands 200

# 5. Evaluate on PokerBench 6-max GTO and live Slumbot (200 BB HU)
llm-holdem-34j eval-pokerbench runs/sft --max-samples 1500
llm-holdem-34j eval-slumbot runs/sft --num-hands 100

# 6. Launch the animated Android + Linux PWA Web UI (2-6p, rake, tournaments)
llm-holdem-34j serve --opponent runs/sft --players 6 --starting-stack-bb 100 --rake-pct 0.05
```

## Benchmark Results: Round 2 (`SmolLM2-360M-Instruct` 362M, Colab L4) vs Round 1 (`KLM-1.6-Chat` 99M)

Trained all 362M parameters of `HuggingFaceTB/SmolLM2-360M-Instruct` in full BF16 with Liger-Kernel on a Google Colab **NVIDIA L4 (23 GB)** across **3 stages**:
1. **Stage 1 SFT**: Full 165k mixed corpus (`120k RZ412/PokerBench` 6-max CFR/GTO + `45k` 2–6p Cash/Rake/HUD/Tournament, 1.0 epoch).
2. **Stage 2 On-Policy DAgger**: `10k` on-policy decisions + `15k` PokerBench GTO (1.0 epoch) to eliminate distribution shift and illegal moves.
3. **Stage 3 Verifiable-Reward GRPO**: `250` online RL steps (`beta=0.10`) on high-EV-spread 2–6p/Rake/HUD/Tournament spots.

### Offline Benchmarks (Held-Out Exact / F1 / MAPE / Raw Illegal Rate)

| Model | `RZ412/PokerBench` 6-max GTO (1,500) | 2–6p Cash / Rake / HUD / Tourn (1,000) |
| --- | --- | --- |
| Round 1 `KLM-1.6-Chat` (99M, 4.8k ex) | 49.2% Exact / 39.6% F1 / 14.4% MAPE / 3.5% Illegal | 61.9% Exact / 33.9% F1 / 3.3% Illegal |
| Round 2 `SmolLM2-360M` Stage 1 SFT (165k) | 70.5% Exact / 64.4% F1 / 5.5% MAPE / 2.6% Illegal | 84.1% Exact / 72.9% F1 / **0.1% Illegal** |
| Round 2 `SmolLM2-360M` Stage 2 DAgger | **70.8% Exact / 65.2% F1 / 4.1% MAPE** / 2.3% Illegal | 84.2% Exact / 73.0% F1 / **0.1% Illegal** |
| Round 2 `SmolLM2-360M` Stage 3 GRPO | 70.7% Exact / 64.8% F1 / 4.8% MAPE / **2.3% Illegal** | **84.6% Exact / 85.0% Tol / 73.6% F1 / 0.1% Illegal** |

### Scientific Live Gameplay (Duplicate-Deal 95% CIs, Two-Sided z-Test p-Values & Raw Illegal Rates)

All Heads-Up PokerKit matches use **duplicate dealing** (paired deals with seats swapped on identical decks to cut card-luck variance) and rolling per-seat `SessionHUD` stats. Slumbot matches use polite sequential `0.4s`-throttled requests (`slumbot.com` 200 BB HU, capped-shove); `n.s.` denotes `p >= 0.05` (not statistically distinguishable from 0 BB/100 at that sample size).

| Matchup (100 BB unless noted) | Round 1 `KLM-1.6` (99M) | Round 2 `SmolLM2-360M` (`stage3_grpo`) |
| --- | --- | --- |
| vs `random` (HU dup) | -222.6 ± 660.7 [n.s. p=0.51] (200h, 2.74% ill.) | **+703.1 ± 414.0 [p<0.001]** (400h, **0.00% ill.**) |
| vs `calling_station` (HU dup) | -22.5 ± 14.2 [p=0.002] (200h, 18.62% ill.) | **+762.2 ± 357.3 [p<0.001]** (400h, **0.00% ill.**) |
| vs `lag` (HU dup) | -195.6 ± 96.4 [p<0.001] (200h, 8.83% ill.) | **+571.3 ± 323.2 [p<0.001]** (400h, **0.00% ill.**) |
| vs `allin_maniac` (HU dup, HUD) | +56.7 ± 975.2 [n.s. p=0.91] (200h, 2.82% ill.) | +409.7 ± 436.9 [n.s. p=0.07] (400h, 0.47% ill.) |
| vs `nit` (HU dup) | -1.2 ± 2.1 [n.s. p=0.25] (200h, 2.68% ill.) | -29.8 ± 133.6 [n.s. p=0.66] (400h, **0.00% ill.**) |
| vs `equity_gto` (HU dup) | -490.9 ± 697.9 [n.s. p=0.17] (100h, 6.87% ill.) | -585.0 ± 367.7 [p=0.002] (200h, **0.00% ill.**) |
| 6-Max Full Ring (5% rake, HUD) | +348.9 ± 1588.8 [n.s. p=0.67] (200h, 0.00% ill.) | +450.6 ± 700.3 [n.s. p=0.21] (400h, **0.00% ill.**) |
| **Live Slumbot API** (200 BB HU, 0.4s delay) | -52.5 ± 118.8 [n.s. p=0.39] (100h) | -26.4 ± 213.8 [n.s. p=0.81] (200h) |

## Benchmark Results (RTX 4070 SUPER 12 GB, < 10 min total)

Trained `Qwen/Qwen3-0.6B` (BF16, LoRA `r=16, alpha=32`, Liger-Kernel) on 10k SFT decisions (2 epochs, 6m 46s) + 80 GRPO steps (1m 15s):

### Offline Metrics (500 held-out decisions)

| Model | Exact Acc | Tolerant Acc (±0.5 BB) | Macro F1 | MAE (BB) | MAPE | Illegal Rate | EV Regret (BB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot `Qwen/Qwen3-0.6B` | 1.6% | 1.6% | 1.5% | 0.00 | 0.0% | 97.0% | 10.763 |
| Stage 1 SFT (`runs/sft`) | **80.2%** | **80.8%** | **61.6%** | **0.06** | **2.8%** | **0.0%** | **0.471** |
| Stage 2 GRPO (`runs/grpo`) | 77.6% | 78.4% | 57.1% | 0.09 | 3.9% | **0.0%** | 0.501 |

### Live PokerKit Gameplay (200 hands each, 0.00% illegal moves)

| Matchup | Format | `runs/sft` (BB/100) | `runs/grpo` (BB/100) |
| --- | --- | ---: | ---: |
| vs `random` | 2p HU | +122.6 ± 180.2 | -7.4 ± 200.7 |
| vs `calling_station` | 2p HU | **+125.2 ± 97.4** | **+82.2 ± 76.6** |
| vs `lag` | 2p HU | +56.6 ± 159.7 | -37.2 ± 177.5 |
| vs `random + lag` | 3p Spin & Go | +176.5 ± 239.3 | +168.8 ± 233.2 |

## Benchmark Results (Google Colab Tesla T4 15 GB, `Qwen/Qwen3.5-0.8B`)

Trained `Qwen/Qwen3.5-0.8B` (FP16, `all-linear` LoRA `r=16, alpha=32`) on 4k high-precision (`mc_samples=64`) SFT decisions (120 steps, 6m 21s) + 40 GRPO steps on high-EV-spread (`min_ev_spread=0.5`) spots (1m 21s):

| Model | Exact Acc | Illegal Rate | EV Regret (BB) | Live vs `calling_station` (100 hands, seed 7) |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot `Qwen/Qwen3.5-0.8B` | 0.0% | 100.0% | 11.449 | — |
| Stage 1 SFT (`runs/sft`) | **74.3%** | **0.0%** | 0.614 | -18.0 ± 32.9 BB/100 (0.00% illegal) |
| Stage 2 GRPO (`runs/grpo`) | 73.7% | **0.0%** | **0.601** | **+27.0 ± 31.7 BB/100** (0.00% illegal) |
