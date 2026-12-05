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

## Benchmark Results (`MinimaLabs/KLM-1.6-Chat` 99M, Full BF16 FT on RTX 4070 SUPER 12 GB)

Trained all 99M parameters of `MinimaLabs/KLM-1.6-Chat` in BF16 on a mixed corpus of `120k RZ412/PokerBench` (real 6-max 100 BB CFR/GTO solver decisions) + `45k` 2–6p Cash/Rake/HUD/Tournament decisions (`200` optimizer steps × batch 24, ~33 min):

### Offline Benchmarks

| Test Split | Examples | Exact Acc | Macro F1 | MAPE | Illegal Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RZ412/PokerBench` 6-max GTO (held-out) | 1,500 | **49.2%** | 39.6% | 14.4% | 3.5% |
| 2–6p Cash / Rake / HUD / Tournament | 1,000 | **61.9%** | 33.9% | 0.0% | 3.3% |

### Live Gameplay (Slumbot 200 BB HU + PokerKit 2p & 6-Max with Rolling HUD)

| Matchup | Format | Result (BB/100) | Illegal Rate |
| --- | --- | ---: | ---: |
| **Live Slumbot API** (`slumbot.com`, 50 hands) | 2p 200 BB HU (capped-shove) | **-11.0 ± 172.9** | — |
| vs `allin_maniac` (20 hands, rolling HUD) | 2p 100 BB HU | **+961.5** | 4.55% |
| vs `random` (30 hands, rolling HUD) | 2p 100 BB HU | **+461.3** | 1.10% |
| vs `calling_station` (30 hands, rolling HUD) | 2p 100 BB HU | -31.7 | 18.75% |
| 6-Max Full Ring (`allin_maniac+nit+calling_station+lag+random`, 5% rake) | 6p 100 BB | -908.5 (20h) | **0.00%** |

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
