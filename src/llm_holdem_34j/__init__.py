"""LLM Hold 'em 34j: Let LLMs play No-Limit Texas Hold'em (SpinGPT-inspired)."""

from llm_holdem_34j.bots import (
    Bot,
    CallingStationBot,
    EquityGTOBot,
    LooseAggressiveBot,
    RandomBot,
)
from llm_holdem_34j.dataset import (
    DecisionRecord,
    generate_dagger_dataset,
    generate_dataset,
    load_jsonl,
    save_jsonl,
)
from llm_holdem_34j.engine import (
    Action,
    HoldemHand,
    LegalActionInfo,
    parse_action,
    sanitize_action,
)
from llm_holdem_34j.metrics import (
    MatchResult,
    OfflineMetrics,
    compute_offline_metrics,
    evaluate_match,
)
from llm_holdem_34j.training import (
    DEFAULT_MODEL_ID,
    GRPOTrainConfig,
    SFTTrainConfig,
    score_poker_completion,
    train_grpo,
    train_sft,
)
from llm_holdem_34j.web import GameSession, OpenAICompatBot, serve_app

__version__ = "0.0.0"

__all__ = [
    "DEFAULT_MODEL_ID",
    "Action",
    "Bot",
    "CallingStationBot",
    "DecisionRecord",
    "EquityGTOBot",
    "GRPOTrainConfig",
    "GameSession",
    "HoldemHand",
    "LegalActionInfo",
    "LooseAggressiveBot",
    "MatchResult",
    "OfflineMetrics",
    "OpenAICompatBot",
    "RandomBot",
    "SFTTrainConfig",
    "__version__",
    "compute_offline_metrics",
    "evaluate_match",
    "generate_dagger_dataset",
    "generate_dataset",
    "load_jsonl",
    "parse_action",
    "sanitize_action",
    "save_jsonl",
    "score_poker_completion",
    "serve_app",
    "train_grpo",
    "train_sft",
]
