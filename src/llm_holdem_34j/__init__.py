"""LLM Hold 'em 34j: Let LLMs play No-Limit Texas Hold'em (SpinGPT-inspired)."""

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
from llm_holdem_34j.pokerbench import convert_pokerbench_row, load_pokerbench_records
from llm_holdem_34j.slumbot import SlumbotResult, evaluate_slumbot
from llm_holdem_34j.tournament import (
    TOURNAMENT_STRUCTURES,
    OpponentStats,
    SessionHUD,
    TournamentClock,
    TournamentStructure,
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
    "TOURNAMENT_STRUCTURES",
    "Action",
    "AllInManiacBot",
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
    "NitBot",
    "OfflineMetrics",
    "OpenAICompatBot",
    "OpponentStats",
    "RandomBot",
    "SFTTrainConfig",
    "SessionHUD",
    "SlumbotResult",
    "TournamentClock",
    "TournamentStructure",
    "__version__",
    "compute_offline_metrics",
    "convert_pokerbench_row",
    "evaluate_match",
    "evaluate_slumbot",
    "generate_dagger_dataset",
    "generate_dataset",
    "load_jsonl",
    "load_pokerbench_records",
    "parse_action",
    "sanitize_action",
    "save_jsonl",
    "score_poker_completion",
    "serve_app",
    "train_grpo",
    "train_sft",
]
