"""CLI smoke tests for llm-holdem-34j."""

from __future__ import annotations

import subprocess  # noqa: S404
import sys
from pathlib import Path


def test_cli_generate_and_eval_play(tmp_path: Path) -> None:
    """CLI generate and eval-play subcommands run end-to-end."""
    out_file = tmp_path / "sample.jsonl"
    res_gen = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "llm_holdem_34j",
            "generate",
            "--output",
            str(out_file),
            "--num-decisions",
            "10",
            "--mc-samples",
            "8",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Saved 10 decisions" in res_gen.stdout
    assert out_file.exists()

    res_play = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_holdem_34j",
            "eval-play",
            "--hero",
            "calling_station",
            "--opponents",
            "random",
            "--num-hands",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "BB/100" in res_play.stdout
