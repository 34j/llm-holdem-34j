"""Test running llm_holdem_34j as a Python module."""

from __future__ import annotations

import subprocess  # noqa: S404
import sys


def test_can_run_as_python_module() -> None:
    """Run the CLI as a Python module."""
    result = subprocess.run(
        [sys.executable, "-m", "llm_holdem_34j", "--help"],
        check=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert b"Let LLMs play Texas hold 'em" in result.stdout
