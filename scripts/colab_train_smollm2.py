"""Colab L4/A100/G4 training orchestrator with anti-T4 check and 9-min keepalive chunks.

Behavior:
1. Every 72s (1.2 min), randomly picks one of L4 / A100 / G4 (L4 weighted 50%,
   A100 25%, G4 25%) and attempts `COLAB_CLI_ASSIGN_RETRIES=0 colab new -s poker-train --gpu <G>`.
2. Immediately checks `nvidia-smi` on the assigned VM. If Colab silently fell back
   to a T4 (or non-target GPU), stops the session, waits 72s, and retries.
3. Once an L4/A100/G4 is secured, installs `llm-holdem-34j[train]` from GitHub,
   uploads our prebuilt 165k dataset archive, and executes `run_smollm2_360m_experiment.py`
   in 9-minute chunks (`MAX_WALL_TIME_SEC=540`), running a tiny keepalive snippet
   between every chunk so Colab never disconnects for inactivity.
4. Downloads the final checkpoints + `summary.json` locally and stops the Colab VM.
"""

from __future__ import annotations

import datetime
import os
import random
import subprocess  # noqa: S404
import sys
import tarfile
import time
from pathlib import Path

SESSION = "poker-train"
RETRY_SLEEP_SEC = 72.0
CHUNK_WALL_SEC = 540
TARGET_GPUS = ("L4", "A100", "G4")
TARGET_WEIGHTS = (0.50, 0.25, 0.25)
REPO_URL = "https://github.com/34j/llm-holdem-34j.git"


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.datetime.now(tz=datetime.UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _colab_exec(
    code: str,
    *,
    timeout: float = 0.0,
    wall_timeout: float = 900.0,
) -> subprocess.CompletedProcess[str]:
    cmd = ["colab", "exec", "-s", SESSION, "--timeout", str(timeout)]
    for attempt in range(2):
        try:
            return subprocess.run(  # noqa: S603
                cmd,
                input=code,
                text=True,
                capture_output=True,
                check=False,
                timeout=wall_timeout,
            )
        except subprocess.TimeoutExpired:
            if attempt == 1:
                return subprocess.CompletedProcess(
                    cmd,
                    returncode=124,
                    stdout="",
                    stderr=f"colab exec timed out after {wall_timeout}s",
                )
    return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="unreachable")


def _check_existing_gpu(log_path: Path) -> str | None:
    chk = _colab_exec(
        "import subprocess; print(subprocess.check_output("
        "['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader']"
        ").decode().strip())",
        timeout=30.0,
    )
    if chk.returncode != 0:
        return None
    gpu_info = chk.stdout.strip()
    upper = gpu_info.upper()
    if any(tok in upper for tok in ("L4", "A100", "G4")) and "T4" not in upper:
        _log(f"Reusing active Colab GPU session '{SESSION}': {gpu_info}", log_path)
        return gpu_info
    return None


def _acquire_gpu(log_path: Path, max_attempts: int = 120) -> str:
    existing = _check_existing_gpu(log_path)
    if existing is not None:
        return existing
    env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
    for attempt in range(1, max_attempts + 1):
        gpu = random.choices(TARGET_GPUS, weights=TARGET_WEIGHTS, k=1)[0]
        _log(f"Attempt {attempt}: requesting Colab {gpu} (COLAB_CLI_ASSIGN_RETRIES=0)...", log_path)
        res = subprocess.run(  # noqa: S603
            ["colab", "new", "-s", SESSION, "--gpu", gpu],  # noqa: S607
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout).strip().splitlines()[-2:]
            _log(f"  Assign failed for {gpu}: {' | '.join(err_tail)}", log_path)
            time.sleep(RETRY_SLEEP_SEC)
            continue

        # Verify actual GPU (Colab sometimes silently downgrades to T4)
        chk = _colab_exec(
            "import subprocess; print(subprocess.check_output("
            "['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader']"
            ").decode().strip())",
            timeout=60.0,
        )
        gpu_info = chk.stdout.strip()
        _log(f"  Assigned GPU check: {gpu_info!r}", log_path)
        upper = gpu_info.upper()
        if any(tok in upper for tok in ("L4", "A100", "G4")) and "T4" not in upper:
            _log(f"  SUCCESS: Secured target Colab GPU: {gpu_info}", log_path)
            return gpu_info

        _log("  Silently downgraded to T4/non-target! Stopping session and retrying...", log_path)
        subprocess.run(  # noqa: S603
            ["colab", "stop", "-s", SESSION],  # noqa: S607
            check=False,
            capture_output=True,
        )
        time.sleep(RETRY_SLEEP_SEC)

    msg = f"Failed to acquire L4/A100/G4 after {max_attempts} attempts."
    raise RuntimeError(msg)


def _pack_dataset(data_dir: Path, archive_path: Path) -> Path:
    if archive_path.exists():
        return archive_path
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for fname in (
            "train_sft_mixed.jsonl",
            "train_grpo_8k.jsonl",
            "test_pokerbench_1500.jsonl",
            "test_pokerkit_1000.jsonl",
        ):
            fpath = data_dir / fname
            if fpath.exists():
                tf.add(fpath, arcname=fname)
    return archive_path


def main() -> None:
    """Acquire Colab L4/A100/G4, run 9-min chunked training with keepalives, download weights."""
    work_dir = Path("smollm2_360m_experiment").resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "colab_orchestrator.log"

    archive = _pack_dataset(Path("klm16_experiment/data").resolve(), work_dir / "poker_data.tar.gz")
    _log(f"Prepared dataset archive: {archive} ({archive.stat().st_size / 1e6:.1f} MB)", log_path)

    gpu_info = _acquire_gpu(log_path)
    chk_data = _colab_exec(
        "import os; print('HAS_DATA' if os.path.exists('/content/data/train_sft_mixed.jsonl') "
        "else 'NO_DATA')",
        timeout=30.0,
    )
    if "HAS_DATA" not in chk_data.stdout:
        _log(f"Uploading dataset archive to Colab ({gpu_info})...", log_path)
        up = subprocess.run(  # noqa: S603
            ["colab", "upload", "-s", SESSION, str(archive), "/content/poker_data.tar.gz"],  # noqa: S607
            text=True,
            capture_output=True,
            check=False,
        )
        if up.returncode != 0:
            _log(f"Upload error: {up.stdout} {up.stderr}", log_path)
            raise SystemExit(1)

    _log("Updating repo on Colab...", log_path)
    setup_code = f"""
import os, subprocess, tarfile
if not os.path.exists("/content/data/train_sft_mixed.jsonl"):
    os.makedirs("/content/data", exist_ok=True)
    with tarfile.open("/content/poker_data.tar.gz", "r:gz") as tf:
        tf.extractall("/content/data")
if not os.path.exists("/content/llm-holdem-34j"):
    subprocess.run(["git", "clone", "{REPO_URL}", "/content/llm-holdem-34j"], check=True)
    subprocess.run(["pip", "install", "-q", "-e", "/content/llm-holdem-34j[train]"], check=True)
else:
    subprocess.run(["git", "-C", "/content/llm-holdem-34j", "pull", "--ff-only"], check=True)
print("COLAB_SETUP_OK")
"""
    setup_res = _colab_exec(setup_code, timeout=300.0)
    _log(f"Setup output tail: {setup_res.stdout.strip()[-300:]}", log_path)
    if "COLAB_SETUP_OK" not in setup_res.stdout:
        _log(f"Setup stderr: {setup_res.stderr[-500:]}", log_path)
        raise SystemExit(1)

    # Run training in 9-minute chunks with a tiny keepalive snippet between every chunk
    for chunk_idx in range(1, 25):
        _log(f"=== Colab Training Chunk {chunk_idx} (max {CHUNK_WALL_SEC}s) ===", log_path)
        chunk_code = f"""
import os, subprocess
env = dict(os.environ)
env["WORK_DIR"] = "/content/work"
env["DATA_DIR"] = "/content/data"
env["SFT_EPOCHS"] = "1.0"
env["MAX_WALL_TIME_SEC"] = "{CHUNK_WALL_SEC}"
res = subprocess.run(
    ["python3", "/content/llm-holdem-34j/scripts/run_smollm2_360m_experiment.py"],
    env=env,
    check=False,
)
print("CHUNK_EXIT_CODE:", res.returncode)
done = os.path.exists("/content/work/runs/stage3_grpo/.DONE")
print("ALL_STAGES_DONE:", done)
"""
        c_res = _colab_exec(chunk_code, timeout=0.0)
        tail = "\n".join(c_res.stdout.strip().splitlines()[-12:])
        _log(f"Chunk {chunk_idx} output:\n{tail}", log_path)
        if c_res.stderr.strip():
            _log(f"Chunk {chunk_idx} stderr tail:\n{c_res.stderr.strip()[-400:]}", log_path)

        # Tiny meaningless keepalive snippet to reset Colab idle timer
        ka = _colab_exec(
            f"import time; print('keepalive', {chunk_idx}, 1 + 1, round(time.time()))",
            timeout=30.0,
            wall_timeout=60.0,
        )
        _log(f"Keepalive snippet: {ka.stdout.strip()}", log_path)

        if "ALL_STAGES_DONE: True" in c_res.stdout:
            _log("ALL 3 STAGES COMPLETE ON COLAB!", log_path)
            break

    # Pack and download final checkpoints + summary.json
    _log("Packing final checkpoints on Colab...", log_path)
    pack_code = """
import os, tarfile
targets = (
    "summary.json",
    "experiment.log",
    "runs/stage1_sft",
    "runs/stage2_dagger",
    "runs/stage3_grpo",
)
with tarfile.open("/content/smollm2_results.tar.gz", "w:gz") as tf:
    for rel in targets:
        p = os.path.join("/content/work", rel)
        if os.path.exists(p):
            # Exclude intermediate checkpoint-* subdirs to keep download compact
            tf.add(p, arcname=rel, filter=lambda ti: None if "/checkpoint-" in ti.name else ti)
print("PACK_OK", os.path.getsize("/content/smollm2_results.tar.gz"))
"""
    _colab_exec(pack_code, timeout=300.0)
    dl_path = work_dir / "smollm2_results.tar.gz"
    _log(f"Downloading results to {dl_path}...", log_path)
    subprocess.run(  # noqa: S603
        ["colab", "download", "-s", SESSION, "/content/smollm2_results.tar.gz", str(dl_path)],  # noqa: S607
        check=True,
    )
    with tarfile.open(dl_path, "r:gz") as tf:
        tf.extractall(work_dir)  # noqa: S202
    _log("Extracted Colab results locally. Stopping Colab session...", log_path)
    subprocess.run(["colab", "stop", "-s", SESSION], check=False)  # noqa: S603, S607
    _log("COLAB ORCHESTRATION FINISHED CLEANLY!", log_path)


if __name__ == "__main__":
    main()
