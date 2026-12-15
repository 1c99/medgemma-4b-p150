"""jobs/p150_queue.sh with a stand-in flock and env: the .exit files committed with the evidence must not make a fresh
run skip its jobs; only RESUME=1 skips a job whose last exit was 0."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(not (REPO / "jobs" / "p150_queue.sh").is_file(),
                                reason="jobs/ is development tooling of the source repo and does not ship")


def run_queue(tmp_path, resume: bool, cmd: str = "echo ran >> ran.txt", check: bool = True) -> str:
    root = tmp_path / "repo"
    (root / "jobs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "jobs" / "p150_queue.sh", root / "jobs" / "p150_queue.sh")
    (root / "jobs" / "p150_env.sh").write_text(f'cd "{root}"\n')
    logs = root / "packaging" / "evidence" / "p150" / "logs"
    if not logs.exists():
        logs.mkdir(parents=True)
        (logs / "done_job.log.exit").write_text("0\n")
    (root / "t.jobs").write_text(f"done_job - {cmd}\n")
    shim = tmp_path / "bin" / "flock"
    shim.parent.mkdir(exist_ok=True)
    shim.write_text('#!/bin/sh\nshift\nexec "$@"\n')
    shim.chmod(0o755)
    env = dict(os.environ, PATH=f"{shim.parent}:{os.environ['PATH']}", HOME=str(tmp_path))
    if resume:
        env["RESUME"] = "1"
    subprocess.run(["bash", "jobs/p150_queue.sh", "t.jobs"], cwd=root, env=env, check=check, capture_output=True, timeout=30)
    return (root / "ran.txt").read_text() if (root / "ran.txt").exists() else ""


def test_a_fresh_run_reruns_a_job_whose_committed_exit_is_zero(tmp_path):
    assert run_queue(tmp_path, resume=False) == "ran\n"


def test_resume_skips_a_job_whose_last_exit_is_zero(tmp_path):
    assert run_queue(tmp_path, resume=True) == ""


def test_resume_reruns_a_job_whose_run_was_killed_before_it_wrote_its_exit(tmp_path):
    """A queue killed mid-job must not leave the previous run's exit 0 behind for RESUME=1 to trust."""
    run_queue(tmp_path, resume=False, cmd="echo ran >> ran.txt; kill -9 $PPID", check=False)
    assert run_queue(tmp_path, resume=True) == "ran\nran\n"
