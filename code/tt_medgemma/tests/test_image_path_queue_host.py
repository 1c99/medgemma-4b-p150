"""jobs/run_queue.sh and jobs/queue_status.sh: the detached ttsim job queue, driven with fake jobs on the host."""

import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "jobs" / "run_queue.sh"
STATUS = ROOT / "jobs" / "queue_status.sh"
TAG = "test-queue"
pytestmark = pytest.mark.skipif(not RUNNER.is_file(),
                                reason="jobs/ is development tooling of the source repo and does not ship")


def write_jobs(tmp: Path, lines) -> Path:
    p = tmp / "q.jobs"
    p.write_text("# fake queue\n\n" + "\n".join(lines) + "\n")
    return p


def run_queue(jobs: Path, logs: Path, n: int, timeout: float = 60) -> subprocess.CompletedProcess:
    env = dict(os.environ, QUEUE_POLL="0.1", QUEUE_ROOT=str(jobs.parent))
    return subprocess.run(["bash", str(RUNNER), str(jobs), str(logs), str(n), TAG], env=env, capture_output=True,
                          text=True, timeout=timeout)


def status(jobs: Path, logs: Path) -> str:
    return subprocess.run(["bash", str(STATUS), str(jobs), str(logs), TAG], capture_output=True, text=True,
                          timeout=30).stdout


def exit_code(logs: Path, job: str) -> str:
    return (logs / f"{job}.log.exit").read_text().strip()


def tracked(tmp: Path, name: str, seconds: float = 0.6, code: int = 0) -> str:
    """A job that records how many tracked jobs (and how many of its group) were live at its start."""
    group = name.split("_")[0]
    return (f"{name} - mkdir -p live; touch live/{name}; ls live | wc -l >> counts; ls live | grep -c '^{group}_' "
            f">> counts_{group}; echo {name} >> ran; sleep {seconds}; rm live/{name}; exit {code}")


def test_runs_every_job_once_with_at_most_n_concurrent(tmp_path):
    jobs = write_jobs(tmp_path, [tracked(tmp_path, f"a_{i}") for i in range(5)])
    logs = tmp_path / "logs"
    r = run_queue(jobs, logs, 2)
    assert r.returncode == 0, r.stderr
    assert all(exit_code(logs, f"a_{i}") == "0" for i in range(5))
    counts = [int(x) for x in (tmp_path / "counts").read_text().split()]
    assert max(counts) == 2, f"expected 2 concurrent jobs at most and at least once, saw {counts}"
    assert sorted((tmp_path / "ran").read_text().split()) == [f"a_{i}" for i in range(5)]


def test_second_run_skips_jobs_whose_exit_is_zero(tmp_path):
    jobs = write_jobs(tmp_path, [tracked(tmp_path, f"a_{i}", 0.1) for i in range(3)])
    logs = tmp_path / "logs"
    assert run_queue(jobs, logs, 2).returncode == 0
    assert run_queue(jobs, logs, 2).returncode == 0
    assert len((tmp_path / "ran").read_text().split()) == 3


def test_failed_job_runs_once_per_session_and_again_on_restart(tmp_path):
    jobs = write_jobs(tmp_path, ["bad - echo try >> tries; exit 3", "good - true"])
    logs = tmp_path / "logs"
    run_queue(jobs, logs, 2)
    assert exit_code(logs, "bad") == "3" and exit_code(logs, "good") == "0"
    assert (tmp_path / "tries").read_text().split() == ["try"]
    run_queue(jobs, logs, 2)
    assert (tmp_path / "tries").read_text().split() == ["try", "try"]


def test_jobs_sharing_a_lock_never_overlap_while_others_run_beside_them(tmp_path):
    lines = [tracked(tmp_path, "srv_1").replace("srv_1 -", "srv_1 port"),
             tracked(tmp_path, "srv_2").replace("srv_2 -", "srv_2 port"),
             tracked(tmp_path, "free_1")]
    jobs = write_jobs(tmp_path, lines)
    logs = tmp_path / "logs"
    assert run_queue(jobs, logs, 3).returncode == 0
    assert max(int(x) for x in (tmp_path / "counts_srv").read_text().split()) == 1
    assert max(int(x) for x in (tmp_path / "counts").read_text().split()) == 2, "the unlocked job ran beside one server"
    assert all(exit_code(logs, j) == "0" for j in ("srv_1", "srv_2", "free_1"))


def test_job_whose_recorded_process_is_alive_is_not_started_again(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    orphan = subprocess.Popen(["bash", "-c", "sleep 1.5; touch orphan_done", f"ALLC={TAG}:j1"], cwd=tmp_path)
    (logs / "j1.log.pid").write_text(f"{orphan.pid}\n")
    jobs = write_jobs(tmp_path, ["j1 - test -e orphan_done && echo after >> j1_runs || echo during >> j1_runs"])
    assert run_queue(jobs, logs, 2).returncode == 0
    orphan.wait()
    assert (tmp_path / "j1_runs").read_text().split() == ["after"]


def test_stale_pid_of_an_unrelated_process_does_not_block(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    other = subprocess.Popen(["sleep", "5"])
    try:
        (logs / "j1.log.pid").write_text(f"{other.pid}\n")
        jobs = write_jobs(tmp_path, ["j1 - echo ran >> j1_runs"])
        t = time.time()
        assert run_queue(jobs, logs, 1).returncode == 0
        assert time.time() - t < 4
        assert (tmp_path / "j1_runs").read_text().split() == ["ran"]
    finally:
        other.kill()


def test_stop_file_starts_nothing(tmp_path):
    jobs = write_jobs(tmp_path, ["j1 - echo ran >> j1_runs"])
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "STOP").write_text("")
    assert run_queue(jobs, logs, 1).returncode == 0
    assert not (tmp_path / "j1_runs").exists()
    assert "pending=1" in status(jobs, logs)


def test_every_job_process_carries_the_tag(tmp_path):
    jobs = write_jobs(tmp_path, ["j1 - ps -o args= -p $PPID > args", "j2 - echo $ALLC > env"])
    logs = tmp_path / "logs"
    assert run_queue(jobs, logs, 1).returncode == 0
    assert f"ALLC={TAG}:j1" in (tmp_path / "args").read_text(), "a one-command job is not exec'd away from its tag"
    assert (tmp_path / "env").read_text().split() == [f"{TAG}:j2"]


def test_status_counts_done_running_failed_pending(tmp_path):
    jobs = write_jobs(tmp_path, ["d - true", "f - true", "r - true", "p - true"])
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "d.log.exit").write_text("0\n")
    (logs / "f.log.exit").write_text("1\n")
    live = subprocess.Popen(["bash", "-c", "sleep 5; true", f"ALLC={TAG}:r"])
    try:
        (logs / "r.log.pid").write_text(f"{live.pid}\n")
        out = status(jobs, logs)
    finally:
        live.kill()
    assert "done=1 running=1 failed=1 pending=1 total=4" in out
