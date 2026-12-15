"""packaging/sim_server_smoke.sh with a stand-in python: a server that dies at startup must end the smoke run at once
instead of leaving the client polling /health for --wait seconds while the run holds the card lock."""

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

SHIM = f"""#!/bin/sh
case "$*" in
  *"-m uvicorn"*) echo "Application startup failed" >&2; exit 3 ;;
  *smoke_test.py*) exec sleep 60 ;;
  *) exec {sys.executable} "$@" ;;
esac
"""


def test_a_server_that_exits_at_startup_ends_the_smoke_run(tmp_path):
    shim = tmp_path / "bin" / "python"
    shim.parent.mkdir()
    shim.write_text(SHIM)
    shim.chmod(0o755)
    env = dict(os.environ, PATH=f"{shim.parent}:{os.environ['PATH']}", PORT="20398", PYTHONPATH="")
    t0 = time.monotonic()
    run = subprocess.run(["bash", str(REPO / "packaging" / "sim_server_smoke.sh"), "fast", "text", "1",
                          str(tmp_path / "out")], cwd=REPO, env=env, capture_output=True, text=True, timeout=50)
    assert time.monotonic() - t0 < 20, "the smoke client kept waiting on a dead server"
    assert run.returncode != 0
    assert "server exited before the smoke test finished" in run.stdout


def test_a_finished_smoke_test_stops_the_live_server_and_keeps_its_exit_code(tmp_path):
    shim = tmp_path / "bin" / "python"
    shim.parent.mkdir()
    shim.write_text(SHIM.replace('echo "Application startup failed" >&2; exit 3', "exec sleep 60")
                    .replace("exec sleep 60 ;;\n  *) exec", "exit 4 ;;\n  *) exec"))
    shim.chmod(0o755)
    env = dict(os.environ, PATH=f"{shim.parent}:{os.environ['PATH']}", PORT="20399", PYTHONPATH="")
    run = subprocess.run(["bash", str(REPO / "packaging" / "sim_server_smoke.sh"), "fast", "text", "1",
                          str(tmp_path / "out")], cwd=REPO, env=env, capture_output=True, text=True, timeout=50)
    assert run.returncode == 4 and "smoke exit 4" in run.stdout
