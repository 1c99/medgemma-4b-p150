"""The pip project, its lock and the container manifest agree (source repo only: these files sit next to code/)."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def name(req: str) -> str:
    return re.split(r"[<>=!~\[; ]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


@pytest.fixture(scope="module")
def project():
    if not (ROOT / "pyproject.toml").is_file():
        pytest.skip("not a source checkout")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_lock_pins_every_dependency(project):
    lock = {name(x): x for x in (ROOT / "requirements.lock").read_text().splitlines() if "==" in x and not x.startswith("#")}
    for req in project["dependencies"] + project["optional-dependencies"]["server"]:
        assert name(req) in lock, f"{req} missing from requirements.lock"
        pin = re.search(r"==([\w.+-]+)", req)
        assert not pin or lock[name(req)].endswith("==" + pin.group(1)), f"{req} vs {lock[name(req)]}"


def test_manifest_runtime_packages_are_project_dependencies(project):
    yaml = pytest.importorskip("yaml")
    manifest = yaml.safe_load((ROOT / "tt-model.yaml").read_text())
    deps = {name(x): x for x in project["dependencies"]}
    for req in manifest["runtime"]["packages"]:
        if name(req) == "torch":
            # The images torch is tt-metal 18b718f8s pin (CPU wheel); the pip project takes torch from the tt-metal env.
            assert req == "torch==2.11.0", req
            continue
        assert deps.get(name(req)) == req, f"runtime.packages {req!r} != pyproject {deps.get(name(req))!r}"
    assert manifest["weights"]["revision"] == manifest["serve"]["env"]["TT_WEIGHTS_REVISION"]


def test_top_level_copies_are_the_shipped_ones():
    for top, shipped in (("PYTHON.md", "code/PYTHON.md"),):
        if (ROOT / top).is_file():
            assert (ROOT / top).read_bytes() == (ROOT / shipped).read_bytes(), f"{top} != {shipped}"


def test_no_agent_state_or_build_output_is_tracked():
    import subprocess

    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        pytest.skip("source repo only")
    tracked = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True).stdout
    bad = [f for f in tracked.splitlines() if f.startswith(".omc/") or ".egg-info/" in f]
    assert not bad, bad


def test_no_model_derivative_tensors_are_tracked_or_trackable():
    """Device activations and goldens are HAI-DEF model derivatives: none is committed, and git ignores where they land."""
    import subprocess

    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        pytest.skip("source repo only")
    tracked = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True).stdout
    bad = [f for f in tracked.splitlines() if f.endswith((".pt", ".safetensors", ".npy", ".npz"))]
    assert not bad, bad
    landing = ["packaging/evidence/p150/features/x.pt",
               "packaging/evidence/p150/medgemma-1.5-4b-it/features/x.pt",
               "code/tt_medgemma/tests/goldens/medgemma-4b-it/vision/x.pt",
               "code/tt_medgemma/tests/goldens/medgemma-1.5-4b-it/vision/x.pt"]
    ignored = subprocess.run(["git", "-C", str(root), "check-ignore", "--no-index", *landing],
                             capture_output=True, text=True).stdout.split()
    assert sorted(ignored) == sorted(landing), sorted(set(landing) - set(ignored))
