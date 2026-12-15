"""The ready-to-file Gemma3 image-mask package (packaging/upstream/gemma3-image-mask) does what its issue claims."""

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "packaging" / "upstream" / "gemma3-image-mask"
METAL = Path(os.environ.get("TT_METAL_PIN_ROOT") or ROOT.parents[1] / "env" / "tt-model-manager" / ".tt-metal-18b718f8")

if not PKG.is_dir():
    pytest.skip("not a source checkout", allow_module_level=True)


def draft(rel: str) -> Path:
    """An unfiled issue or PR draft; the public repo does not ship them, so the tests that read one skip there."""
    path = PKG.parent / rel
    if not path.is_file():
        pytest.skip(f"{rel} is an unfiled draft, not in this checkout")
    return path


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"upstream_{name}", PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_repro_shows_image_tokens_attend_bidirectionally_only_with_token_type_ids():
    r = load("repro_cpu").run()
    assert r["attn_to_later_image_tokens"]["with_token_type_ids"] > 0.05
    assert r["attn_to_later_image_tokens"]["without_token_type_ids"] == 0.0
    assert r["max_abs_change"]["image_rows"] > 1e-3, "dropping token_type_ids must change the image rows"
    assert r["max_abs_change"]["text_rows_before_image"] == 0.0, "text before the image is causal either way"
    assert r["patch_mask_equals_hf"] is True


def rows(patched_img, patched_img_causal, unpatched_img, unpatched_img_causal, text=0.99995):
    pcc = {}
    for variant, (m, c) in {"patched": (patched_img, patched_img_causal), "unpatched": (unpatched_img, unpatched_img_causal)}.items():
        pcc[(variant, "image", "hf_image")], pcc[(variant, "image", "hf_causal")] = m, c
        pcc[(variant, "text", "hf_image")] = pcc[(variant, "text", "hf_causal")] = text
    return pcc


def test_gate_passes_when_each_run_tracks_its_own_hf_mask():
    v = load("gate").verdict(rows(0.9994, 0.9985, 0.9986, 0.9995))
    assert v["pass"], v


def test_gate_fails_when_the_patched_run_looks_causal():
    v = load("gate").verdict(rows(0.9986, 0.9995, 0.9986, 0.9995))
    assert not v["pass"]
    assert not v["checks"]["patched image rows track HF with the image mask"]


def test_gate_fails_below_the_frozen_bars():
    g = load("gate")
    assert not g.verdict(rows(0.9980, 0.9970, 0.9986, 0.9995))["pass"]
    assert not g.verdict(rows(0.9994, 0.9985, 0.9986, 0.9995, text=0.999))["pass"]


def test_gate_negative_control_is_scored_as_the_patched_run():
    g = load("gate")
    pcc = rows(0.9994, 0.9985, 0.9986, 0.9995)
    pcc |= {("negctl", r, ref): 0.95 for r in ("image", "text") for ref in ("hf_image", "hf_causal")}
    assert not g.verdict(pcc, as_patched="negctl")["pass"]


@pytest.mark.skipif(not (METAL / ".git").exists(), reason="pinned tt-metal checkout absent")
@pytest.mark.parametrize("patch", sorted((ROOT / "patches").glob("*.patch")), ids=lambda p: p.name[:4])
def test_patch_applies_to_the_pinned_sha_in_a_scratch_clone(patch, tmp_path):
    r = subprocess.run(["bash", str(PKG.parent / "apply_check.sh"), str(METAL), str(patch)], capture_output=True,
                       text=True, env=os.environ | {"TMPDIR": str(tmp_path)})
    assert not any(tmp_path.iterdir()), "the internal scratch repo is removed on exit"
    assert r.returncode == 0, r.stdout + r.stderr
    assert "git apply --check: ok" in r.stdout
    assert "base blobs: all match 18b718f8" in r.stdout


def snapshot(d: Path) -> dict:
    return {p.relative_to(d): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("kind", ["git repo", "symlink to a git repo", "empty dir"])
def test_apply_check_refuses_a_caller_chosen_scratch_and_leaves_it_untouched(kind, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "keep.txt").write_text("mine\n")
    target = {"git repo": repo, "empty dir": tmp_path / "empty"}.get(kind) or tmp_path / "link"
    if kind == "empty dir":
        target.mkdir()
    if kind == "symlink to a git repo":
        target.symlink_to(repo)
    before = snapshot(repo)
    patch = sorted((ROOT / "patches").glob("*.patch"))[0]
    r = subprocess.run(["bash", str(PKG.parent / "apply_check.sh"), str(METAL), str(patch), str(target)],
                       capture_output=True, text=True)
    assert r.returncode == 2, r.stdout + r.stderr
    assert snapshot(repo) == before
    assert not any((tmp_path / "empty").glob("*")) if kind == "empty dir" else True


def committed_numbers(files):
    out = set()
    for f in files:
        for tok in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", (ROOT / f).read_text()):
            out.add(float(tok))
    return out


# Decimals in the issue/PR text that are not measurements: upstream thresholds quoted from the pinned commit,
# checked against the cited line instead of an evidence file.
UPSTREAM_CONSTANTS = {
    ("gemma3-vision-layernorm/issue.md", "0.95"): "models/demos/multimodal/gemma3/tests/test_vision_pipeline.py:42",
}


@pytest.mark.parametrize("doc", [f"{d}/{f}" for d in ("gemma3-image-mask", "gemma3-vision-layernorm")
                                 for f in ("issue.md", "pr.md")])
def test_every_decimal_number_in_the_issue_is_in_a_committed_evidence_file(doc):
    """Every decimal in the text (PCCs, accuracies, p-values, errors) rounds from a value in an evidence file the
    same document names. Integers and which metric a number belongs to are not checked here; the device-check
    table is bound to its metric rows by the next test."""
    text = draft(doc).read_text()
    evidence = re.findall(r"`((?:eval|packaging)/[^`\s]+\.(?:jsonl|json|txt|log))`", text)
    assert evidence, f"{doc} must name its evidence files"
    have = committed_numbers(evidence)
    for tok in re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text):
        if (doc, tok) in UPSTREAM_CONSTANTS:
            continue
        nd = len(tok.split(".")[1])
        assert any(round(x, nd) == float(tok) for x in have), f"{tok} in {doc} is not in {evidence}"


@pytest.mark.skipif(not (METAL / ".git").exists(), reason="pinned tt-metal checkout absent")
@pytest.mark.parametrize("key", sorted(UPSTREAM_CONSTANTS))
def test_quoted_upstream_constants_are_on_the_cited_line(key):
    path, line = UPSTREAM_CONSTANTS[key].rsplit(":", 1)
    src = subprocess.run(["git", "-C", str(METAL), "show", f"18b718f8:{path}"], check=True, capture_output=True,
                         text=True).stdout.splitlines()
    assert re.search(rf"(?<![\d.]){re.escape(key[1])}(?!\d)", src[int(line) - 1]), src[int(line) - 1]
    assert f"{Path(path).name}#L{line}" in draft(key[0]).read_text()


DEVICE_ROWS = {"patched": "patched", "unpatched (today)": "unpatched", "negative control": "negctl_no_causality"}


def test_device_check_table_cells_are_the_metrics_of_their_variant_rows_and_reference():
    text = draft("gemma3-image-mask/issue.md").read_text().split("### Device check", 1)[1]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines()
             if line.startswith("| ") and line.split("|")[1].strip() in DEVICE_ROWS]
    assert len(cells) == 6
    recs = [json.loads(l) for l in (PKG / "evidence" / "check_tt.jsonl").read_text().splitlines()]
    pcc = {(r["variant"], r["rows"], r["ref"]): r["pcc"] for r in recs if "ref" in r}
    for variant, rows, masked, causal in cells:
        v = DEVICE_ROWS[variant]
        assert round(pcc[(v, rows, "hf_image")], 6) == float(masked), (variant, rows, "hf_image")
        assert round(pcc[(v, rows, "hf_causal")], 6) == float(causal), (variant, rows, "hf_causal")


def test_tt_check_evidence_is_committed_and_green():
    run = PKG / "evidence"
    assert (run / "check_tt.exit").read_text().strip() == "0"
    recs = [json.loads(l) for l in (run / "check_tt.jsonl").read_text().splitlines()]
    verdicts = {r["variant"]: r for r in recs if r.get("event") == "verdict"}
    pcc = {(r["variant"], r["rows"], r["ref"]): r["pcc"] for r in recs if "ref" in r}
    gate = load("gate")
    for variant, expect in (("patched", True), ("negctl_no_causality", False)):
        recomputed = gate.verdict(pcc, as_patched=variant)
        assert recomputed["pass"] is expect and verdicts[variant]["pass"] is expect
        assert verdicts[variant]["checks"] == recomputed["checks"]


@pytest.mark.parametrize("pkg", ["gemma3-image-mask", "gemma3-vision-layernorm"])
def test_package_patch_is_the_shipped_patch(pkg):
    (copy,) = (PKG.parent / pkg).glob("*.patch")
    assert copy.read_bytes() == (ROOT / "patches" / copy.name).read_bytes()


LN_PKG = PKG.parent / "gemma3-vision-layernorm"


def load_ln_gate():
    spec = importlib.util.spec_from_file_location("upstream_ln_gate", LN_PKG / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ln_rows(patched_pcc=0.99993, unpatched_pcc=0.98968, bitwise=True):
    return {"ln1_port": {"pcc": patched_pcc, "bitwise_equal_to_port": True},
            "ln1_patched_upstream": {"pcc": patched_pcc, "bitwise_equal_to_port": bitwise},
            "ln1_unpatched_upstream": {"pcc": unpatched_pcc, "bitwise_equal_to_port": False}}


def test_layernorm_gate_passes_and_fails_on_each_check():
    g = load_ln_gate()
    assert g.verdict(ln_rows())["pass"]
    assert not g.verdict(ln_rows(bitwise=False))["pass"]
    assert not g.verdict(ln_rows(unpatched_pcc=0.99995))["pass"]


def test_patch_0002_device_check_completed_and_its_verdict_recomputes():
    ev = LN_PKG / "evidence"
    assert (ev / "check_patch_0002.exit").read_text().strip() == "0"
    recs = [json.loads(l) for l in (ev / "check_patch_0002.jsonl").read_text().splitlines()]
    (stored,) = [r for r in recs if r.get("event") == "verdict"]
    rows = {r["stage"]: r for r in recs if "stage" in r}
    recomputed = load_ln_gate().verdict(rows)
    assert recomputed["pass"] is True and stored["pass"] is True and stored["checks"] == recomputed["checks"]
    assert recs[-1] is stored, "the verdict row is written last, after every metric"
