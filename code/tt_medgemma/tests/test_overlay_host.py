"""The patch overlay on the host, against a fake tt-metal tree: patches really land (also when the data dir sits
inside another git work tree, I7), a build whose files do not match the patch post-images is never marked applied,
and install() can run twice in one process and be retried after a failed first attempt (M18)."""

import subprocess
import sys

import pytest

from tt_medgemma.tt import overlay

PKG = "ovlfake"
REL = f"{PKG}/mod.py"
PATCHED = "import os\n\nassert not os.environ.get('OVL_FAIL')\nVALUE = 2\n"


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake tt-metal tree with one module, one patch that edits it, and a data dir inside an outer git repo."""
    home = tmp_path / "metal"
    (home / PKG).mkdir(parents=True)
    (home / PKG / "__init__.py").write_text("")
    (home / REL).write_text("VALUE = 1\n")
    git(home, "init", "-q")
    git(home, "add", ".")
    git(home, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    (home / REL).write_text(PATCHED)
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "0001-fake.patch").write_bytes(subprocess.run(["git", "diff", "--full-index"], cwd=home, check=True,
                                                               capture_output=True).stdout)
    git(home, "checkout", "-q", "--", REL)
    outer = tmp_path / "outer"
    outer.mkdir()
    git(outer, "init", "-q")
    monkeypatch.setattr(overlay, "PATCHES", patches)
    monkeypatch.setattr(overlay, "LOAD_ORDER", (REL,))
    monkeypatch.setattr(overlay, "DATA", outer / "data")
    monkeypatch.setattr(overlay, "tt_metal_home", lambda: home)
    monkeypatch.setattr(overlay, "check_tt_metal_pin", lambda: "fake")
    monkeypatch.syspath_prepend(str(home))
    for name in (PKG, f"{PKG}.mod"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield home, patches, outer
    for name in (PKG, f"{PKG}.mod"):
        sys.modules.pop(name, None)


def test_patch_applies_inside_an_outer_git_work_tree(fake):
    root = overlay.install()
    assert (root / REL).read_text() == PATCHED
    assert sys.modules[f"{PKG}.mod"].VALUE == 2


def test_patch_applies_without_git_or_patch(fake, monkeypatch):
    monkeypatch.setattr(overlay.shutil, "which", lambda name: None)  # the serving container ships neither
    root = overlay.install()
    assert (root / REL).read_text() == PATCHED
    assert sys.modules[f"{PKG}.mod"].VALUE == 2


def test_shipped_patches_apply_without_git_or_patch(tmp_path, monkeypatch):
    try:
        home = overlay.tt_metal_home()
        overlay.check_pre_images(home)
    except (RuntimeError, AssertionError, OSError):
        pytest.skip("needs the pinned tt-metal tree")
    paths = sorted({p for patch in overlay.patch_files() for p in overlay.touched(patch)})
    monkeypatch.setattr(overlay.shutil, "which", lambda name: None)
    overlay._build(tmp_path / "ovl", home, overlay.patch_files(), paths, "test")  # raises unless every post-image matches


def test_build_that_misses_a_post_image_is_not_marked_applied(fake, monkeypatch):
    monkeypatch.setattr(overlay, "_apply", lambda patch, root: None)  # git apply that skipped every hunk, rc 0
    with pytest.raises(RuntimeError, match="post-image"):
        overlay.install()
    assert not list((fake[2] / "data" / "overlay").glob("*/.applied"))


def test_install_twice_in_one_process(fake):
    first = overlay.install()
    assert overlay.install() == first
    assert sys.modules[f"{PKG}.mod"].VALUE == 2


def test_failed_install_can_be_retried(fake, monkeypatch):
    real = overlay._apply
    monkeypatch.setattr(overlay, "_apply", lambda patch, root: None)
    with pytest.raises(RuntimeError):
        overlay.install()
    monkeypatch.setattr(overlay, "_apply", real)
    assert overlay.install() is not None
    assert sys.modules[f"{PKG}.mod"].VALUE == 2


def test_install_that_fails_while_loading_can_be_retried(fake, monkeypatch):
    monkeypatch.setenv("OVL_FAIL", "1")
    with pytest.raises(AssertionError):
        overlay.install()
    monkeypatch.delenv("OVL_FAIL")
    overlay.install()
    assert sys.modules[f"{PKG}.mod"].VALUE == 2
