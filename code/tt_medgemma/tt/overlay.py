"""Run this repo's tt-metal patches without editing the shared tt-metal tree.

`install()` copies every file a `patches/*.patch` touches from the tt-metal tree, checks each copy against the
pre-image blob hash its patch records (so the tree is the pinned one where it matters, with or without git
metadata), applies the patches to the copies with `git apply` (or `patch -p1`), and registers the patched files as
the `models.*` modules before anything imports the originals. The code that runs is exactly the patch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tt_medgemma.tt.runtime import DATA, check_tt_metal_pin, tt_metal_home

PATCHES = Path(__file__).resolve().parent / "patches"  # the repo's top-level patches/ is a byte-identical copy
# dependency order: a module is loaded only after every patched module it imports
LOAD_ORDER = (
    "models/demos/multimodal/gemma3/tt/prefill_mask.py",
    "models/demos/multimodal/gemma3/tt/model_config.py",
    "models/tt_transformers/tt/multimodal/llama_layernorm.py",
    "models/demos/multimodal/gemma3/tt/gemma_image_block.py",
    "models/demos/multimodal/gemma3/tt/gemma_vision_block.py",
    "models/tt_transformers/tt/attention.py",
    "models/tt_transformers/tt/decoder.py",
    "models/tt_transformers/tt/model.py",
    "models/demos/multimodal/gemma3/tt/gemma_e2e_model.py",
)


def patch_files() -> list[Path]:
    return sorted(PATCHES.glob("*.patch"))


def touched(patch: Path) -> list[str]:
    return re.findall(r"^\+\+\+ b/(\S+)", patch.read_text(), flags=re.M)


def _index_lines(patch: Path) -> list[tuple[str, str, str]]:
    """(path, pre-image blob id, post-image blob id) of each file in the patch, ids as abbreviated in the patch."""
    pat = r"^diff --git a/(\S+) b/\S+\n(?:new file mode \d+\n)?index ([0-9a-f]+)\.\.([0-9a-f]+)"
    return [m.groups() for m in re.finditer(pat, patch.read_text(), flags=re.M)]


def pre_images(patch: Path) -> dict[str, str]:
    """{path: abbreviated git blob id} of each file the patch modifies (new files have none)."""
    return {path: pre for path, pre, _ in _index_lines(patch) if set(pre) != {"0"}}


def post_images(patch: Path) -> dict[str, str]:
    """{path: abbreviated git blob id} of each file as the patch leaves it."""
    return {path: post for path, _, post in _index_lines(patch)}


def blob_id(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_pre_images(home: Path) -> None:
    for patch in patch_files():
        for rel, want in pre_images(patch).items():
            got = blob_id(home / rel)
            assert got.startswith(want), f"{home / rel} is blob {got[:12]}, {patch.name} expects {want} (tt-metal 18b718f8)"


def _lines(text: str) -> list[str]:
    return re.findall(r"[^\n]*\n|[^\n]+$", text)


def _apply_unified(patch: Path, root: Path) -> None:
    """Apply a git unified diff with exact context and no fuzz, for a host with neither git nor patch (the serving
    container). Only what these patches use: edits of existing files and new files."""
    for section in re.split(r"^diff --git ", patch.read_bytes().decode("utf-8"), flags=re.M)[1:]:
        dest = root / re.search(r"^\+\+\+ b/(\S+)$", section, flags=re.M).group(1)
        new_file = re.search(r"^--- /dev/null$", section, flags=re.M) is not None
        old = [] if new_file else _lines(dest.read_bytes().decode("utf-8"))
        out, pos = [], 0
        for hunk in re.split(r"^(?=@@ )", section, flags=re.M)[1:]:
            header, *body = _lines(hunk)
            start, count = re.match(r"@@ -(\d+)(?:,(\d+))? ", header).groups()
            start = int(start) - (0 if count == "0" else 1)
            want, got, last = [], [], ()
            for line in body:
                if line.startswith("\\"):
                    for side in last:
                        side[-1] = side[-1].rstrip("\n")
                    continue
                text = line[1:] if line.endswith("\n") else line[1:] + "\n"
                last = {" ": (want, got), "-": (want,), "+": (got,)}[line[0]]
                for side in last:
                    side.append(text)
            if old[start:start + len(want)] != want:
                raise RuntimeError(f"{patch.name}: hunk {header.strip()} does not apply to {dest}")
            out += old[pos:start] + got
            pos = start + len(want)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes("".join(out + old[pos:]).encode("utf-8"))


def _apply(patch: Path, root: Path) -> None:
    """git apply inside an enclosing git work tree resolves paths against that tree's root, skips every hunk and
    exits 0; the ceiling keeps git from looking above `root`. The serving container has neither git nor patch, so
    there the patch is applied in Python; check_post_images verifies the result whichever way it was applied."""
    if shutil.which("git"):
        tool = ["git", "apply", "--whitespace=nowarn"]
    elif shutil.which("patch"):
        tool = ["patch", "-p1", "--forward", "-i"]
    else:
        _apply_unified(patch, root)
        return
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)}
    subprocess.run([*tool, str(patch)], cwd=root, env=env, check=True)


def check_post_images(root: Path, patches: list[Path]) -> None:
    """The last patch to touch a file decides its final blob; a file that misses it means a hunk did not land."""
    want = {}
    for patch in patches:
        want |= post_images(patch)
    bad = [f"{rel}: blob {blob_id(root / rel)[:12] if (root / rel).exists() else 'missing'}, patch post-image {post}"
           for rel, post in want.items() if not ((root / rel).exists() and blob_id(root / rel).startswith(post))]
    if bad:
        raise RuntimeError("overlay build does not match the patch post-images:\n" + "\n".join(bad))


def _build(root: Path, home: Path, patches: list[Path], paths: list[str], digest: str) -> None:
    shutil.rmtree(root, ignore_errors=True)
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        if (home / p).exists():
            shutil.copy2(home / p, root / p)
    for patch in patches:
        _apply(patch, root)
    check_post_images(root, patches)
    (root / ".applied").write_text(digest + "\n")


def _loaded_from(root: Path) -> bool | None:
    """True when every patched module is already loaded from `root`, False when none is, None for a mix or a
    module loaded from elsewhere."""
    names = [p[:-3].replace("/", ".") for p in LOAD_ORDER]
    files = [getattr(sys.modules.get(n), "__file__", None) for n in names]
    if all(f is None for f in files):
        return False
    if all(f is not None and Path(f) == root / p for f, p in zip(files, LOAD_ORDER)):
        return True
    return None


def install() -> Path:
    home = tt_metal_home()
    check_tt_metal_pin()
    patches = patch_files()
    paths = sorted({p for patch in patches for p in touched(patch)})
    assert set(paths) == set(LOAD_ORDER), f"overlay LOAD_ORDER {LOAD_ORDER} does not cover the patched files {paths}"
    check_pre_images(home)
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in patches)).hexdigest()[:12]
    root = DATA / "overlay" / digest
    loaded = _loaded_from(root)
    if loaded:
        return root
    assert loaded is False, f"overlay must install before these modules are imported: {list(LOAD_ORDER)}"

    if not (root / ".applied").exists():
        _build(root, home, patches, paths, digest)
    else:
        check_post_images(root, patches)

    registered = []
    try:
        for p in LOAD_ORDER:
            name = p[:-3].replace("/", ".")
            importlib.import_module(name.rsplit(".", 1)[0])
            spec = importlib.util.spec_from_file_location(name, root / p)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            registered.append(name)
            spec.loader.exec_module(module)
            setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], module)
    except BaseException:
        for name in registered:
            sys.modules.pop(name, None)
        raise
    return root
