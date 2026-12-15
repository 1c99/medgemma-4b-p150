#!/usr/bin/env bash
# packaging/upstream/apply_check.sh <tt-metal checkout> <patch>
# Proves a patch applies cleanly to tt-metal 18b718f8 without touching the checkout: every file the patch touches is
# exported from the pinned commit (git show, read-only) into a scratch repo, each `index <base>..` blob in the patch
# is matched against the pinned blob, then `git apply --check` runs there. The scratch repo is a fresh `mktemp -d`
# made here and deleted on exit; the caller cannot choose it, so no existing directory is ever re-initialised.
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: $0 <tt-metal checkout> <patch> (the scratch repo is made internally)" >&2; exit 2; fi
METAL="$1"; PATCH="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
SHA=18b718f8cc9c9f15ecec754e28489d1dc915dd81
git -C "$METAL" cat-file -e "$SHA^{commit}"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/apply_check.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
cd "$SCRATCH" && git init -q . && git config user.email ci@localhost && git config user.name ci
bad=0
while read -r path base; do
  if [ "$base" = "0000000" ]; then echo "new file: $path"; continue; fi
  mkdir -p "$(dirname "$path")"
  git -C "$METAL" show "$SHA:$path" > "$path"
  pinned=$(git -C "$METAL" rev-parse "$SHA:$path")
  case "$pinned" in "$base"*) echo "base blob ok: $path $base";; *) echo "base blob MISMATCH: $path patch=$base pinned=$pinned"; bad=1;; esac
done < <(awk '/^diff --git/{p=$3; sub(/^a\//,"",p)} /^index /{split($2,b,"\\.\\."); print p, b[1]}' "$PATCH")
[ "$bad" = 0 ] && echo "base blobs: all match ${SHA:0:8}"
git add -A && git commit -qm "tt-metal ${SHA:0:8}: files touched by $(basename "$PATCH")"
git apply --check -v "$PATCH" && echo "git apply --check: ok"
git apply "$PATCH" && git diff --stat | tail -1
[ "$bad" = 0 ]
