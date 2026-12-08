#!/usr/bin/env bash
# Build the Facthhorium fork of Super ROC for the Qwen4 backend (FACTHHORIUM_MODEL=qwen4), and the runtime image
# server.py runs it in. From the repository root:
#   ./superroc/build.sh
# clones kingjones30/superroc at the pinned commit into build/superroc, applies facthhorium-qwen4.patch, compiles
# it for gfx1151 in a ROCm 7.2.4 container (podman) and installs runtime/superroc.
#   JOBS=8                 parallel compile jobs (default: all cores; the build needs several GB of RAM per job)
#   SUPERROC_SRC=/path     use an existing clone: clean at the pinned commit, or already patched
#   SUPERROC_CCACHE=/path  compiler cache (default ~/.cache/facthhorium-superroc-ccache)
set -euo pipefail
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(dirname "$HERE")
UPSTREAM=https://github.com/kingjones30/superroc
COMMIT=317082b4bc8f0a1ffecb06e34baab16d0550d74a  # release 0.22.7 (v0.22.7 and its docs commit)
PATCH="$HERE/facthhorium-qwen4.patch"
SRC=${SUPERROC_SRC:-$ROOT/build/superroc}
JOBS=${JOBS:-$(nproc)}
BUILD_IMAGE=localhost/facthhorium-superroc-build:rocm7.2.4
RUNTIME_IMAGE=${FACTHHORIUM_SUPERROC_IMAGE:-localhost/facthhorium-superroc:rocm7.2.4}
CCACHE=${SUPERROC_CCACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/facthhorium-superroc-ccache}

podman build -t "$BUILD_IMAGE" -f "$HERE/Containerfile.build" "$HERE"
podman build -t "$RUNTIME_IMAGE" -f "$HERE/Containerfile.runtime" "$HERE"

if [ ! -d "$SRC/.git" ]; then
  git clone --no-checkout "$UPSTREAM" "$SRC"
  git -C "$SRC" checkout -q --detach "$COMMIT"
fi
if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "superroc: $SRC already carries the patch"
else
  [ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "superroc: $SRC is not at $COMMIT" >&2; exit 1; }
  git -C "$SRC" diff --quiet || { echo "superroc: $SRC has local changes" >&2; exit 1; }
  git -C "$SRC" apply "$PATCH"
fi

mkdir -p "$CCACHE"
podman run --rm --security-opt label=disable \
  -v "$SRC":/src -v "$CCACHE":/ccache -e CCACHE_DIR=/ccache -w /src "$BUILD_IMAGE" \
  bash -c "git config --global --add safe.directory /src && cmake --preset release && cmake --build --preset release --parallel $JOBS --target superroc"
mkdir -p "$ROOT/runtime"
rm -f "$ROOT/runtime/superroc"  # never write through a symlink
install -m 0755 "$SRC/build/release/superroc" "$ROOT/runtime/superroc"
echo "superroc: installed runtime/superroc; runtime image $RUNTIME_IMAGE"
