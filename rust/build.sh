#!/bin/sh
# Build and install the Rust kernels into the project's environment (uv sync --extra rust), with the
# build capped for a shared machine: 2 jobs, at most 4 GB. Build artefacts go to $CARGO_TARGET_DIR
# (default: in $TMPDIR), not into the repository.
set -e
here=$(dirname "$(readlink -f "$0")")
repo=$(dirname "$here")
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/shot2fov-rust-target}"
cd "$repo"
exec systemd-run --user --scope -q -p MemoryMax=4G env CARGO_BUILD_JOBS=2 uv sync --extra rust "$@"
