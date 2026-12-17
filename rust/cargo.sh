#!/bin/sh
# cargo for rust/kernels on the shared VM: 2 jobs, at most 4 GB, artefacts outside the repo.
# usage: rust/cargo.sh run --release --example bench_score
set -e
here=$(dirname "$(readlink -f "$0")")
repo=$(dirname "$here")
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/shot2fov-rust-target}"
export PYO3_PYTHON="$repo/.venv/bin/python"
cd "$here/kernels"  # so that cargo reads kernels/.cargo/config.toml
cmd=$1
shift
exec systemd-run --user --scope -q -p MemoryMax=4G env CARGO_BUILD_JOBS=2 \
    cargo "$cmd" --manifest-path "$here/kernels/Cargo.toml" "$@"
