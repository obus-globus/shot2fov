#!/bin/sh
# Build the kernels (release, 2 jobs, at most 4 GB) and put the module into the project's .venv.
# Build artefacts go to $CARGO_TARGET_DIR (default: in $TMPDIR), not into the repo.
set -e
here=$(dirname "$(readlink -f "$0")")
repo=$(dirname "$here")
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/shot2fov-rust-target}"
export PYO3_PYTHON="$repo/.venv/bin/python"
systemd-run --user --scope -q -p MemoryMax=4G env CARGO_BUILD_JOBS=2 RUSTFLAGS="-C target-cpu=x86-64-v3" \
    cargo build --release --manifest-path "$here/kernels/Cargo.toml"
site=$("$PYO3_PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['platlib'])")
# a new file, renamed into place: overwriting the loaded one in place crashes running processes (SIGBUS)
cp "$CARGO_TARGET_DIR/release/libs2f_kernels.so" "$site/.s2f_kernels.so.new"
mv "$site/.s2f_kernels.so.new" "$site/s2f_kernels.so"
echo "installed $site/s2f_kernels.so"
