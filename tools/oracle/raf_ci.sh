#!/usr/bin/env bash
# The RAF oracle step (docs/39 gates RF-G1 and RF-G2) on the public files of tools/fetch/raf-samples.sh: every sample, the black
# levels, the as-shot white, the mosaic, the crop and the orientation against LibRaw (rawpy), the samples against rawler, and the
# reader's own real-file test. Test-only: neither library is linked into a shipped crate.
#
#   tools/oracle/raf_ci.sh            the set of every change (ci)
#   tools/oracle/raf_ci.sh all        also the nightly set
#
# The files must be there already (tools/fetch/raf-samples.sh --set <set>): a missing or changed file fails here, nothing skips.
# Needs Rust and python3 with `pip install rawpy numpy`. Reports go into $ORACLE_OUT (default: the folder of the caller).
set -euo pipefail
set_name="${1:-ci}"
out="$(realpath -m "${ORACLE_OUT:-$PWD}")"
mkdir -p "$out"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export YM_REQUIRE_RAF=1
export YM_RAF_DIR="$PWD/testdata/raf"

python3 -c "import rawpy, numpy" 2>/dev/null || {
  echo "error: python3 needs rawpy and numpy (pip install rawpy numpy)" >&2
  exit 2
}

# Every file of the set is there and is the pinned one.
tools/fetch/raf-samples.sh --set "$set_name" --list

shopt -s nullglob
files=("$YM_RAF_DIR"/*.RAF)
[ "${#files[@]}" -gt 0 ] || {
  echo "error: no RAF files in $YM_RAF_DIR" >&2
  exit 1
}

cargo build -p ym-raw --release --example raf_dump
python3 -I tools/oracle/raf_compare.py "${CARGO_TARGET_DIR:-target}/release/examples/raf_dump" "${files[@]}" |
  tee "$out/raf-libraw.txt"
cargo run -p oracle --release --example raf_rawler -- "${files[@]}" | tee "$out/raf-rawler.txt"
cargo test -p ym-raw --release --test raf_real -- --nocapture
