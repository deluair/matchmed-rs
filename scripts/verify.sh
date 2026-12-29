#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[verify] 1/4: Checking zero .github/workflows files..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]; then
  echo "ERROR: .github/workflows/ files detected; CI must remain 100% local." >&2
  exit 1
fi

echo "[verify] 2/4: Checking zero unwrap()/expect() calls in library source..."
if grep -rn -E '\.(unwrap|expect)\(' crates/matchmed-core/src/ crates/matchmed-cli/src/ | grep -v -E '^[^:]+:[0-9]+:[[:space:]]*//'; then
  echo "ERROR: .unwrap() or .expect() call found in crate source." >&2
  exit 1
fi

echo "[verify] 3/4: Running cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "[verify] 4/4: Running cargo clippy and release test suite..."
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release

echo "[verify] ALL LOCAL CI GATES PASSED."
