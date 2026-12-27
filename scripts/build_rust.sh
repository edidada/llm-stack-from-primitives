#!/usr/bin/env bash
# Rust：cargo 构建 + 测试。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/rust"
cargo build --release
cargo test -- --nocapture