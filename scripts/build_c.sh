#!/usr/bin/env bash
# 构建并运行 C99 FlashAttention 参考实现（Makefile）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/c"
make clean
make test