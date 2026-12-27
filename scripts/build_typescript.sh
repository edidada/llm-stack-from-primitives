#!/usr/bin/env bash
# TypeScript：npm ci + tsc 构建 + node --test。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/typescript"
npm ci --no-audit --no-fund
npm run build
npm test