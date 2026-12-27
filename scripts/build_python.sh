#!/usr/bin/env bash
# Python：安装包 + 字节码检查 + pytest + 端到端 demo。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/python"
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m compileall -q llm_stack scripts tests
pytest -q
python scripts/demo.py --out-dir artifacts