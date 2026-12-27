#!/usr/bin/env bash
# 构建并运行 Java 字节级 BPE 分词器测试（Maven + JUnit 5）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/java"
mvn -B -ntp clean test