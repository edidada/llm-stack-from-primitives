#!/usr/bin/env bash
# 构建并运行 C# Scaling Law 自检（.NET 8，无第三方测试框架依赖）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/csharp"
dotnet --version
dotnet build LlmStack.ScalingLaw.csproj -c Release --nologo
dotnet run --project LlmStack.ScalingLaw.csproj -c Release --no-build