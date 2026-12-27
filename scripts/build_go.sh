#!/usr/bin/env bash
# Go：vet + build + test。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/go"
go vet ./...
go build ./...
go test ./... -v