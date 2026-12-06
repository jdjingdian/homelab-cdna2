#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${here}/vllm-qwen4.env"

exec "${here}/../scripts/run-vllm-qwen4.sh"
