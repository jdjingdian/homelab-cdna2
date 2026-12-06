#!/usr/bin/env bash
# 检查 MI210 和 dmesg 是否处于可运行状态。退出码 1 表示发现了硬错误。
set -uo pipefail

fail=0

if command -v rocminfo >/dev/null 2>&1; then
  if rocminfo 2>/dev/null | grep -q gfx90a; then
    echo "GPU: gfx90a found"
  else
    echo "ERROR: gfx90a not found in rocminfo"
    fail=1
  fi
else
  echo "ERROR: rocminfo not found"
  fail=1
fi

if ! rocm-smi --showproductinfo 2>/dev/null; then
  echo "ERROR: rocm-smi --showproductinfo failed"
  fail=1
fi

rocm-smi --showmeminfo vram --showpower 2>/dev/null | grep -E 'Total|Used|Power' || true

echo "--- dmesg ---"
if dmesg 2>/dev/null >/dev/null; then
  bad="$(dmesg 2>/dev/null | grep -E 'amdgpu.*(reset|AER|failed to flush HDP|timeout waiting for kiq|GPU reset end)' | tail -5 || true)"
  if [ -n "$bad" ]; then
    echo "ERROR: GPU reset/AER/KIQ/HDP lines found:"
    echo "$bad"
    fail=1
  else
    echo "no GPU reset/AER/KIQ/HDP lines"
  fi

  kfd="$(dmesg 2>/dev/null | grep -c 'amdgpu_amdkfd_restore_userptr_worker' || true)"
  if [ "${kfd:-0}" -gt 0 ]; then
    echo "note: ${kfd} KFD userptr worker warnings (pinned host memory; not an error)"
  fi
else
  echo "note: dmesg not readable; run: sudo dmesg | grep -E 'amdgpu.*(reset|AER|kiq|HDP)'"
fi

exit "$fail"
