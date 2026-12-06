#!/usr/bin/env bash
# 为 vLLM 0.33 准备 Qwen4 overlay：
#   1. 把 config 的架构改到 Qwen4Exp 族；
#   2. 给 tokenizer_config.json 补 vocab_file=tiktoken.model；
#   3. 其余文件用 symlink 指向 MODEL_SRC，避免复制 56GiB 权重。
set -euo pipefail

SRC="${1:?usage: $0 MODEL_SRC OVERLAY_DST}"
DST="${2:?usage: $0 MODEL_SRC OVERLAY_DST}"

if [ ! -f "${SRC}/config.json" ]; then
  echo "ERROR: ${SRC}/config.json not found" >&2
  exit 1
fi
if [ ! -f "${SRC}/tiktoken.model" ]; then
  echo "ERROR: ${SRC}/tiktoken.model not found" >&2
  exit 1
fi

case "${DST}" in
  "${SRC}"*)
    echo "ERROR: OVERLAY_DST must be outside MODEL_SRC; the model library does not allow symlinks" >&2
    exit 1
    ;;
esac

mkdir -p "${DST}"

skip="config.json tokenizer_config.json manifest.toml model-source.md SHA256SUMS conversion-report.json"

for entry in "${SRC}"/* "${SRC}"/.[!.]*; do
  [ -e "${entry}" ] || continue
  base="$(basename "${entry}")"
  case " ${skip} " in
    *" ${base} "*) continue ;;
  esac
  ln -sfn "${entry}" "${DST}/${base}"
done

cp "${SRC}/config.json" "${DST}/config.json"
cp "${SRC}/tokenizer_config.json" "${DST}/tokenizer_config.json"

python3 - "${DST}" <<'PY'
import json
import sys
from pathlib import Path

dst = Path(sys.argv[1])

cfg = json.loads((dst / "config.json").read_text())
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["model_type"] = "qwen4_exp"
cfg.setdefault("text_config", {})["model_type"] = "qwen4_exp_text"
if isinstance(cfg.get("vision_config"), dict):
    cfg["vision_config"]["model_type"] = "qwen4_exp_vision"
(dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

tok = json.loads((dst / "tokenizer_config.json").read_text())
tok["vocab_file"] = "tiktoken.model"
(dst / "tokenizer_config.json").write_text(json.dumps(tok, indent=2) + "\n")

print("overlay ready:", dst)
print("architectures:", cfg["architectures"])
print("vocab_file:", tok["vocab_file"])
PY
