#!/bin/bash
# 公式 download.sh の修正版（SFT・GRPO も取得する）
cd "$(dirname "$0")"
for m in pretrain sft grpo; do
  [ -f model_$m.pt ] || curl -fSLO https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/model_$m.pt
done
