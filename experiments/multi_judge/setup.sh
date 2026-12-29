#!/usr/bin/env bash
# 装环境、放数据、生成题目、跑测试。不调用任何真实模型，可以重复运行。
#
#   bash experiments/multi_judge/setup.sh [数据目录]
#
# 数据目录里要有 bfcl、gaia_dev、hotpotqa、tau2 四个 .jsonl。不写就从 Hugging Face 下载固定版本。
set -euo pipefail

DATA=""
if [ $# -gt 0 ]; then DATA=$(cd "$1" && pwd); fi
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
PY="$REPO/.venv/bin/python"
REVISION=cd81f326aece8b0a3f6359e20df370690d3a98bf

if ! command -v uv >/dev/null; then
  echo "没有找到 uv，先按 https://docs.astral.sh/uv/ 安装" >&2
  exit 1
fi

echo "== 1/4 装环境"
[ -x "$PY" ] || uv venv --python 3.11 "$REPO/.venv"
uv pip install --quiet --python "$PY" -e "$REPO" -r requirements.txt

echo "== 2/4 放数据"
mkdir -p work/raw
for name in bfcl gaia_dev hotpotqa tau2; do
  if [ -n "$DATA" ]; then
    cp "$DATA/$name.jsonl" work/raw/
  elif [ ! -f "work/raw/$name.jsonl" ]; then
    curl -fL --retry 3 -o "work/raw/$name.jsonl.part" \
      "https://huggingface.co/datasets/LulaCola/AgentProcessBench/resolve/$REVISION/$name/test.jsonl"
    mv "work/raw/$name.jsonl.part" "work/raw/$name.jsonl"
  fi
done

echo "== 3/4 生成题目并核对"
"$PY" prepare.py

echo "== 4/4 跑测试和一遍假模型流程"
"$PY" -m pytest -q tests &
ours=$!
"$PY" -m pytest -q "$REPO/tests/ops/filter/test_llm_filter_judge_name.py" \
  "$REPO/tests/ops/mapper/test_llm_judge_mappers.py" &
ops=$!
wait $ours
wait $ops
rm -rf work/runs-fake work/reports-fake
jobs=()
for judge in a b c; do
  "$PY" judge.py --judge $judge --split pilot --fake >/dev/null &
  jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job"; done
"$PY" score.py --split pilot --fake >/dev/null

echo
echo "全部就绪，没有调用过真实模型。下一步看 experiments/multi_judge/README.md 的「按顺序跑」。"
