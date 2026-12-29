"""抽题、拆步骤，把裁判能看的内容和标准答案分成两个文件。

python prepare.py            从 work/raw 生成 work/inputs 和 work/answers，并核对 manifest.json
python prepare.py --write    改了抽样规则后，重新生成 manifest.json
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from common import (
    HERE,
    SPLITS,
    WORK,
    build_steps,
    check_input,
    pick_visible,
    read_jsonl,
    sha256,
    write_jsonl,
)

REVISION = "cd81f326aece8b0a3f6359e20df370690d3a98bf"
RAW_SHA256 = {
    "bfcl": "6aee0b71eff7feb872c6b54d962f8831b56f7bebf770cba9cb657f219afb6fe5",
    "gaia_dev": "f7b75c668fc1e6ad943e8f6d93a21a9a8f5f076841e1230e1ed2fc6d05ce8192",
    "hotpotqa": "160eef2ded872d8dc6ddf4cee5752295fda691b6a9e99b5bafc2d484e6309c57",
    "tau2": "6f22818ff88822512767fe735f56e7b78bed4b9aaf26959144feb92f127e1e95",
}
SEED = 20261229
MAX_CHARS = 600_000  # 任何一步超过它，整条轨迹排除，不截断
# 每个来源抽几道题、每题几条轨迹。extra 是正式结果说不准时唯一一次补题，
# 9 是 τ²-Bench 排掉试跑和正式后剩下的题数，四个来源取一样多。
PLAN = {"pilot": (5, 1), "formal": (25, 2), "extra": (9, 2)}


def sample(source, rows):
    """只看题目和长度，不看标签。返回 {split: [(题目编号, 行号, steps)]} 和统计。"""
    groups, dropped = defaultdict(list), 0
    questions = {row["question"].strip() for row in rows}
    for index, row in enumerate(rows):
        steps = build_steps(pick_visible(row))
        if max(sum(map(len, parts)) for _, parts in steps) > MAX_CHARS:
            dropped += 1
            continue
        groups[sha256(row["question"].strip())[:16]].append((index, steps))

    need = sum(n for n, _ in PLAN.values())
    usable = sorted(g for g, items in groups.items() if len(items) >= max(k for _, k in PLAN.values()))
    if len(usable) < need:
        raise SystemExit(f"{source} 只剩 {len(usable)} 道题，不够 {need} 道")
    rng = random.Random(f"{SEED}:{source}")
    rng.shuffle(usable)
    picked, start = {}, 0
    for split, (n_questions, n_trajs) in PLAN.items():
        picked[split] = [
            (group, index, steps)
            for group in usable[start : start + n_questions]
            for index, steps in rng.sample(groups[group], n_trajs)
        ]
        start += n_questions
    stats = {
        "questions": len(questions),
        "trajs": len(rows),
        "dropped_too_long": dropped,
        "questions_left": len(usable),
    }
    return picked, stats


def build(raw):
    """raw: {来源: 原始数据列表}。返回 {split: (裁判输入, 答案)} 和统计。"""
    chosen, stats = {split: [] for split in SPLITS}, {}
    for source, rows in raw.items():
        picked, stats[source] = sample(source, rows)
        for split, items in picked.items():
            chosen[split] += [(source, *item) for item in items]

    out = {}
    for split, items in chosen.items():
        rng = random.Random(f"{SEED}:{split}:id")
        rng.shuffle(items)
        inputs, answers = [], []
        for source, question, index, steps in items:
            labels = raw[source][index]["step_labels"]
            if [str(i) for i, _ in steps] != list(labels):
                raise SystemExit(f"{source} 第 {index} 行的步骤和人工标签对不上")
            traj, ids = f"t{rng.getrandbits(48):012x}", []
            for seq, (_, parts) in enumerate(steps):
                ids.append(f"s{rng.getrandbits(48):012x}")
                inputs.append(check_input({"id": ids[-1], "traj": traj, "seq": seq, "parts": parts}))
            answers.append(
                {
                    "split": split,
                    "traj": traj,
                    "source": source,
                    "question": question,
                    "row": index,
                    "steps": [[i, label] for i, label in zip(ids, labels.values())],
                }
            )
        out[split] = (inputs, answers)
    return out, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=WORK / "raw")
    parser.add_argument("--write", action="store_true", help="重新生成 manifest.json")
    args = parser.parse_args()

    raw = {}
    for source, expected in RAW_SHA256.items():
        path = args.raw / f"{source}.jsonl"
        if not path.exists():
            raise SystemExit(f"缺少 {path}，先运行 setup.sh")
        if sha256(path.read_bytes()) != expected:
            raise SystemExit(f"{path.name} 和固定版本不一致，请重新下载")
        raw[source] = read_jsonl(path)

    splits, stats = build(raw)
    manifest = {"revision": REVISION, "seed": SEED, "max_chars": MAX_CHARS, "sources": stats, "splits": {}}
    for split, (inputs, answers) in splits.items():
        manifest["splits"][split] = {
            "questions": len({(a["source"], a["question"]) for a in answers}),
            "trajs": len(answers),
            "steps": len(inputs),
            "input_chars": sum(len(p) for r in inputs for p in r["parts"]),
            "inputs_sha256": write_jsonl(WORK / "inputs" / f"{split}.jsonl", inputs),
            "answers_sha256": write_jsonl(WORK / "answers" / f"{split}.jsonl", answers),
        }
    path = HERE / "manifest.json"
    if args.write:
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != manifest:
        sys.exit("生成的题目和 manifest.json 不一致，先查原因，不要开跑")
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['questions']} 题，{info['trajs']} 条轨迹，{info['steps']} 步")
    print("题目清单和 manifest.json 一致" if not args.write else "已写入 manifest.json")


if __name__ == "__main__":
    main()
