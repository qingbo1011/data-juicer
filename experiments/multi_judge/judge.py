"""让一个裁判判每一步，边跑边存，随时能停，再运行同一条命令就接着跑。

    python judge.py --judge a --split pilot                 只看还剩多少步、大概花多少，不调用模型
    python judge.py --judge a --split pilot --fake          用假模型走一遍流程，不联网
    python judge.py --judge a --hello --real                发一句短话，看能不能连上、有没有被加提示词
    python judge.py --judge a --split pilot --limit 5 --max-usd 1 --real    真的跑前 5 步
    python judge.py --judge a --split pilot --max-usd 2 --real              跑完剩下的

只有加上 --real 才会调用真实模型。本脚本看不到标准答案，也不接收答案文件的路径。
"""

import argparse
import fcntl
import json
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import groupby

from common import (
    HERE,
    SPLITS,
    WORK,
    check_input,
    drop_partial_line,
    read_jsonl,
    sha256,
    to_json,
)
from models import StopRun, make_judge

MAX_FAILS_IN_A_ROW = 5


def make_op(name, prompt, judge):
    """用 Data-Juicer 自己的打分算子，只把发请求的部分换成我们的。"""
    import data_juicer.ops.filter.llm_analysis_filter as laf

    laf.prepare_model = lambda **kwargs: kwargs["model"]
    laf.get_model = lambda key, *args: judge
    return laf.LLMAnalysisFilter(
        api_or_hf_model=name,
        judge_name=name,
        min_score=0,
        system_prompt=prompt,
        input_template="{data}",
        field_template="{field_data}",
        dim_required_keys=["agent_error"],
    )


class Runner:
    def __init__(self, name, config, prompt, inputs, out, max_usd=None):
        self.name, self.out, self.max_usd = name, out, max_usd
        out.mkdir(parents=True, exist_ok=True)
        self.lock, self.stop, self.fails = threading.Lock(), threading.Event(), 0
        for filename in ("results.jsonl", "calls.jsonl"):
            drop_partial_line(out / filename)
        self.done = {r["id"]: r for r in read_jsonl(out / "results.jsonl", missing_ok=True)}
        calls = [c for c in read_jsonl(out / "calls.jsonl", missing_ok=True) if "usd" in c]
        self.spent = sum(c["usd"] for c in calls)
        self.models = {c["model"] for c in calls}
        self.inputs = inputs
        self.judge = make_judge(config, self.log_call)
        self.op = make_op(name, prompt, self.judge)

    def append(self, filename, row):
        with open(self.out / filename, "a", encoding="utf-8") as f:
            f.write(to_json(row) + "\n")

    def log_call(self, row):
        row = {**row, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self.lock:
            self.append("calls.jsonl", row)
            if "usd" not in row:
                return
            self.spent += row["usd"]
            self.models.add(row["model"])
            if len(self.models) > 1:
                raise StopRun(f"接口返回的模型变了：{sorted(self.models)}。同一轮不能混用")

    def run_step(self, record):
        from data_juicer.utils.constant import Fields

        with self.lock:
            if self.max_usd is not None and self.spent >= self.max_usd:
                raise StopRun(f"已花约 {self.spent:.2f} 美元，到了上限 {self.max_usd}")
        self.judge.start(record["id"], record["parts"])
        sample = {"text": "".join(record["parts"]), Fields.stats: {}}
        stats = self.op.compute_stats_single(sample)[Fields.stats]
        score = stats[f"llm_analysis_score__{self.name}"]
        row = {
            "id": record["id"],
            "score": score,
            "record": stats[f"llm_analysis_record__{self.name}"],
            "attempts": self.judge.local.attempt,
        }
        with self.lock:
            self.append("results.jsonl", row)
            self.done[row["id"]] = row
            self.fails = 0 if valid(score) else self.fails + 1
            if self.fails >= MAX_FAILS_IN_A_ROW:
                raise StopRun(f"连续 {self.fails} 步没有拿到有效分数，先看 calls.jsonl 里的原因")

    def run_traj(self, records):
        # 同一条轨迹按顺序连着跑，才能用上缓存
        for record in records:
            if self.stop.is_set():
                return
            try:
                self.run_step(record)
            except BaseException:
                self.stop.set()
                raise

    def run(self, limit=None, workers=1):
        todo = [r for r in self.inputs[:limit] if r["id"] not in self.done]
        reason = None
        with ThreadPoolExecutor(workers) as pool:
            jobs = [pool.submit(self.run_traj, list(g)) for _, g in groupby(todo, key=lambda r: r["traj"])]
            try:
                for job in as_completed(jobs):
                    job.result()
            except (StopRun, KeyboardInterrupt) as e:
                self.stop.set()
                reason = str(e) or "手动停止"
                print(f"\n停下了：{reason}\n正在等已发出的请求返回……", flush=True)
        return reason


def valid(score):
    return 0.2 - 1e-6 <= score <= 1 + 1e-6


def estimate(config, records):
    """没有实测数据时粗估：4 个字符 1 个 token，同一条轨迹里重复的开头按缓存价算。"""
    price, fresh, reused = config["price"], 0, 0
    for _, group in groupby(records, key=lambda r: r["traj"]):
        previous = 0
        for r in group:
            total, history = sum(map(len, r["parts"])), sum(map(len, r["parts"][:-1]))
            reused += previous
            fresh += total - previous
            previous = history
    base = (fresh * price.get("cache_write", price["input"]) + reused * price["cache_read"]) / 4e6
    return [base + len(records) * tokens * price["output"] / 1e6 for tokens in (300, 3000)]


def summary(runner):
    calls = [c for c in read_jsonl(runner.out / "calls.jsonl", missing_ok=True) if "usd" in c]
    rows, total = list(runner.done.values()), len(runner.inputs)
    failed = sum(not valid(r["score"]) for r in rows)
    print(f"\n已完成 {len(rows)}/{total} 步，失败 {failed} 步")
    if not calls or not rows:
        return
    tokens = {k: sum(c[k] for c in calls) for k in ("input_tokens", "cache_read", "output_tokens")}
    print(f"模型：{', '.join(sorted(runner.models))}")
    print(
        "分数分布：" + "，".join(f"{k:g} 分 {n} 步" for k, n in sorted(Counter(r["score"] * 5 for r in rows).items()))
    )
    print(
        f"调用 {len(calls)} 次，输入 {tokens['input_tokens']:,} token（缓存命中 "
        f"{tokens['cache_read'] / max(tokens['input_tokens'], 1):.0%}），输出 {tokens['output_tokens']:,} token"
    )
    print(f"平均每次 {sum(c['seconds'] for c in calls) / len(calls):.0f} 秒，按价目表约 {runner.spent:.3f} 美元")
    if len(rows) < total:
        done_chars = sum(len(p) for r in runner.inputs if r["id"] in runner.done for p in r["parts"])
        all_chars = sum(len(p) for r in runner.inputs for p in r["parts"])
        print(f"照这个速度，这一轮全部跑完约 {runner.spent * all_chars / done_chars:.2f} 美元")


def fingerprint(config, prompt, manifest, split):
    """同一轮里这些东西都不能变，变了就不能接着跑。"""
    keep = {k: config.get(k) for k in ("type", "model", "effort", "max_tokens")}
    return {**keep, "prompt": sha256(prompt), "inputs": manifest["splits"][split]["inputs_sha256"]}


def check_run(path, current):
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))["fingerprint"]
        changed = sorted(k for k in current if saved.get(k) != current[k])
        if changed:
            raise SystemExit(f"{'、'.join(changed)} 和这一轮开跑时不一样，不能接着跑")
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json({"fingerprint": current, "commit": commit, "started": started}) + "\n", encoding="utf-8")


def hello(config):
    rows = []
    judge = make_judge(config, rows.append)
    judge([{"content": "Follow the user's request."}, {"content": "Reply with exactly: ok"}])
    row = rows[-1]
    print(f"连上了。模型：{row['model']}，回答：{row['text'][:50]!r}")
    print(f"输入 {row['input_tokens']} token，输出 {row['output_tokens']} token")
    if row["input_tokens"] > 200:
        print("输入比预期多很多，可能被加了别的提示词。先停下来问用户")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", choices=["a", "b", "c"], required=True)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--limit", type=int, help="只跑前几步")
    parser.add_argument("--workers", type=int, help="同时跑几条轨迹")
    parser.add_argument("--max-usd", type=float, help="这个裁判在这一轮累计花到多少美元就停")
    parser.add_argument("--hello", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real", action="store_true", help="调用真实模型")
    mode.add_argument("--fake", action="store_true", help="用假模型")
    args = parser.parse_args()

    config = json.loads((HERE / "judges.json").read_text(encoding="utf-8"))[args.judge]
    if args.hello:
        if not args.real:
            parser.error("--hello 会调用真实模型，要加 --real")
        return hello(config)
    if not args.split:
        parser.error("要指定 --split")
    paid = config.get("key") is not None
    if args.real and paid and args.max_usd is None:
        parser.error("这个裁判要花钱，必须写 --max-usd")

    prompt = (HERE / "prompt.txt").read_text(encoding="utf-8")
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    path = WORK / "inputs" / f"{args.split}.jsonl"
    if not path.exists():
        raise SystemExit("还没有生成题目，先运行 setup.sh")
    if sha256(path.read_bytes()) != manifest["splits"][args.split]["inputs_sha256"]:
        raise SystemExit("题目和 manifest.json 不一致，重新运行 prepare.py")
    inputs = [check_input(r) for r in read_jsonl(path)]
    root = WORK / ("runs-fake" if args.fake else "runs")
    out = root / args.split / args.judge

    if not args.real and not args.fake:
        done = {r["id"] for r in read_jsonl(out / "results.jsonl", missing_ok=True)}
        todo = [r for r in inputs[: args.limit] if r["id"] not in done]
        low, high = estimate(config, todo)
        note = "" if paid else "（走 ChatGPT 套餐，不另外付钱，这里只是折算）"
        print(f"裁判 {args.judge}：{config['model']}，思考程度 {config['effort']}")
        print(f"{args.split} 共 {len(inputs)} 步，这次要跑 {len(todo)} 步，粗估 {low:.2f}–{high:.2f} 美元{note}")
        print("现在没有调用模型。真的要跑，加上 --real")
        return

    if args.fake:
        config = {**config, "type": "fake", "model": f"fake-{args.judge}"}
    current = fingerprint(config, prompt, manifest, args.split)
    if args.split == "extra":
        formal = root / "formal" / args.judge / "run.json"
        if not formal.exists():
            raise SystemExit("正式的还没跑，不能先补题")
        saved = json.loads(formal.read_text(encoding="utf-8"))["fingerprint"]
        if {**saved, "inputs": None} != {**current, "inputs": None}:
            raise SystemExit("补题必须和正式用同样的提示词和模型")
    check_run(out / "run.json", current)

    with open(out / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("这个裁判已经有一个进程在跑")
        runner = Runner(args.judge, config, prompt, inputs, out, args.max_usd)
        reason = runner.run(args.limit, args.workers or config["workers"])
        summary(runner)
    if reason:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except StopRun as e:
        sys.exit(f"停下了：{e}")
