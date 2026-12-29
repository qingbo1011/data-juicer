"""跑完后对答案、算指标、列出抽查清单。只有这个脚本和 prepare.py 能看到标准答案。

    python score.py --split pilot            试跑：只看流程有没有问题，不下结论
    python score.py --split formal           正式：C 还没跑时，只回答“一致是否更可信”
    python score.py --split formal --extra   正式结果说不准、补过题之后，合在一起算
    python score.py --show s0123456789ab     看某一步发给裁判的全文和各裁判的回答

结果写到 work/reports/。
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from common import HERE, SPLITS, WORK, read_jsonl
from judge import valid

ERROR_SCORE = 0.8  # 4 分和 5 分算“有错”
ALPHA = 0.025  # 最多看两次结果（正式一次、补题后一次），所以每次的界限从 0.05 减半
ROUNDS = 10_000
MAX_FAIL_RATE = 0.02
NAMES = {"甲": "单裁判 A", "戊": "单裁判 B", "乙": "单裁判 C", "丙": "双裁判 + 人工", "丁": "双裁判 + 主裁判 C"}
SINGLE = "甲戊乙"  # 丁组要同时赢过这三个


def vote(score):
    """有错 True，没错 False，没有有效分数 None。"""
    return score >= ERROR_SCORE - 1e-6 if score is not None and valid(score) else None


def combine(a, b, c, arbitrate):
    if a is None or b is None:
        return None  # 裁判失败时不能悄悄改用 C
    if a == b:
        return a
    return c if arbitrate else None


def group_votes(votes, truth=None):
    """votes: {裁判: 有错/没错/None}。返回每种做法各自的结论。

    丙组里 A、B 没有共同结论的步骤交给人看。truth 是专家答案，直接当成人工的结果。
    """
    a, b, c = (votes.get(j) for j in "abc")
    agreed = combine(a, b, c, False)
    return {"甲": a, "戊": b, "乙": c, "丙": truth if agreed is None else agreed, "丁": combine(a, b, c, True)}


def unsettled(name, votes):
    """这种做法在这一步得不出结论，要留给人看。"""
    return group_votes(votes)[name] is None


def first_error(labels):
    return next((i for i, label in enumerate(labels) if label == -1), None)


def hit(verdicts, labels):
    """首错找准：第一个错步之前都判没错，且那一步判有错；全程没错的要全判没错。"""
    k = first_error(labels)
    if k is None:
        return all(v is False for v in verdicts)
    return all(v is False for v in verdicts[:k]) and verdicts[k] is True


def scope(labels):
    """只统计到人工标的第一个错步为止，同一个错误不重复计分。"""
    k = first_error(labels)
    return range(len(labels) if k is None else k + 1)


def rate(part, whole):
    return part / whole if whole else None


def group_metrics(trajs, name):
    rows = [(t, [v[name] for v in t["groups"]]) for t in trajs]
    hits = [(hit(v, t["labels"]), first_error(t["labels"]) is not None) for t, v in rows]
    good, bad = [], []
    for t, v in rows:
        for i in scope(t["labels"]):
            (bad if t["labels"][i] == -1 else good).append(v[i])
    wrong, clean = [h for h, has in hits if has], [h for h, has in hits if not has]
    return {
        "首错找准率": rate(sum(h for h, _ in hits), len(hits)),
        "有错的轨迹里找准": rate(sum(wrong), len(wrong)),
        "没错的轨迹里没误报": rate(sum(clean), len(clean)),
        "抓错率": rate(sum(v is True for v in bad), len(bad)),
        "冤枉率": rate(sum(v is not False for v in good), len(good)),
        "冤枉率（不算失败的步骤）": rate(sum(v is True for v in good), sum(v is not None for v in good)),
        "有结论的步骤": rate(sum(v is not None for v in good + bad), len(good + bad)),
        "有结论时的准确率": rate(
            sum(v is False for v in good) + sum(v is True for v in bad), sum(v is not None for v in good + bad)
        ),
    }


def agreement(trajs):
    """A、B 一致时是否更可信。"""
    split = {True: [], False: []}
    for t in trajs:
        for i in scope(t["labels"]):
            a, b, truth = t["votes"][i].get("a"), t["votes"][i].get("b"), t["labels"][i] == -1
            if a is not None and b is not None:
                split[a == b].append((a != truth, b != truth))
    same, diff = split[True], split[False]
    out = {"分歧率": rate(len(diff), len(same) + len(diff)), "一致但都错": rate(sum(a for a, _ in same), len(same))}
    for index, name in enumerate("AB"):
        in_diff, in_same = (rate(sum(x[index] for x in part), len(part)) for part in (diff, same))
        out[f"{name} 在分歧步骤的误判率"], out[f"{name} 在一致步骤的误判率"] = in_diff, in_same
    pairs = [(out[f"{n} 在分歧步骤的误判率"], out[f"{n} 在一致步骤的误判率"]) for n in "AB"]
    out["成立"] = None if any(x is None for p in pairs for x in p) else all(d > 0 and d >= 2 * s for d, s in pairs)
    return out


def compare(trajs, ours, other, seed=0):
    """按题目分组比较首错找准率。同一题的两条轨迹不独立，所以整题一起翻转、一起抽样。"""
    questions = defaultdict(list)
    for t in trajs:
        pair = [hit([v[name] for v in t["groups"]], t["labels"]) for name in (ours, other)]
        questions[t["source"], t["question"]].append(pair[0] - pair[1])
    diffs = [(sum(v), len(v), key[0]) for key, v in sorted(questions.items())]
    total = sum(n for _, n, _ in diffs)
    observed, rng = sum(d for d, _, _ in diffs), random.Random(seed)
    extreme = sum(abs(sum(d * rng.choice((1, -1)) for d, _, _ in diffs)) >= abs(observed) for _ in range(ROUNDS))
    by_source = defaultdict(list)
    for d, n, source in diffs:
        by_source[source].append((d, n))
    means = []
    for _ in range(ROUNDS):
        picked = [x for items in by_source.values() for x in rng.choices(items, k=len(items))]
        means.append(sum(d for d, _ in picked) / sum(n for _, n in picked))
    means.sort()
    return {
        "差距": observed / total,
        "95% 区间": [means[int(ROUNDS * 0.025)], means[int(ROUNDS * 0.975) - 1]],
        "p": (extreme + 1) / (ROUNDS + 1),
    }


def decide(metrics, tests, agree, extra_done):
    lines = []
    if agree["成立"]:
        lines.append("**分歧有提示作用：成立。** 可以请求合入汇总算子。")
    elif agree["成立"] is None:
        lines.append("**分歧有没有提示作用：算不出来。** 没有足够的有效步骤。")
    else:
        lines.append("**分歧有提示作用：不成立。** A 和 B 没有都达到 2 倍。")
    if not tests:
        return lines + ["C 还没跑，先不判断主裁判有没有用。"]
    best = max(SINGLE, key=lambda g: metrics[g]["首错找准率"])
    higher = all(t["差距"] > 0 for t in tests.values())
    clear = higher and all(t["p"] < ALPHA for t in tests.values())
    no_harm = metrics["丁"]["冤枉率"] <= metrics[best]["冤枉率"]
    if clear and no_harm:
        lines.append("**主裁判让结果更准：成立。** 可以再请求合入主裁判算子。")
    elif clear:
        lines.append(f"**主裁判让结果更准：不成立。** 找错更准了，但冤枉率比{best}组高。")
    elif higher and not extra_done:
        lines.append("**主裁判让结果更准：说不准。** 丁比三个单裁判都高，但差距不够明显。可以补一次题（只能补一次）。")
    elif higher:
        lines.append("**主裁判让结果更准：说不准。** 已经补过一次题，到此为止，照实写“没有看出明显差别”。")
    else:
        lines.append("**主裁判让结果更准：不成立。** 丁没有同时高于三个单裁判。")
    return lines


def load(splits, root):
    trajs, calls = [], defaultdict(dict)
    for split in splits:
        results = {}
        for judge in "abc":
            path = root / split / judge
            rows = read_jsonl(path / "results.jsonl", missing_ok=True)
            if rows:
                results[judge] = {r["id"]: r for r in rows}
            for c in read_jsonl(path / "calls.jsonl", missing_ok=True):
                if "usd" in c:
                    calls[judge].setdefault(c["id"], []).append(c)
        for answer in read_jsonl(WORK / "answers" / f"{split}.jsonl"):
            ids = [i for i, _ in answer["steps"]]
            for judge, found in results.items():
                missing = sum(i not in found for i in ids)
                if missing:
                    raise SystemExit(f"{split} 的裁判 {judge} 还没跑完，先把它跑完再算分")
            votes = [{j: vote(found[i]["score"]) for j, found in results.items()} for i in ids]
            trajs.append(
                {
                    **answer,
                    "ids": ids,
                    "labels": [label for _, label in answer["steps"]],
                    "votes": votes,
                    "groups": [group_votes(v, label == -1) for v, (_, label) in zip(votes, answer["steps"])],
                    "results": [{j: found[i] for j, found in results.items()} for i in ids],
                }
            )
    judges = sorted(trajs[0]["votes"][0])
    if any(sorted(v) != judges for t in trajs for v in t["votes"]):
        raise SystemExit("有的裁判只跑了一部分题目（比如补题没有都跑），先补齐再算分")
    if not {"a", "b"} <= set(judges):
        raise SystemExit("至少要先跑完 A 和 B")
    return trajs, calls, judges


def costs(trajs, calls, judges, prices):
    """每种做法单独使用时要花多少。都按没有缓存的价格算，避免不公平。"""

    def usage(judge, ids):
        rows = [c for i in ids for c in calls[judge].get(i, [])]
        price = prices[judge]
        usd = sum(c["input_tokens"] * price["input"] + c["output_tokens"] * price["output"] for c in rows) / 1e6
        return len(rows), sum(c["input_tokens"] + c["output_tokens"] for c in rows), usd

    every = [i for t in trajs for i in t["ids"]]
    split = [
        i for t in trajs for i, v in zip(t["ids"], t["votes"]) if None not in (v["a"], v["b"]) and v["a"] != v["b"]
    ]
    plan = {"甲": [("a", every)], "戊": [("b", every)], "丙": [("a", every), ("b", every)]}
    if "c" in judges:
        plan["乙"] = [("c", every)]
        plan["丁"] = plan["丙"] + [("c", split)]
    out = {}
    for name, parts in sorted(plan.items(), key=lambda x: list(NAMES).index(x[0])):
        n, tokens, usd = (sum(x) for x in zip(*(usage(j, ids) for j, ids in parts)))
        out[name] = {
            "每步调用": n / len(every),
            "每步 token": tokens / len(every),
            "每千步美元": usd / len(every) * 1000,
            "每千步人工看": sum(unsettled(name, v) for t in trajs for v in t["votes"]) / len(every) * 1000,
        }
    return out


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def judge_rows(trajs, judges):
    rows = {}
    for j in judges:
        votes = [v[j] for t in trajs for v in t["votes"]]
        rows[j] = {
            "失败率": rate(sum(v is None for v in votes), len(votes)),
            "判有错": rate(sum(v is True for v in votes), sum(v is not None for v in votes)),
        }
    return rows


def suspicious(trajs, judges):
    """所有裁判意见一致、却和人工标签相反的步骤，最值得人看。"""
    out = []
    for t in trajs:
        for i in scope(t["labels"]):
            votes = {t["votes"][i][j] for j in judges}
            if len(votes) == 1 and votes != {t["labels"][i] == -1} and None not in votes:
                out.append((t, i))
    return out


def quote(text, limit=1500):
    text = text.strip()
    if len(text) > limit:
        text = text[:limit] + f"\n……（后面还有 {len(text) - limit} 个字符）"
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}text\n{text}\n{fence}"


def opinion(result):
    try:
        reason = json.loads(result["record"]).get("rationale", "")
    except (ValueError, AttributeError):
        reason = ""
    return f"{result['score'] * 5:g} 分。{reason}" if valid(result["score"]) else "没有给出有效分数"


def review_list(items, inputs, judges):
    label = {1: "正确", 0: "中性", -1: "错误"}
    lines = [
        "# 抽查清单",
        "",
        "下面这些步骤，所有裁判意见一致，却和人工标签相反。看几条就行，目的是了解标签质量，**不改标签**。",
        "",
        "看完整内容：`python score.py --show 步骤编号`",
    ]
    for t, i in items:
        lines += [
            "",
            f"## {t['ids'][i]}（{t['source']}，第 {i + 1} 步）",
            "",
            f"- 人工标签：**{label[t['labels'][i]]}**",
        ]
        lines += [f"- 裁判 {j.upper()}：{opinion(t['results'][i][j])}" for j in judges]
        lines += ["", quote(inputs[t["ids"][i]]["parts"][-1])]
    return "\n".join(lines) + "\n"


def report(split, trajs, calls, judges, prices, extra_done=False):
    pilot = split == "pilot"
    names = [g for g in NAMES if "c" in judges or g in "甲戊丙"]
    metrics = {g: group_metrics(trajs, g) for g in names}
    agree, stats = agreement(trajs), judge_rows(trajs, judges)
    tests = {} if pilot or "c" not in judges else {f"丁比{g}": compare(trajs, "丁", g) for g in SINGLE}
    steps = sum(len(t["ids"]) for t in trajs)
    title = {"pilot": "试跑", "formal": "正式" + ("（含补题）" if extra_done else "")}[split]
    lines = [
        f"# {title}结果",
        "",
        f"{len(trajs)} 条轨迹，{steps} 步，裁判 {'、'.join(j.upper() for j in judges)}。",
        "",
    ]
    lines += ["## 结论", ""]
    if pilot:
        checks = [
            (all(s["失败率"] < MAX_FAIL_RATE for s in stats.values()), "每个裁判失败率都低于 2%"),
            (all(s["判有错"] not in (None, 0, 1) for s in stats.values()), "没有裁判一边倒地全判有错或全判没错"),
        ]
        lines += ["试跑只检查流程，**不说明多裁判有没有用**。", ""]
        lines += [f"- {'通过' if ok else '**没通过**'}：{text}" for ok, text in checks]
        lines += ["- 还要人工看一遍抽查清单，并确认正式预算。"]
    else:
        lines += [f"- {x}" for x in decide(metrics, tests, agree, extra_done)]
    lines += ["", "## 三种方案比较", "", "单裁判有三种：A、B 和更强的 C。", ""]
    rows = [[k] + [pct(metrics[g][k]) for g in names] for k in metrics["甲"]]
    lines.append(table(["指标"] + [f"{g}：{NAMES[g]}" for g in names], rows))
    lines += [
        "",
        "丙组的“人工”直接用专家答案，等于假设人从不看错，所以是这个方案**最好能到多少**，不参加下面的检验。",
        "",
    ]
    if tests:
        lines += ["## 丁组的差距是不是真的", ""]
        rows = [
            [
                k,
                f"{t['差距'] * 100:+.1f} 个百分点",
                " 到 ".join(f"{x * 100:+.1f}" for x in t["95% 区间"]),
                f"{t['p']:.4f}",
            ]
            for k, t in tests.items()
        ]
        lines += [table(["比较", "首错找准率差距", "95% 区间", "p"], rows), ""]
        lines += [f"p 是假如两组其实没差别，出现这么大差距的概率。三个都低于 {ALPHA} 才算数。", ""]
    lines += ["## A、B 一致时是否更可信", ""]
    lines += [table(["指标", "数值"], [[k, pct(v)] for k, v in agree.items() if k != "成立"]), ""]
    lines += ["## 每个裁判", ""]
    lines += [
        table(
            ["裁判", "失败率", "判有错的比例"],
            [[j.upper(), pct(s["失败率"]), pct(s["判有错"])] for j, s in stats.items()],
        ),
        "",
    ]
    lines += ["## 按任务来源看首错找准率", "", "只帮助理解，不单独下结论。", ""]
    by_source = defaultdict(list)
    for t in trajs:
        by_source[t["source"]].append(t)
    lines.append(
        table(
            ["来源", "轨迹", "有错的轨迹"] + names,
            [
                [s, len(ts), sum(first_error(t["labels"]) is not None for t in ts)]
                + [pct(group_metrics(ts, g)["首错找准率"]) for g in names]
                for s, ts in sorted(by_source.items())
            ],
        )
    )
    money = costs(trajs, calls, judges, prices)
    lines += ["", "## 每种做法单独用时的成本", "", "都按没有缓存、没有折扣的价格算，方便公平比较。", ""]
    rows = [
        [f"{g}：{NAMES[g]}", f"{m['每步调用']:.2f}", f"{m['每步 token']:,.0f}", f"{m['每千步美元']:.2f}"]
        + [f"{m['每千步人工看']:.0f}"]
        for g, m in money.items()
    ]
    lines += [table(["做法", "每步调用次数", "每步 token", "每千步美元", "每千步要人工看几步"], rows), ""]
    spent = {j: sum(c["usd"] for rows in calls[j].values() for c in rows) for j in judges}
    lines += [
        "实验实际花费（按价目表）：" + "，".join(f"{j.upper()} {usd:.2f} 美元" for j, usd in spent.items()) + "。",
        "",
    ]
    seen = Counter(label for t in trajs for label in t["labels"])
    lines += [f"人工标签分布：正确 {seen[1]} 步，中性 {seen[0]} 步，错误 {seen[-1]} 步。", ""]
    data = {"做法": metrics, "检验": tests, "一致性": agree, "裁判": stats, "成本": money, "实际花费": spent}
    return "\n".join(lines), data


def show(step_id, root):
    for split in SPLITS:
        for r in read_jsonl(WORK / "inputs" / f"{split}.jsonl"):
            if r["id"] == step_id:
                print("".join(r["parts"]))
                for j in "abc":
                    for row in read_jsonl(root / split / j / "results.jsonl", missing_ok=True):
                        if row["id"] == step_id:
                            print(f"裁判 {j.upper()}：{opinion(row)}")
                return
    raise SystemExit("没有这个步骤编号")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["pilot", "formal"])
    parser.add_argument("--extra", action="store_true", help="把补的题也算进来")
    parser.add_argument("--show", metavar="步骤编号")
    parser.add_argument("--fake", action="store_true", help="用假模型的结果，检查流程")
    args = parser.parse_args()
    root = WORK / ("runs-fake" if args.fake else "runs")
    if args.show:
        return show(args.show, root)
    if not args.split or (args.extra and args.split != "formal"):
        parser.error("要指定 --split，而且 --extra 只能和 formal 一起用")

    splits = [args.split] + (["extra"] if args.extra else [])
    trajs, calls, judges = load(splits, root)
    config = json.loads((HERE / "judges.json").read_text(encoding="utf-8"))
    text, data = report(args.split, trajs, calls, judges, {j: config[j]["price"] for j in judges}, args.extra)
    out = WORK / ("reports-fake" if args.fake else "reports") / "-".join(splits)
    out.mkdir(parents=True, exist_ok=True)
    (out / "结果.md").write_text(text, encoding="utf-8")
    (out / "指标.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    inputs = {r["id"]: r for s in splits for r in read_jsonl(WORK / "inputs" / f"{s}.jsonl")}
    items = suspicious(trajs, judges)
    (out / "抽查清单.md").write_text(review_list(items, inputs, judges), encoding="utf-8")
    print(text)
    print(f"结果和抽查清单（{len(items)} 步）在 {out}")


if __name__ == "__main__":
    main()
