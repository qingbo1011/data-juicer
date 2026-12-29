"""用手工能算清楚的小例子验算指标。"""

import json

import pytest
import score
from score import (
    agreement,
    combine,
    compare,
    decide,
    first_error,
    group_metrics,
    group_votes,
    hit,
    vote,
)

T, F, N = True, False, None


def traj(labels, a, b, c=None, question="q", source="x"):
    votes = [dict(zip("abc", v)) for v in zip(a, b, c or [N] * len(a))]
    return {
        "source": source,
        "question": question,
        "labels": labels,
        "votes": votes,
        "groups": [group_votes(v, label == -1) for v, label in zip(votes, labels)],
        "ids": [f"{question}-{i}" for i in range(len(labels))],
    }


def test_vote():
    assert [vote(s / 5) for s in (1, 2, 3, 4, 5)] == [F, F, F, T, T]
    assert vote(0.0) is None and vote(1.2) is None


def test_combine():
    assert combine(T, F, T, True) is T and combine(T, F, F, True) is F
    assert combine(T, F, T, False) is None
    assert combine(T, T, F, True) is T
    # A 失败时不能改用 C
    assert combine(N, T, T, True) is None


@pytest.mark.parametrize(
    "verdicts, labels, expected",
    [
        ([F, T, F], [1, -1, -1], True),  # 找准，后面判成什么都不影响
        ([T, T, F], [1, -1, -1], False),  # 报早了
        ([F, F, T], [1, -1, -1], False),  # 漏掉了第一个错
        ([F, F, F], [1, 0, 1], True),  # 全程没错，中性也算没错
        ([F, T, F], [1, 0, 1], False),  # 冤枉
        ([N, T, F], [1, -1, 1], False),  # 之前有一步失败
        ([F, N, F], [1, -1, 1], False),  # 关键那步失败
        ([F, T, N], [1, -1, 1], True),  # 之后才失败，不影响
    ],
)
def test_hit(verdicts, labels, expected):
    assert hit(verdicts, labels) is expected
    assert first_error([1, 0]) is None


def test_group_metrics():
    trajs = [
        traj([1, -1, -1], [F, T, F], [F, F, F]),  # 找准；第三步不统计
        traj([1, 0], [T, F], [F, F]),  # 冤枉一步
        traj([-1], [F], [F]),  # 漏掉
        traj([1, 1], [F, N], [F, F]),  # 失败一步
    ]
    m = group_metrics(trajs, "甲")
    assert m["首错找准率"] == 1 / 4
    assert m["有错的轨迹里找准"] == 1 / 2 and m["没错的轨迹里没误报"] == 0
    assert m["抓错率"] == 1 / 2
    # 统计范围内好步骤有 1+2+0+2=5 个：冤枉 1 个，失败 1 个
    assert m["冤枉率"] == 2 / 5 and m["冤枉率（不算失败的步骤）"] == 1 / 4
    assert m["有结论的步骤"] == 6 / 7 and m["有结论时的准确率"] == 4 / 6


def test_agreement():
    good = [1] * 10
    # 一致 6 步，都错 1 步；分歧 4 步，A 错 2、B 错 2
    a = [F, F, F, F, F, T, T, T, F, F]
    b = [F, F, F, F, F, T, F, F, T, T]
    m = agreement([traj(good, a, b)])
    assert m["分歧率"] == 0.4 and m["一致但都错"] == 1 / 6
    assert m["A 在分歧步骤的误判率"] == m["B 在分歧步骤的误判率"] == 0.5
    assert m["成立"] is True
    # A 总是对，分歧全是 B 的错，不成立
    assert agreement([traj(good, [F] * 10, b)])["成立"] is False
    assert agreement([traj([1], [N], [F])])["成立"] is None


def flips(n_better, n_same, n_worse=0):
    """每题一条轨迹。better：A 判错、C 判对。"""
    kinds = [([T], [F])] * n_better + [([F], [F])] * n_same + [([F], [T])] * n_worse
    out = []
    for i, (a, c) in enumerate(kinds):
        t = traj([1], a, a, c, question=str(i), source=str(i % 2))
        t["groups"] = [{"甲": a[0], "丁": c[0]}]
        out.append(t)
    return out


def test_compare():
    strong = compare(flips(20, 20), "丁", "甲")
    assert strong["差距"] == 0.5 and strong["p"] < 0.001 and strong["95% 区间"][0] > 0
    even = compare(flips(5, 30, 5), "丁", "甲")
    assert even["差距"] == 0 and even["p"] == 1.0
    # 只有 3 题不同：全同号的概率是 2/8
    assert compare(flips(3, 10), "丁", "甲")["p"] == pytest.approx(0.25, abs=0.02)


def test_compare_keeps_questions_together():
    # 同一题的 5 条轨迹一起变好，只能算一份证据，不能算五份
    trajs = [{**t, "question": "same", "source": "x"} for t in flips(5, 0)]
    assert compare(trajs, "丁", "甲")["p"] == 1.0


def test_decide():
    def lines(d, a, c, p, harm=0.1, extra=False, agree=True, b=0.3):
        rates = {"甲": (a, 0.1), "戊": (b, 0.1), "乙": (c, 0.1), "丁": (d, harm)}
        metrics = {k: {"首错找准率": x, "冤枉率": y} for k, (x, y) in rates.items()}
        tests = {f"丁比{k}": {"差距": d - x, "p": p} for k, x in (("甲", a), ("戊", b), ("乙", c))}
        return decide(metrics, tests, {"成立": agree}, extra)[1]

    assert "：成立" in lines(0.6, 0.5, 0.5, 0.001)
    assert "冤枉率" in lines(0.6, 0.5, 0.5, 0.001, harm=0.2)
    assert "可以补一次题" in lines(0.6, 0.5, 0.5, 0.04)  # 0.04 不够，界限是 0.025
    assert "到此为止" in lines(0.6, 0.5, 0.5, 0.04, extra=True)
    assert "不成立" in lines(0.5, 0.6, 0.4, 0.001)
    # 赢了 A 和 C，但 B 单独判更准，也不能算成立
    assert "不成立" in lines(0.6, 0.5, 0.5, 0.001, b=0.7)
    assert "C 还没跑" in decide({}, {}, {"成立": True}, False)[1]
    assert "不成立" in decide({}, {}, {"成立": False}, False)[0]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_unfinished_run_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "WORK", tmp_path)
    steps = [["s1", 1], ["s2", -1]]
    write(tmp_path / "answers" / "pilot.jsonl", [{"traj": "t", "source": "x", "question": "q", "steps": steps}])
    for judge in "ab":
        write(tmp_path / "runs/pilot" / judge / "results.jsonl", [{"id": "s1", "score": 0.2, "record": ""}])
    with pytest.raises(SystemExit, match="还没跑完"):
        score.load(["pilot"], tmp_path / "runs")


def test_report_covers_three_recipes():
    # 每条轨迹 3 步，A 和 B 只在第二步有分歧；第二步是对的，A 冤枉了它，C 没有
    trajs = [traj([1, 1, -1], [F, T, T], [F, F, T], [F, F, T], question=str(i)) for i in range(3)]
    for t in trajs:
        t["results"] = [{}] * 3
    calls = {
        j: {i: [{"input_tokens": 1, "output_tokens": 1, "usd": 0}] for t in trajs for i in t["ids"]} for j in "abc"
    }
    text, data = score.report("formal", trajs, calls, list("abc"), {j: {"input": 1, "output": 1} for j in "abc"})
    row = next(line for line in text.splitlines() if line.startswith("| 冤枉率 |"))
    assert [c.strip() for c in row.split("|")[2:7]] == ["50.0%", "0.0%", "0.0%", "0.0%", "0.0%"]
    assert set(data["检验"]) == {"丁比甲", "丁比戊", "丁比乙"}
    cost = data["成本"]
    # 丁组单独用时，只在分歧的那一步多调用一次 C；丙组把那一步留给人看
    assert cost["丁"]["每步调用"] == pytest.approx(2 + 1 / 3) and cost["丙"]["每步调用"] == 2
    assert [round(cost[g]["每千步人工看"]) for g in "甲戊乙丙丁"] == [0, 0, 0, 333, 0]


def test_judge_b_alone_is_reported_before_c_runs():
    trajs = [traj([1, -1], [F, T], [F, F], question=str(i)) for i in range(3)]
    for t in trajs:
        t["results"] = [{}] * 2
    calls = {
        j: {i: [{"input_tokens": 1, "output_tokens": 1, "usd": 0}] for t in trajs for i in t["ids"]} for j in "ab"
    }
    text, data = score.report("formal", trajs, calls, list("ab"), {j: {"input": 1, "output": 1} for j in "ab"})
    # A 找准了错步，B 漏掉了
    assert {g: m["首错找准率"] for g, m in data["做法"].items()} == {"甲": 1, "戊": 0, "丙": 1}
    assert data["成本"]["戊"]["每步调用"] == 1 and "C 还没跑" in text


def test_human_fills_only_unsettled_steps():
    # A、B 一致时不看人工答案，哪怕它们一起错了
    assert group_votes({"a": F, "b": F}, truth=T)["丙"] is F
    # 有分歧，或者有裁判失败，才交给人
    assert group_votes({"a": T, "b": F}, truth=T)["丙"] is T
    assert group_votes({"a": N, "b": T}, truth=F)["丙"] is F
    # 人工答案不能影响其他组
    for truth in (T, F):
        others = group_votes({"a": T, "b": F, "c": F}, truth)
        assert [others[g] for g in "甲戊乙丁"] == [T, F, F, F]
