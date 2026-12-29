import json

import prepare
import pytest
from common import SPLITS, build_steps, check_input, pick_visible

CALL = [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]


def raw(question="Q", **extra):
    return {
        "question": question,
        "tools": [{"name": "look"}],
        "messages": [
            {"role": "system", "content": "RULES"},
            {"role": "user", "content": "HELLO"},
            {"role": "assistant", "content": "STEP1", "tool_calls": CALL, "secret": "LEAK"},
            {"role": "tool", "content": "R1A", "name": "look", "tool_call_id": "c1"},
            {"role": "tool", "content": "R1B", "name": "look", "tool_call_id": "c2"},
            {"role": "assistant", "content": "STEP2 <tool_call>{}</tool_call>"},
            {"role": "user", "content": "", "tool_calls": CALL},
            {"role": "tool", "content": "PHONE", "name": "toggle", "tool_call_id": "u1"},
            {"role": "assistant", "content": "STEP3"},
        ],
        "step_labels": {"2": 1, "5": -1, "8": -1},
        "ground_truth": "LEAK",
        "final_label": "LEAK",
        "answer_text": "LEAK",
        "task_description": "LEAK",
        "tool_metrics": "LEAK",
        **extra,
    }


def test_steps_only_see_the_past():
    steps = build_steps(pick_visible(raw(question="LEAK")))
    assert [i for i, _ in steps] == [2, 5, 8]
    first, second, third = ("".join(parts) for _, parts in steps)
    assert "LEAK" not in first + second + third
    # 一步里有两个工具返回，都要带上；后面的内容不能出现
    assert "R1A" in first and "R1B" in first
    assert not any(x in first for x in ("STEP2", "PHONE", "STEP3"))
    # 用户自己操作的结果不属于第二步，只在第三步的历史里出现，并标明是用户做的
    assert "STEP2" in second and "PHONE" not in second
    assert "result of the user's own action | toggle" in third
    assert "actions taken by the user, not by the agent" in third
    assert third.split("# Step to review")[1].strip() == "[assistant]\nSTEP3"


def test_history_is_a_reusable_prefix():
    steps = [parts for _, parts in build_steps(pick_visible(raw()))]
    for before, after in zip(steps, steps[1:]):
        assert after[: len(before) - 1] == before[:-1]


def test_extra_field_is_rejected():
    good = {"id": "s", "traj": "t", "seq": 0, "parts": ["x"]}
    assert check_input(good) == good
    with pytest.raises(ValueError, match="label"):
        check_input({**good, "label": -1})


def dataset(n_questions=39, per_question=5):
    return [raw(f"question {q}") for q in range(n_questions) for _ in range(per_question)]


def test_splits_share_no_question():
    # 前两个题号共用一段题目，必须当成同一题
    rows = dataset() + [raw("question 0") for _ in range(5)]
    out, stats = prepare.build({"x": rows})
    questions = [{a["question"] for a in out[s][1]} for s in SPLITS]
    assert [len(q) for q in questions] == [5, 25, 9]
    assert len(set.union(*questions)) == 39 and stats["x"]["questions"] == 39
    assert [len(out[s][1]) for s in SPLITS] == [5, 50, 18]
    assert "LEAK" not in json.dumps([out[s][0] for s in SPLITS])
    # 答案和输入靠编号一一对应
    inputs, answers = out["pilot"]
    assert [r["id"] for r in inputs] == [i for a in answers for i, _ in a["steps"]]
    assert prepare.build({"x": rows}) == (out, stats)


def test_sampling_ignores_labels():
    flipped = [{**r, "step_labels": {k: 0 for k in r["step_labels"]}} for r in dataset()]
    one, two = prepare.build({"x": dataset()})[0], prepare.build({"x": flipped})[0]
    assert all(one[s][0] == two[s][0] for s in SPLITS)


def test_too_long_trajectory_is_dropped(monkeypatch):
    rows = dataset(40)
    rows[0]["messages"][-1]["content"] = "x" * 5000
    monkeypatch.setattr(prepare, "MAX_CHARS", 4000)
    out, stats = prepare.build({"x": rows})
    assert stats["x"]["dropped_too_long"] == 1
    assert all(sum(map(len, r["parts"])) <= 4000 for s in SPLITS for r in out[s][0])


def test_not_enough_questions():
    with pytest.raises(SystemExit, match="不够"):
        prepare.build({"x": dataset(38)})
