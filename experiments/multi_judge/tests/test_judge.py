import json

import judge as judge_module
import pytest
from common import read_jsonl
from judge import Runner, check_run, make_op
from models import Judge, StopRun

CONFIG = {"type": "test", "model": "m", "effort": "low", "price": {"input": 1, "cache_read": 1, "output": 1}}
INPUTS = [
    {"id": f"s{t}{i}", "traj": f"t{t}", "seq": i, "parts": ["TOOLS", f"step {t}{i}"]}
    for t in range(3)
    for i in range(4)
]


def answer(score=4):
    return json.dumps({"dimension_scores": {"agent_error": score}, "rationale": "because {braces}"})


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(reply)：reply(步骤内容, 第几次尝试) 返回模型的回答。"""

    def start(reply, name="a", limit=None, workers=1, max_usd=None, model=lambda: "m-1"):
        seen = []

        class TestJudge(Judge):
            def call(self, system, parts):
                seen.append(parts[-1])
                text = reply(parts[-1], self.local.attempt)
                usage = {"input_tokens": 500_000, "cache_read": 0, "cache_write": 0, "output_tokens": 0}
                return {"text": text, "ok": True, "stop": "stop", "model": model(), **usage}

        monkeypatch.setattr(judge_module, "make_judge", lambda config, log: TestJudge(config, log))
        runner = Runner(name, CONFIG, "PROMPT", INPUTS, tmp_path / name, max_usd)
        return runner.run(limit, workers), seen, read_jsonl(tmp_path / name / "results.jsonl", missing_ok=True)

    return start


def test_every_step_is_judged_once(run):
    reason, seen, results = run(lambda *args: answer(), workers=3)
    assert reason is None and len(seen) == 12
    assert {r["id"] for r in results} == {r["id"] for r in INPUTS}
    assert all(r["score"] == 0.8 and "because" in r["record"] for r in results)


def test_resume_after_interruption(run, tmp_path):
    def quota(text, attempt):
        if text == "step 12":
            raise StopRun("用量到上限")
        return answer()

    reason, seen, results = run(quota)
    assert "用量到上限" in reason and len(results) == 6
    # 模拟断电：最后一行只写了一半
    path = tmp_path / "a" / "results.jsonl"
    path.write_bytes(path.read_bytes()[:-20])
    reason, seen, results = run(lambda *args: answer(2))
    assert reason is None
    assert seen == ["step 11", "step 12", "step 13", "step 20", "step 21", "step 22", "step 23"]
    assert len(results) == 12 and len({r["id"] for r in results}) == 12
    assert [r["score"] for r in results[:5]] == [0.8] * 5


def test_limit_counts_finished_steps(run):
    assert len(run(lambda *args: answer(), limit=5)[2]) == 5
    assert run(lambda *args: answer(), limit=5)[1] == []


def test_bad_answers(run):
    replies = {
        "step 00": lambda n: "not json" if n < 3 else answer(5),  # 第三次才对
        "step 01": lambda n: "not json",  # 一直不对，试 3 次后算失败
        "step 02": lambda n: '{"rationale": "no score"}',  # 没有打分，不重试，算失败
    }
    results = run(lambda text, n: replies.get(text, lambda n: answer(1))(n))[2]
    assert [(r["score"], r["attempts"]) for r in results[:4]] == [(1.0, 3), (0.0, 3), (0.0, 1), (0.2, 1)]


def test_stops_after_repeated_failures(run):
    reason, _, results = run(lambda *args: "not json")
    assert "连续 5 步" in reason and len(results) == 5


def test_budget(run):
    # 每次 0.5 美元，上限 2 美元，正好 4 次
    reason, seen, _ = run(lambda *args: answer(), max_usd=2)
    assert "上限" in reason and len(seen) == 4
    # 接着跑时，之前花的也要算进去
    assert run(lambda *args: answer(), max_usd=2)[1] == []


def test_model_change_stops(run):
    names = iter(["m-1", "m-1", "m-2"])
    reason, _, results = run(lambda *args: answer(), model=lambda: next(names))
    assert "模型变了" in reason and len(results) == 2


def test_settings_are_locked(tmp_path):
    path = tmp_path / "x" / "run.json"
    check_run(path, {"model": "m", "prompt": "p"})
    check_run(path, {"model": "m", "prompt": "p"})
    with pytest.raises(SystemExit, match="prompt"):
        check_run(path, {"model": "m", "prompt": "changed"})


def test_real_calls_need_explicit_flags(monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("不应该创建模型")

    monkeypatch.setattr(judge_module, "make_judge", forbidden)
    for argv in (["--judge", "c", "--split", "pilot", "--real"], ["--judge", "a", "--hello"]):
        monkeypatch.setattr("sys.argv", ["judge.py", *argv])
        with pytest.raises(SystemExit) as e:
            judge_module.main()
        assert e.value.code == 2
    assert "--max-usd" in capsys.readouterr().err


def test_same_verdict_as_the_operators(monkeypatch):
    """脚本拼出的丁组，要和“汇总算子 + 主裁判算子”给出的结论一致。"""
    from score import group_votes, vote

    from data_juicer.ops.mapper import (
        LLMJudgeAggregateMapper,
        LLMJudgeArbitrationMapper,
    )
    from data_juicer.utils.constant import Fields, MetaKeys

    scores, calls = {}, []

    class Fake:
        def __init__(self, name):
            self.name = name

        def __call__(self, messages, **kwargs):
            calls.append(self.name)
            return "bad" if scores[self.name] is None else answer(scores[self.name])

    judges = {name: Fake(name) for name in "abc"}
    ops = {name: make_op(name, "PROMPT", judges[name]) for name in "ab"}
    aggregate = LLMJudgeAggregateMapper(
        score_keys=["llm_analysis_score__a", "llm_analysis_score__b"], strategy="majority", pass_score=0.8
    )
    make_op("c", "PROMPT", judges["c"])  # 让主裁判算子内部也用假模型
    arbitrate = LLMJudgeArbitrationMapper(
        api_model="c", score_filter="llm_analysis_filter", system_prompt="PROMPT", dim_required_keys=["agent_error"]
    )
    values = [None, 1, 3, 4, 5]
    for a in values:
        for b in values:
            for c in values:
                scores.update(a=a, b=b, c=c)
                sample = {"text": "x", Fields.stats: {}, Fields.meta: {}}
                for name, op in ops.items():
                    monkeypatch.setattr(
                        "data_juicer.ops.filter.llm_analysis_filter.get_model", lambda *k, j=judges[name]: j
                    )
                    op.compute_stats_single(sample)
                calls.clear()
                monkeypatch.setattr("data_juicer.ops.filter.llm_analysis_filter.get_model", lambda *k: judges["c"])
                verdict = arbitrate.process_single(aggregate.process_single(sample))[Fields.meta][
                    MetaKeys.llm_judge_verdict
                ]
                expected = verdict["score"] >= 0.8 - 1e-6 if verdict["status"] in ("agreed", "arbitrated") else None
                ours = group_votes({k: vote(None if v is None else v / 5) for k, v in scores.items()})
                assert ours["丁"] is expected, (scores, verdict)
                # 只有 A、B 都有效且意见不同，才会调用主裁判
                assert bool(calls) == (None not in (a, b) and (a >= 4) != (b >= 4))
