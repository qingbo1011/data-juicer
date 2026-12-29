"""用本机假接口走真实 SDK，检查请求内容、计费和报错处理。不联网。"""

import json
from datetime import datetime, timezone

import pytest
from common import HERE
from models import ChatGPTJudge, ClaudeJudge, DeepSeekJudge, StopRun, load_key

CONFIG = json.loads((HERE / "judges.json").read_text())
PARTS = ["TOOLS ", "HISTORY ", "STEP"]
MESSAGES = [{"role": "system", "content": "PROMPT"}, {"role": "user", "content": "".join(PARTS)}]
ANSWER = '{"dimension_scores": {"agent_error": 4}}'


def ask(judge):
    judge.start("s1", PARTS)
    return judge(MESSAGES)


def sse(events, named=False):
    lines = [(f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events]
    return 200, {"Content-Type": "text/event-stream"}, "".join(lines)


def sequence(*replies):
    left = list(replies)
    return lambda *args: left.pop(0) if len(left) > 1 else left[0]


# ---- DeepSeek


def chat(finish="stop", content=ANSWER):
    message = {"role": "assistant", "content": content, "reasoning_content": "THINKING"}
    usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "prompt_cache_hit_tokens": 40}
    choice = {"index": 0, "finish_reason": finish, "message": message}
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "deepseek-flash"}
    return 200, {}, {**body, "choices": [choice], "usage": usage}


def test_deepseek_request_and_cost(server, config_dir, monkeypatch):
    server.reply = lambda *args: chat()
    rows = []
    judge = DeepSeekJudge(CONFIG["a"], rows.append, server.url)
    monkeypatch.setattr(judge, "discount", lambda: 1.0)
    assert ask(judge) == ANSWER
    path, headers, body = server.requests[0]
    body = json.loads(body)
    assert path == "/chat/completions" and headers["authorization"] == "Bearer key-a"
    assert body["messages"] == MESSAGES
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"
    assert "temperature" not in body
    assert rows[0]["usd"] == pytest.approx((60 * 0.3 + 40 * 0.006 + 50 * 1.2) / 1e6)
    assert "key-a" not in json.dumps(rows)


def test_deepseek_peak_hours(config_dir):
    judge = DeepSeekJudge(CONFIG["a"])
    hour = lambda day, h: datetime(2026, 12, day, h, tzinfo=timezone.utc)  # noqa: E731
    assert judge.discount(hour(28, 2)) == 1.0  # 周一北京时间 10 点
    assert judge.discount(hour(28, 5)) == 0.5  # 13 点
    assert judge.discount(hour(28, 9)) == 1.0  # 17 点
    assert judge.discount(hour(27, 2)) == 0.5  # 周日


def test_deepseek_waits_then_succeeds(server, config_dir):
    server.reply = sequence((429, {}, {"error": {"message": "slow"}}), (503, {}, "busy"), chat())
    rows = []
    assert ask(DeepSeekJudge(CONFIG["a"], rows.append, server.url)) == ANSWER
    assert len(server.requests) == 3
    assert [("error" in r, r["attempt"], r["waits"]) for r in rows] == [(True, 1, 0), (True, 1, 1), (False, 1, 2)]


@pytest.mark.parametrize("status", [400, 401, 402])
def test_deepseek_stops(server, config_dir, status):
    server.reply = lambda *args: (status, {}, {"error": {"message": "no"}})
    with pytest.raises(StopRun, match=str(status)):
        ask(DeepSeekJudge(CONFIG["a"], base_url=server.url))
    assert len(server.requests) == 1


def test_truncated_answer_is_not_used(server, config_dir):
    server.reply = lambda *args: chat(finish="length", content='{"dimension_scores": {"agent')
    assert ask(DeepSeekJudge(CONFIG["a"], base_url=server.url)) == ""


def test_stops_when_always_busy(server, config_dir):
    server.reply = lambda *args: (500, {}, "down")
    with pytest.raises(StopRun, match="等了"):
        ask(DeepSeekJudge(CONFIG["a"], base_url=server.url))
    assert len(server.requests) == 7


def test_silent_truncation_is_noticed(server, config_dir):
    server.reply = lambda *args: chat()
    judge = DeepSeekJudge(CONFIG["a"], base_url=server.url)
    with pytest.raises(StopRun, match="截断"):
        judge([MESSAGES[0], {"content": "x" * 50_000}])


# ---- GPT


def response(status="completed", **extra):
    usage = {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 30},
        "output_tokens": 50,
        "output_tokens_details": {"reasoning_tokens": 20},
        "total_tokens": 150,
    }
    body = {"id": "r", "object": "response", "created_at": 1, "model": "gpt-6-luna", "status": status, "output": []}
    return {**body, "usage": usage, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], **extra}


def delta(text):
    ids = {"item_id": "i", "output_index": 0, "content_index": 0, "logprobs": []}
    return {"type": "response.output_text.delta", "sequence_number": 1, "delta": text, **ids}


def ended(kind="completed", **extra):
    return {"type": f"response.{kind}", "sequence_number": 2, "response": response(kind, **extra)}


def gpt(server, rows=None, **config):
    log = rows.append if rows is not None else None
    return ChatGPTJudge({**CONFIG["b"], "key": "JUDGE_B_OPENAI_KEY", **config}, log, server.url)


def test_gpt_request(server, config_dir):
    server.reply = lambda *args: sse([delta(ANSWER[:5]), delta(ANSWER[5:]), ended()])
    rows = []
    assert ask(gpt(server, rows)) == ANSWER
    path, headers, body = server.requests[0]
    assert path == "/responses" and headers["authorization"] == "Bearer key-b"
    # 套餐授权这条通道不接受别的参数，多一个就会报错
    assert json.loads(body) == {
        "model": "gpt-6-luna",
        "instructions": "PROMPT",
        "input": [{"role": "user", "content": "".join(PARTS)}],
        "reasoning": {"effort": "medium"},
        "store": False,
        "stream": True,
    }
    assert (rows[0]["input_tokens"], rows[0]["cache_read"], rows[0]["output_tokens"]) == (100, 30, 50)


def test_gpt_plan_limit_stops(server, config_dir):
    code = "subscription_sharing_usage_limit_exceeded"
    server.reply = lambda *args: (429, {}, {"error": {"code": code, "message": "limit"}})
    with pytest.raises(StopRun, match="用量到上限"):
        ask(gpt(server))
    # 返回到一半才报错，也要停下
    server.reply = lambda *args: sse([delta("{"), ended("failed", error={"code": code, "message": "limit"})])
    with pytest.raises(StopRun, match="用量到上限"):
        ask(gpt(server))
    assert len(server.requests) == 2


def test_gpt_not_eligible_stops(server, config_dir):
    error = {"code": "subscription_sharing_user_not_eligible", "message": "no"}
    server.reply = lambda *args: (403, {}, {"error": error})
    with pytest.raises(StopRun, match="not_eligible"):
        ask(gpt(server))


def test_gpt_broken_stream_is_retried(server, config_dir):
    server.reply = sequence(
        sse([delta("{")]),
        sse([delta("{"), ended("failed", error={"code": "server_error", "message": "x"})]),
        (503, {}, {"detail": "unavailable"}),
        sse([delta(ANSWER), ended()]),
    )
    assert ask(gpt(server)) == ANSWER
    assert len(server.requests) == 4


def test_gpt_incomplete_is_not_used(server, config_dir):
    server.reply = lambda *args: sse([delta("{"), ended("incomplete", incomplete_details={"reason": "content_filter"})])
    rows = []
    assert ask(gpt(server, rows)) == ""
    assert rows[0]["stop"] == "incomplete:content_filter"


def test_gpt_refreshes_token_once(server, config_dir, monkeypatch):
    import chatgpt_auth

    monkeypatch.setattr(chatgpt_auth, "access_token", lambda stale=None: "new" if stale == "old" else "old")
    ok, denied = sse([delta(ANSWER), ended()]), (401, {}, {"detail": "expired"})
    server.reply = lambda path, headers, body: ok if headers["authorization"] == "Bearer new" else denied
    assert ask(gpt(server, key=None)) == ANSWER
    server.reply = lambda *args: denied
    with pytest.raises(StopRun, match="重新运行"):
        ask(gpt(server, key=None))


# ---- Claude


def claude_events(stop="end_turn"):
    usage = {"input_tokens": 10, "cache_read_input_tokens": 70, "cache_creation_input_tokens": 20, "output_tokens": 1}
    message = {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6", "content": []}
    empty = {"stop_reason": None, "stop_sequence": None}
    return [
        {"type": "message_start", "message": {**message, **empty, "usage": usage}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": ANSWER}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 50},
        },
        {"type": "message_stop"},
    ]


def test_claude_request_and_cost(server, config_dir, monkeypatch):
    # Claude Code 会设置这些变量，不能影响这里
    monkeypatch.setenv("ANTHROPIC_API_KEY", "wrong")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "wrong")
    server.reply = lambda *args: sse(claude_events(), named=True)
    rows = []
    assert ask(ClaudeJudge(CONFIG["c"], rows.append, server.url)) == ANSWER
    path, headers, body = server.requests[0]
    body = json.loads(body)
    assert path == "/v1/messages" and "key-c" in str(headers) and "wrong" not in str(headers)
    assert body["output_config"] == {"effort": "medium"} and body["system"] == "PROMPT"
    assert not {"temperature", "thinking", "fallbacks"} & set(body)
    blocks = body["messages"][0]["content"]
    assert [b["text"] for b in blocks] == PARTS
    assert ["cache_control" in b for b in blocks] == [False, True, False]
    assert rows[0]["input_tokens"] == 100
    assert rows[0]["usd"] == pytest.approx((10 * 2 + 70 * 0.1 + 20 * 2.5 + 50 * 10) / 1e6)


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_claude_unfinished_is_not_used(server, config_dir, stop):
    server.reply = lambda *args: sse(claude_events(stop), named=True)
    assert ask(ClaudeJudge(CONFIG["c"], base_url=server.url)) == ""


def test_claude_overloaded_is_retried(server, config_dir):
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    server.reply = sequence(
        (529, {}, error),
        sse(claude_events()[:3] + [error], named=True),
        sse(claude_events()[:6], named=True),
        sse(claude_events(), named=True),
    )
    assert ask(ClaudeJudge(CONFIG["c"], base_url=server.url)) == ANSWER
    assert len(server.requests) == 4


def test_claude_no_credit_stops(server, config_dir):
    error = {"type": "invalid_request_error", "message": "Your credit balance is too low"}
    server.reply = lambda *args: (400, {}, {"type": "error", "error": error})
    with pytest.raises(StopRun, match="credit balance"):
        ask(ClaudeJudge(CONFIG["c"], base_url=server.url))


# ---- 密钥


def test_keys_are_checked(config_dir):
    with pytest.raises(StopRun, match="没有 MISSING"):
        load_key("MISSING")
    (config_dir / "keys.env").chmod(0o644)
    with pytest.raises(StopRun, match="chmod 600"):
        load_key("JUDGE_A_DEEPSEEK_KEY")


def test_tests_cannot_reach_real_apis(config_dir):
    for make, name in ((DeepSeekJudge, "a"), (ClaudeJudge, "c")):
        with pytest.raises(pytest.fail.Exception, match="想连外网"):
            ask(make(CONFIG[name]))
    with pytest.raises(pytest.fail.Exception, match="想连外网"):
        ask(ChatGPTJudge({**CONFIG["b"], "key": "JUDGE_B_OPENAI_KEY"}))
