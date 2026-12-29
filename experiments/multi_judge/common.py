"""拆步骤、拼裁判输入、读写文件。prepare.py、judge.py、score.py 共用。"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
SPLITS = ("pilot", "formal", "extra")

# 裁判输入文件里每行只能有这几个字段，多一个就报错。只有 parts 会发给模型。
INPUT_FIELDS = {"id", "traj", "seq", "parts"}
# 每条消息只取这几个字段。
MESSAGE_FIELDS = ("role", "content", "name", "tool_calls", "tool_call_id")


def to_json(value):
    return json.dumps(value, ensure_ascii=False)


def sha256(data):
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def pick_visible(raw):
    """从原始数据里只取裁判能看的内容。用白名单，不用黑名单。"""
    return {
        "tools": raw["tools"],
        "messages": [{k: m[k] for k in MESSAGE_FIELDS if k in m} for m in raw["messages"]],
    }


def split_segments(messages):
    """按 (开始, 结束, 是不是 Agent 的一步) 切分消息。

    一步 = 一条 assistant 消息 + 紧跟着的 tool 消息。用户也会调用工具，
    那些 tool 消息跟在 user 后面，归到用户那一段，不算 Agent 的步骤。
    """
    segments, i = [], 0
    while i < len(messages):
        j = i + 1
        if messages[i]["role"] in ("assistant", "user"):
            while j < len(messages) and messages[j]["role"] == "tool":
                j += 1
        segments.append((i, j, messages[i]["role"] == "assistant"))
        i = j
    return segments


def render_segment(messages):
    by_user = messages[0]["role"] == "user"
    out = []
    for m in messages:
        content = m.get("content") or ""
        if m["role"] == "tool":
            who = "result of the user's own action" if by_user else "tool result"
            label = " | ".join([who] + [str(m[k]) for k in ("name", "tool_call_id") if m.get(k)])
            out.append(f"[{label}]\n{content}")
            continue
        if content:
            out.append(f"[{m['role']}]\n{content}")
        if m.get("tool_calls"):
            who = "actions taken by the user, not by the agent" if by_user else "assistant tool calls"
            out.append(f"[{who}]\n{to_json(m['tool_calls'])}")
        elif not content:
            out.append(f"[{m['role']}]\n(empty)")
    return "\n\n".join(out) + "\n\n"


def build_steps(visible):
    """返回 [(assistant 消息的下标, parts)]。

    parts 连起来就是发给裁判的全文：工具说明、之前的每一段、当前步骤。
    分段只为了让 Claude 缓存前面的部分，不改变文字。
    """
    messages = visible["messages"]
    history = [f"# Available tools\n{to_json(visible['tools'])}\n\n# Conversation before this step\n\n"]
    steps = []
    for start, end, is_step in split_segments(messages):
        text = render_segment(messages[start:end])
        if is_step:
            steps.append((start, history + ["# Step to review\n\n" + text]))
        history = history + [text]
    return steps


def check_input(record):
    if set(record) != INPUT_FIELDS:
        raise ValueError(f"裁判输入的字段不对，多了或少了：{sorted(set(record) ^ INPUT_FIELDS)}")
    if not record["parts"] or not all(isinstance(p, str) for p in record["parts"]):
        raise ValueError("裁判输入的 parts 必须是非空的文字列表")
    return record


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(to_json(r) + "\n" for r in rows)
    path.write_text(data, encoding="utf-8")
    return sha256(data)


def read_jsonl(path, missing_ok=False):
    """读 JSONL。中断时可能只写了半行，最后没有换行的那一行不算。"""
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data[: data.rfind(b"\n") + 1].decode("utf-8").split("\n") if line]


def drop_partial_line(path):
    """接着写之前，删掉最后没写完的半行。"""
    path = Path(path)
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            path.write_bytes(data[: data.rfind(b"\n") + 1])
