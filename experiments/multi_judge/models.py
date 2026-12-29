"""三家模型的接法。每个 Judge 都能像函数一样调用：judge(messages) -> 模型回答的正文。

约定：
- 返回空字符串 = 模型这次没给出可用回答（拒答、被截断），由算子决定要不要再试。
- 限流、断网、服务出错在这里等一会儿再试，不算裁判失败。
- 额度用完、登录失效、参数不对、一直连不上 = StopRun，整个程序停下，不写结果。
"""

import stat
import threading
import time
from datetime import datetime, timezone

import anthropic
import chatgpt_auth
import httpx
import openai

MAX_WAITS = 6  # 连续等待重试这么多次还不行就停下
TIMEOUT = 900


class StopRun(BaseException):
    """必须停下来让人处理。继承 BaseException，因为算子会吞掉普通 Exception 并记成 0 分。"""


class Retry(Exception):
    """临时问题，等一会儿再试。"""

    def __init__(self, reason, after=None):
        super().__init__(reason)
        self.after = after


def load_key(name):
    """从 ~/.config/multi-judge/keys.env 读密钥。任何情况下都不打印内容。"""
    path = chatgpt_auth.CONFIG_DIR / "keys.env"
    if not path.exists():
        raise StopRun(f"没有找到 {path}")
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise StopRun(f"{path} 别人也能读，先运行 chmod 600")
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip().strip("'\"")
    raise StopRun(f"keys.env 里没有 {name}")


def _retry_after(error):
    response = getattr(error, "response", None)
    try:
        return float(response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


class Judge:
    def __init__(self, config, log=None):
        self.config = config
        self.log = log or (lambda row: None)
        self.local = threading.local()  # 每个线程正在判哪一步

    def start(self, step_id, parts):
        self.local.step, self.local.parts, self.local.attempt = step_id, parts, 0

    def __call__(self, messages, **kwargs):
        system, user = messages[0]["content"], messages[1]["content"]
        parts = getattr(self.local, "parts", None) or [user]
        if "".join(parts) != user:
            raise StopRun("发给模型的内容和准备好的输入不一致")
        self.local.attempt = getattr(self.local, "attempt", 0) + 1
        for waits in range(MAX_WAITS + 1):
            begin = time.time()
            row = {"id": getattr(self.local, "step", None), "attempt": self.local.attempt, "waits": waits}
            try:
                row.update(self.call(system, parts))
            except Retry as e:
                self.log({**row, "error": str(e), "seconds": round(time.time() - begin, 1)})
                if waits == MAX_WAITS:
                    raise StopRun(f"等了 {MAX_WAITS} 次还是不行：{e}")
                time.sleep(min(e.after or 2 ** (waits + 1), 120))
            except StopRun as e:
                self.log({**row, "error": str(e), "seconds": round(time.time() - begin, 1)})
                raise
            else:
                row["usd"] = self.cost(row)
                self.log({**row, "seconds": round(time.time() - begin, 1)})
                # 正常内容大约 4 个字符 1 个 token。差得离谱，说明输入被悄悄截断了
                if len(user) > 5000 and row["input_tokens"] < len(user) / 15:
                    raise StopRun(f"输入有 {len(user)} 个字符，却只算了 {row['input_tokens']} 个 token，可能被截断")
                return row["text"] if row["ok"] else ""

    def cost(self, row, cached=True):
        """按价目表算钱。cached=False 时按没有缓存的价格算，方便公平比较。"""
        price = self.config["price"]
        read = row["cache_read"] if cached else 0
        write = row["cache_write"] if cached else 0
        usd = (
            (row["input_tokens"] - read - write) * price["input"]
            + read * price["cache_read"]
            + write * price.get("cache_write", price["input"])
            + row["output_tokens"] * price["output"]
        ) / 1e6
        return usd * self.discount()

    def discount(self):
        return 1.0

    def call(self, system, parts):
        raise NotImplementedError


class DeepSeekJudge(Judge):
    def __init__(self, config, log=None, base_url="https://api.deepseek.com"):
        super().__init__(config, log)
        self.client = openai.OpenAI(api_key=load_key(config["key"]), base_url=base_url, max_retries=0, timeout=TIMEOUT)

    def discount(self, now=None):
        """高峰是北京时间工作日 9–12 点和 14–18 点。法定节假日也按高峰算，宁可多估。"""
        now = now or datetime.now(timezone.utc)
        peak = now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)
        return 1.0 if peak else self.config["price"].get("off_peak", 1.0)

    def call(self, system, parts):
        try:
            r = self.client.chat.completions.create(
                model=self.config["model"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": "".join(parts)}],
                max_tokens=self.config["max_tokens"],
                reasoning_effort=self.config["effort"],
                extra_body={"thinking": {"type": "enabled"}},
            )
        except openai.APIStatusError as e:
            if e.status_code == 429 or e.status_code >= 500:
                raise Retry(f"DeepSeek {e.status_code}", _retry_after(e))
            raise StopRun(f"DeepSeek 返回 {e.status_code}：{e.message[:300]}")
        except openai.APIError as e:
            raise Retry(f"DeepSeek {type(e).__name__}")
        if not r.choices or r.usage is None:
            raise Retry("DeepSeek 返回的内容不完整")
        choice = r.choices[0]
        if choice.finish_reason == "insufficient_system_resource":
            raise Retry("DeepSeek 资源不足")
        return {
            "text": choice.message.content or "",
            "ok": choice.finish_reason == "stop",
            "stop": choice.finish_reason,
            "model": r.model,
            "input_tokens": r.usage.prompt_tokens,
            "cache_read": getattr(r.usage, "prompt_cache_hit_tokens", 0) or 0,
            "cache_write": 0,
            "output_tokens": r.usage.completion_tokens,
        }


class ChatGPTJudge(Judge):
    """默认走 ChatGPT 套餐授权。配置里填了 key，就改用普通 API 密钥。"""

    RETRY_CODES = {
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        "server_error",
        "rate_limit_exceeded",
    }

    def __init__(self, config, log=None, base_url=chatgpt_auth.API_BASE):
        super().__init__(config, log)
        self.base_url = base_url
        self.key = load_key(config["key"]) if config.get("key") else None

    def token(self, stale=None):
        if self.key:
            return self.key
        try:
            return chatgpt_auth.access_token(stale=stale)
        except chatgpt_auth.AuthError as e:
            raise StopRun(str(e))
        except httpx.HTTPError as e:
            raise Retry(f"续期失败：{type(e).__name__}")

    def fail(self, code, status=None, message=""):
        reason = f"OpenAI {status or ''} {code or ''} {message[:300]}".strip()
        if code == "subscription_sharing_usage_limit_exceeded":
            raise StopRun("ChatGPT 用量到上限了，等恢复后运行同一条命令接着跑")
        if code in self.RETRY_CODES or status == 429 or (status or 0) >= 500:
            raise Retry(reason)
        raise StopRun(reason)

    def call(self, system, parts):
        token = self.token()
        try:
            return self.request(token, system, parts)
        except openai.AuthenticationError:
            if self.key:
                raise StopRun("OpenAI 密钥无效")
        try:
            return self.request(self.token(stale=token), system, parts)
        except openai.AuthenticationError:
            raise StopRun("ChatGPT 登录失效，请重新运行 python chatgpt_auth.py login")

    def request(self, token, system, parts):
        client = openai.OpenAI(api_key=token, base_url=self.base_url, max_retries=0, timeout=TIMEOUT)
        text, final = [], None
        try:
            with (
                client,
                client.responses.create(
                    model=self.config["model"],
                    instructions=system,
                    input=[{"role": "user", "content": "".join(parts)}],
                    reasoning={"effort": self.config["effort"]},
                    store=False,
                    stream=True,
                ) as stream,
            ):
                for event in stream:
                    if event.type == "response.output_text.delta":
                        text.append(event.delta)
                    elif event.type == "response.failed":
                        error = event.response.error
                        self.fail(error.code if error else None, message=error.message if error else "")
                    elif event.type in ("response.completed", "response.incomplete"):
                        final = event
        except openai.AuthenticationError:
            raise
        except openai.APIStatusError as e:
            self.fail(e.code, e.status_code, e.message)
        except openai.APIError as e:
            # 断网，或者返回到一半时报错
            if getattr(e, "code", None):
                self.fail(e.code, message=e.message)
            raise Retry(f"OpenAI {type(e).__name__}")
        except httpx.HTTPError as e:
            raise Retry(f"OpenAI {type(e).__name__}")
        if final is None or final.response.usage is None:
            raise Retry("OpenAI 的返回中途断了")
        usage, details = final.response.usage, final.response.incomplete_details
        done = final.type == "response.completed"
        return {
            "text": "".join(text),
            "ok": done,
            "stop": "completed" if done else f"incomplete:{details.reason if details else ''}",
            "model": final.response.model,
            "input_tokens": usage.input_tokens,
            "cache_read": usage.input_tokens_details.cached_tokens if usage.input_tokens_details else 0,
            "cache_write": 0,
            "output_tokens": usage.output_tokens,
        }


class ClaudeJudge(Judge):
    def __init__(self, config, log=None, base_url="https://api.anthropic.com"):
        super().__init__(config, log)
        self.client = anthropic.Anthropic(
            api_key=load_key(config["key"]), base_url=base_url, max_retries=0, timeout=TIMEOUT
        )

    def call(self, system, parts):
        blocks = [{"type": "text", "text": p} for p in parts]
        if len(blocks) > 1:
            # 缓存到历史的最后一块。下一步的历史以它开头，能直接复用
            blocks[-2]["cache_control"] = {"type": "ephemeral"}
        try:
            # 故意不开自动换模型（fallbacks），否则裁判会悄悄变成另一个模型
            with self.client.messages.stream(
                model=self.config["model"],
                max_tokens=self.config["max_tokens"],
                system=system,
                messages=[{"role": "user", "content": blocks}],
                output_config={"effort": self.config["effort"]},
            ) as stream:
                m = stream.get_final_message()
        except anthropic.APIStatusError as e:
            # 返回到一半时的报错，状态码仍是 200
            kind = e.body.get("error", {}).get("type") if isinstance(e.body, dict) else None
            temporary = kind in ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")
            if e.status_code == 429 or e.status_code >= 500 or (e.status_code == 200 and temporary):
                raise Retry(f"Claude {e.status_code} {kind}", _retry_after(e))
            raise StopRun(f"Claude 返回 {e.status_code}：{e.message[:300]}")
        except anthropic.APIError as e:
            raise Retry(f"Claude {type(e).__name__}")
        except httpx.HTTPError as e:
            raise Retry(f"Claude {type(e).__name__}")
        if m.stop_reason is None:
            raise Retry("Claude 的返回中途断了")
        read, write = m.usage.cache_read_input_tokens or 0, m.usage.cache_creation_input_tokens or 0
        return {
            "text": "".join(b.text for b in m.content if b.type == "text"),
            "ok": m.stop_reason == "end_turn",
            "stop": m.stop_reason,
            "model": m.model,
            "input_tokens": m.usage.input_tokens + read + write,
            "cache_read": read,
            "cache_write": write,
            "output_tokens": m.usage.output_tokens,
        }


class FakeJudge(Judge):
    """不联网。用输入内容算出固定的假分数，只用来检查流程。"""

    def call(self, system, parts):
        from common import sha256, to_json

        text = "".join(parts)
        score = int(sha256(self.config["model"] + text)[:4], 16) % 5 + 1
        return {
            "text": to_json({"dimension_scores": {"agent_error": score}, "rationale": "fake"}),
            "ok": True,
            "stop": "stop",
            "model": "fake",
            "input_tokens": len(text) // 4,
            "cache_read": 0,
            "cache_write": 0,
            "output_tokens": 20,
        }


TYPES = {"deepseek": DeepSeekJudge, "chatgpt": ChatGPTJudge, "claude": ClaudeJudge, "fake": FakeJudge}


def make_judge(config, log=None):
    return TYPES[config["type"]](config, log)
