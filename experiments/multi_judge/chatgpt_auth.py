"""用个人 ChatGPT 套餐授权（Sign in with ChatGPT），不需要密钥。

    python chatgpt_auth.py login    打开浏览器授权
    python chatgpt_auth.py status   看有没有登录、令牌还有多久过期
    python chatgpt_auth.py models   列出账号能用的模型（会联网，不消耗用量）
    python chatgpt_auth.py logout   注销并删除本机令牌

令牌存在 ~/.config/multi-judge/chatgpt.json，只有本人能读。
官方说明：https://developers.openai.com/siwc/token-sharing-open-source/sign-in
"""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import secrets
import threading
import time
import uuid
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import jwt

CONFIG_DIR = Path.home() / ".config" / "multi-judge"
ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
REVOKE_URL = f"{ISSUER}/api/accounts/oauth/revoke"
JWKS_URL = f"{ISSUER}/.well-known/jwks.json"
API_BASE = "https://api.openai.com/v1"
APP_NAME = "Multi Judge Eval"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
LOGIN_TIMEOUT = 300


class AuthError(Exception):
    """登录信息不能用，需要人处理。"""


def _store():
    return CONFIG_DIR / "chatgpt.json"


def _load():
    try:
        return json.loads(_store().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _save(data):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = CONFIG_DIR / f".chatgpt.{secrets.token_hex(4)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, _store())


@contextmanager
def _lock():
    """续期令牌只能用一次，同一时间只让一个进程续期。"""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(CONFIG_DIR / ".chatgpt.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _post_token(form):
    """返回令牌响应。报错信息里只放错误码，不放令牌。"""
    resp = httpx.post(TOKEN_URL, data=form, timeout=30)
    if resp.status_code == 200:
        return resp.json()
    try:
        error = resp.json().get("error")
        code = error.get("code") if isinstance(error, dict) else error
    except ValueError:
        code = None
    if resp.status_code >= 500 or resp.status_code == 429:
        raise httpx.TransportError(f"令牌服务暂时不可用（{resp.status_code}）")
    raise AuthError(f"令牌请求被拒绝（{resp.status_code} {code}）")


def _verify_id_token(token, client_id, nonce):
    keys = jwt.PyJWKSet.from_dict(httpx.get(JWKS_URL, timeout=30).raise_for_status().json())
    kid = jwt.get_unverified_header(token).get("kid")
    try:
        key = next(k for k in keys.keys if k.key_id == kid)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=ISSUER,
            leeway=60,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except StopIteration:
        raise AuthError("ID 令牌的签名密钥不在官方列表里")
    except jwt.PyJWTError as e:
        raise AuthError(f"ID 令牌校验没通过：{type(e).__name__}")
    if not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
        raise AuthError("ID 令牌的 nonce 对不上")
    return claims


def _merge(data, tokens, **extra):
    if PLAN_SCOPE not in tokens.get("scope", "").split():
        raise AuthError("没有拿到使用 ChatGPT 套餐的权限，授权时要同意这一项")
    return {
        **data,
        **extra,
        "access_token": tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "id_token": tokens.get("id_token", data.get("id_token")),
        "scope": tokens["scope"],
        "expires_at": time.time() + tokens["expires_in"],
    }


def _mask(email):
    name, _, domain = (email or "").partition("@")
    return f"{name[:1]}***@{domain}" if domain else "未知"


def login(open_browser=webbrowser.open):
    result, done = {}, threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path != "/auth/callback":
                self.send_error(404)
                return
            result.update({k: v[0] for k, v in parse_qs(url.query).items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("<p>已收到，可以关掉这个页面，回到终端看结果。</p>".encode())
            done.set()

        def log_message(self, *args):
            pass  # 默认日志会把授权码打出来

    with _lock():
        data = _load()
        data.setdefault("host_id", f"urn:uuid:{uuid.uuid4()}")
        _save(data)
        state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            redirect_uri = f"http://127.0.0.1:{server.server_port}/auth/callback"
            params = {
                "client_id": data.get("client_id", "dynamic_agent_client"),
                "ext_agent_host_id": data["host_id"],
                "response_type": "code",
                "redirect_uri": redirect_uri,
                "scope": SCOPES,
                "resource": API_BASE,
                "state": state,
                "nonce": nonce,
                "code_challenge_method": "S256",
                "code_challenge": challenge,
            }
            if "client_id" not in data:
                params["agent_name_hint"] = APP_NAME
            elif data.get("id_token"):
                params["id_token_hint"] = data["id_token"]
            if not open_browser(f"{AUTHORIZE_URL}?{urlencode(params)}"):
                raise AuthError("没能打开浏览器")
            print("浏览器已打开。先看清页面上的邮箱是你自己的个人账号，再点同意。")
            if not done.wait(LOGIN_TIMEOUT):
                raise AuthError("等了 5 分钟没有收到授权结果")
        finally:
            server.shutdown()
            server.server_close()

        if not secrets.compare_digest(result.get("state", ""), state):
            raise AuthError("返回的 state 对不上，已放弃这次登录")
        if "error" in result or "code" not in result:
            raise AuthError(f"授权没有完成：{result.get('error', '没有授权码')}")
        client_id = result.get("client_id") or data.get("client_id")
        if not client_id or client_id == "dynamic_agent_client":
            raise AuthError("没有收到正式的 client_id，注册没有完成")
        if data.get("client_id", client_id) != client_id:
            raise AuthError("返回的 client_id 和之前登记的不一样，已放弃这次登录")

        tokens = _post_token(
            {
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": result["code"],
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "resource": API_BASE,
            }
        )
        claims = _verify_id_token(tokens["id_token"], client_id, nonce)
        if data.get("sub", claims["sub"]) != claims["sub"]:
            raise AuthError("登录的不是上次那个账号。要换账号，先运行 logout")
        email = _mask(claims.get("email"))
        _save(_merge(data, tokens, client_id=client_id, sub=claims["sub"], email=email))
    print(f"登录成功：{email}")


def access_token(force=False, stale=None):
    """返回可用的访问令牌，快过期时自动续期。

    stale：刚被服务端拒绝的令牌。如果别的线程已经换过新的，就直接用新的。
    """
    with _lock():
        data = _load()
        if not data.get("refresh_token"):
            raise AuthError("还没有登录 ChatGPT，先运行 python chatgpt_auth.py login")
        if stale is not None:
            force = data["access_token"] == stale
        if force or data["expires_at"] - time.time() < 300:
            data = _merge(
                data,
                {
                    "scope": data["scope"],
                    **_post_token(
                        {
                            "grant_type": "refresh_token",
                            "client_id": data["client_id"],
                            "refresh_token": data["refresh_token"],
                            "resource": API_BASE,
                        }
                    ),
                },
            )
            _save(data)
        return data["access_token"]


def list_models():
    resp = httpx.get(f"{API_BASE}/models", headers={"Authorization": f"Bearer {access_token()}"}, timeout=30)
    if resp.status_code != 200:
        raise AuthError(f"查模型失败（{resp.status_code}）")
    return [m["slug"] for m in resp.json()["models"] if m.get("visibility") == "list"]


def logout():
    with _lock():
        data = _load()
        if data.get("refresh_token"):
            form = {
                "token": data["refresh_token"],
                "token_type_hint": "refresh_token",
                "client_id": data["client_id"],
            }
            try:
                ok = httpx.post(REVOKE_URL, data=form, timeout=30).status_code == 200
            except httpx.HTTPError:
                ok = False
            print("已注销" if ok else "没能确认注销，请到 ChatGPT 设置里断开这个应用")
        # 换账号要重新登记，只留本机编号
        _save({"host_id": data["host_id"]} if "host_id" in data else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["login", "status", "models", "logout"])
    action = parser.parse_args().action
    try:
        if action == "login":
            login()
        elif action == "models":
            print("\n".join(list_models()))
        elif action == "logout":
            logout()
        else:
            data = _load()
            if not data.get("refresh_token"):
                print("还没有登录")
            else:
                left = int((data["expires_at"] - time.time()) / 60)
                print(
                    f"已登录：{data['email']}，访问令牌{f'还有 {left} 分钟过期' if left > 0 else '已过期，用时会自动续期'}"
                )
    except (AuthError, httpx.HTTPError) as e:
        raise SystemExit(f"失败：{e}")


if __name__ == "__main__":
    main()
