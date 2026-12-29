"""用本机假的登录服务走完授权、续期和注销。不联网，也不打开浏览器。"""

import json
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

import chatgpt_auth as auth
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa


class FakeOpenAI:
    """每个续期令牌只能用一次，用第二次就报错，和真实规则一样。"""

    def __init__(self, server, monkeypatch):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.count, self.refreshes, self.sub = 0, 0, "user-1"
        self.scope, self.claims, self.callback, self.params = auth.SCOPES, {}, {}, None
        self.valid_refresh = None
        server.reply = self.reply
        for name, path in {"TOKEN_URL": "/token", "REVOKE_URL": "/revoke", "JWKS_URL": "/jwks", "API_BASE": ""}.items():
            monkeypatch.setattr(auth, name, server.url + path)

    def browser(self, url):
        self.params = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        back = {"code": "CODE", "state": self.params["state"], "client_id": "oaiapp_1", **self.callback}
        httpx.get(self.params["redirect_uri"], params={k: v for k, v in back.items() if v is not None})
        return True

    def tokens(self):
        self.count += 1
        self.valid_refresh = f"refresh-{self.count}"
        return {
            "access_token": f"access-{self.count}",
            "refresh_token": self.valid_refresh,
            "expires_in": 3600,
            "scope": self.scope,
        }

    def reply(self, path, headers, body):
        form = {k: v[0] for k, v in parse_qs(body).items()}
        if path == "/jwks":
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
            return 200, {}, {"keys": [{**jwk, "kid": "k1", "use": "sig", "alg": "RS256"}]}
        if path == "/revoke":
            return 200, {}, ""
        if form["grant_type"] == "refresh_token":
            self.refreshes += 1
            if form["refresh_token"] != self.valid_refresh:
                return 400, {}, {"error": "refresh_token_reused"}
            return 200, {}, self.tokens()
        assert form["client_id"] == "oaiapp_1" and form["redirect_uri"] == self.params["redirect_uri"]
        claims = {
            "iss": auth.ISSUER,
            "aud": "oaiapp_1",
            "sub": self.sub,
            "exp": time.time() + 600,
            "nonce": self.params["nonce"],
            "email": "someone@example.com",
            **self.claims,
        }
        id_token = jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "k1"})
        return 200, {}, {**self.tokens(), "id_token": id_token}


@pytest.fixture
def fake(server, config_dir, monkeypatch):
    return FakeOpenAI(server, monkeypatch)


def saved(config_dir):
    return json.loads((config_dir / "chatgpt.json").read_text())


def test_login(fake, config_dir, capsys):
    auth.login(fake.browser)
    data = saved(config_dir)
    assert data["client_id"] == "oaiapp_1" and data["access_token"] == "access-1"
    assert stat.S_IMODE((config_dir / "chatgpt.json").stat().st_mode) == 0o600
    first = fake.params
    assert first["client_id"] == "dynamic_agent_client" and first["agent_name_hint"] == auth.APP_NAME
    assert first["redirect_uri"].startswith("http://127.0.0.1:") and first["code_challenge_method"] == "S256"
    out = capsys.readouterr().out
    assert "s***@example.com" in out and "someone" not in out and "access-1" not in out

    # 再次登录要沿用同一个 client_id 和本机编号
    auth.login(fake.browser)
    assert fake.params["client_id"] == "oaiapp_1" and "agent_name_hint" not in fake.params
    assert fake.params["ext_agent_host_id"] == first["ext_agent_host_id"]
    assert fake.params["state"] != first["state"]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"callback": {"state": "other"}}, "state"),
        ({"callback": {"error": "access_denied", "code": None}}, "access_denied"),
        ({"callback": {"client_id": None}}, "client_id"),
        ({"claims": {"nonce": "other"}}, "nonce"),
        ({"claims": {"aud": "other"}}, "InvalidAudience"),
        ({"claims": {"iss": "https://evil.example"}}, "InvalidIssuer"),
        ({"claims": {"exp": 1}}, "Expired"),
        ({"scope": "openid email"}, "权限"),
    ],
)
def test_bad_login_saves_nothing(fake, config_dir, change, message):
    for name, value in change.items():
        setattr(fake, name, value)
    with pytest.raises(auth.AuthError, match=message):
        auth.login(fake.browser)
    assert set(saved(config_dir)) == {"host_id"}


def test_other_account_is_rejected(fake, config_dir):
    auth.login(fake.browser)
    fake.sub = "user-2"
    with pytest.raises(auth.AuthError, match="不是上次那个账号"):
        auth.login(fake.browser)
    assert saved(config_dir)["sub"] == "user-1"


def test_refresh(fake, config_dir):
    auth.login(fake.browser)
    assert auth.access_token() == "access-1" and fake.refreshes == 0
    auth._save({**saved(config_dir), "expires_at": time.time() + 10})
    # 几个线程同时发现快过期，也只能续期一次
    with ThreadPoolExecutor(5) as pool:
        assert set(pool.map(lambda _: auth.access_token(), range(5))) == {"access-2"}
    assert fake.refreshes == 1 and saved(config_dir)["refresh_token"] == "refresh-2"
    # 被服务端拒绝的旧令牌：第一个线程换新，其他线程直接用新的
    assert auth.access_token(stale="access-2") == "access-3"
    assert auth.access_token(stale="access-2") == "access-3"
    assert fake.refreshes == 2


def test_refresh_failure_keeps_file(fake, config_dir):
    auth.login(fake.browser)
    fake.valid_refresh = "gone"
    before = saved(config_dir)
    with pytest.raises(auth.AuthError, match="refresh_token_reused") as e:
        auth.access_token(force=True)
    assert "refresh-1" not in str(e.value) and saved(config_dir) == before


def test_logout_and_not_logged_in(fake, config_dir):
    auth.login(fake.browser)
    auth.logout()
    assert set(saved(config_dir)) == {"host_id"}
    with pytest.raises(auth.AuthError, match="还没有登录"):
        auth.access_token()
