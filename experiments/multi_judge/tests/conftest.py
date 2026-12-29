import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def only_local_network(monkeypatch):
    """测试绝不能连到真实接口：连本机以外的地址，或者解析外部域名，都直接报错。"""
    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def check(host):
        if host not in ("127.0.0.1", "localhost", None):
            pytest.fail(f"测试想连外网：{host}")

    def safe_connect(self, address):
        if isinstance(address, tuple):
            check(address[0])
        return connect(self, address)

    def safe_resolve(host, *args, **kwargs):
        check(host)
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", safe_connect)
    monkeypatch.setattr(socket, "getaddrinfo", safe_resolve)


@pytest.fixture
def server():
    """本机假接口。把 reply 设成 函数(路径, 请求头, 请求体) -> (状态码, 响应头, 内容)。"""

    class Handler(BaseHTTPRequestHandler):
        def handle_any(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0)).decode()
            headers = {k.lower(): v for k, v in self.headers.items()}
            self.server.requests.append((self.path, headers, body))
            status, extra, data = self.server.reply(self.path, headers, body)
            data = data if isinstance(data, str) else json.dumps(data)
            self.send_response(status)
            for key, value in {"Content-Type": "application/json", **extra}.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data.encode())))
            self.end_headers()
            self.wfile.write(data.encode())

        do_GET = do_POST = handle_any

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests, httpd.reply = [], None
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """不碰真实的 ~/.config/multi-judge。"""
    import chatgpt_auth
    import models

    path = tmp_path / "config"
    path.mkdir()
    monkeypatch.setattr(chatgpt_auth, "CONFIG_DIR", path)
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    keys = path / "keys.env"
    keys.write_text("JUDGE_A_DEEPSEEK_KEY=key-a\nJUDGE_C_CLAUDE_KEY='key-c'\nJUDGE_B_OPENAI_KEY=key-b\n")
    keys.chmod(0o600)
    return path
