"""Proxy tests against a fake llama-server (no model needed). Run: python3 -m unittest tests/test_proxy.py"""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALLS = []


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeLlama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        d = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_GET(self):
        if self.path == "/health":
            return self._send({"status": "ok"})
        if self.path == "/v1/models":
            return self._send({"object": "list", "data": [{"id": "dark", "object": "model"}]})
        self._send({"error": "nf"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append(body)
        if self.headers.get("Authorization") != "Bearer upkey":
            return self._send({"error": "bad upstream key"}, 401)
        if self.path == "/v1/embeddings":
            t = body["input"].lower()
            v = [1.0 if "python" in t else 0.0, 1.0 if "pizza" in t else 0.0, 0.1]
            return self._send({"data": [{"embedding": v}]})
        msgs = body["messages"]
        sysmsg = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
        if "strict reviewer" in sysmsg:
            reply = "The year is not supported by anything in the conversation.\nSCORE: 4/10"
        elif msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith("Review notes"):
            reply = "FINAL: I'm not sure of the exact year."
        else:
            reply = "DRAFT: It happened in 1875."
        names = [t["function"]["name"] for t in body.get("tools") or []]
        if "run_code" in names and msgs[-1]["role"] == "tool":
            out = msgs[-1]["content"]
            msg = {"role": "assistant", "content": "Ran it. Tool said: " + out}
            return self._send({"id": "chatcmpl-ag", "object": "chat.completion", "model": "dark",
                               "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})
        if "run_code" in names and msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith("AGENT:"):
            code = msgs[-1]["content"][len("AGENT:"):]
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "rc1", "type": "function", "function": {"name": "run_code", "arguments": json.dumps({"code": code})}}]}
            return self._send({"id": "chatcmpl-ag", "object": "chat.completion", "model": "dark",
                               "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]})
        if body.get("tools") and "weather" in msgs[-1]["content"]:
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Pune\"}"}, "id": "c1"}]}
        else:
            msg = {"role": "assistant", "content": reply}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in [reply[:6], reply[6:]]:
                ch = {"id": "chatcmpl-up1", "choices": [{"index": 0, "delta": {"content": piece}}]}
                d = b"data: " + json.dumps(ch).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d))
            d = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(d), d))
            return
        self._send({"id": "chatcmpl-up%d" % len(CALLS), "object": "chat.completion", "model": "dark",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up_port, cls.port = free_port(), free_port()
        cls.fake = ThreadingHTTPServer(("127.0.0.1", cls.up_port), FakeLlama)
        threading.Thread(target=cls.fake.serve_forever, daemon=True).start()
        cls.tmp = tempfile.mkdtemp()
        env = dict(os.environ, AGENT_CODE_TIMEOUT="2", PROXY_PORT=str(cls.port), UPSTREAM="http://127.0.0.1:%d" % cls.up_port,
                   EMBED_URL="http://127.0.0.1:%d" % cls.up_port, UPSTREAM_KEY="upkey", API_KEY="k1,k2",
                   MEMORY="1", LOG_CONVERSATIONS="1", DATA_DIR=cls.tmp, EMBED_QUERY_PREFIX="", HF_TOKEN="", FEEDBACK_REPO="")
        cls.proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "serve", "proxy.py")], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", cls.port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(5)
        cls.proc.stdout.close()
        cls.fake.shutdown()
        cls.fake.server_close()

    def req(self, method, path, body=None, headers=None, key="k1"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Content-Type": "application/json"}
        if key:
            h["Authorization"] = "Bearer " + key
        h.update(headers or {})
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    def test_auth(self):
        r, _ = self.req("GET", "/v1/models", key=None)
        self.assertEqual(r.status, 401)
        r, _ = self.req("GET", "/v1/models", key="wrong")
        self.assertEqual(r.status, 401)
        r, d = self.req("GET", "/v1/models", key="k2")
        self.assertEqual(json.loads(d)["data"][0]["id"], "dark")

    def test_health_open(self):
        r, d = self.req("GET", "/health", key=None)
        self.assertEqual(r.status, 200)

    def test_plain_chat_and_redacted_log(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi my key is sk-ABCDEFGHIJKLMNOPQRSTUVWX and hf_abcdefghijklmnopqrstuvwxyz12"}]},
                        headers={"X-Dark-Memory": "0"})
        self.assertEqual(r.status, 200)
        cid = json.loads(d)["id"]
        import sqlite3
        row = sqlite3.connect(os.path.join(self.tmp, "dark.sqlite3")).execute(
            "SELECT request FROM logs WHERE id=?", (cid,)).fetchone()
        self.assertNotIn("sk-ABCD", row[0])
        self.assertNotIn("hf_abcd", row[0])
        self.assertIn("REDACTED", row[0])

    def test_log_opt_out(self):
        r, d = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "secret chat"}]},
                        headers={"X-Dark-Log": "0", "X-Dark-Memory": "0"})
        cid = json.loads(d)["id"]
        r, _ = self.req("POST", "/v1/feedback", {"id": cid, "rating": "up"})
        self.assertEqual(r.status, 404)

    def test_verify_revises_nonstream(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"verify": True, "messages": [{"role": "user", "content": "When was it built?"}]},
                        headers={"X-Dark-Memory": "0"})
        self.assertEqual(r.getheader("X-Dark-Verify"), "revised")
        self.assertEqual(r.getheader("X-Dark-Verify-Score"), "4.0")
        self.assertIn("FINAL", json.loads(d)["choices"][0]["message"]["content"])
        self.assertNotIn("verify", CALLS[-1])  # proxy-only field not forwarded

    def test_verify_revises_stream(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"stream": True, "messages": [{"role": "user", "content": "When was it built?"}]},
                        headers={"X-Dark-Verify": "1", "X-Dark-Memory": "0"})
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in d.decode().splitlines() if l.startswith("data: {"))
        self.assertEqual(text, "FINAL: I'm not sure of the exact year.")
        self.assertIn("[DONE]", d.decode())

    def test_tool_calls_pass_through_verify(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
        r, d = self.req("POST", "/v1/chat/completions",
                        {"verify": True, "tools": tools, "messages": [{"role": "user", "content": "weather in Pune?"}]},
                        headers={"X-Dark-Memory": "0"})
        msg = json.loads(d)["choices"][0]["message"]
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "get_weather")

    def test_feedback_creates_memory_and_retrieval(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "how do I read a file in python"}]},
                        headers={"X-Dark-Memory": "0"})
        cid = json.loads(d)["id"]
        r, d = self.req("POST", "/v1/feedback", {"id": cid, "rating": "up", "comment": "great"})
        self.assertEqual(r.status, 200)
        self.assertTrue(json.loads(d)["memory_id"])
        self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "python file question"}]})
        injected = CALLS[-1]["messages"][0]
        self.assertEqual(injected["role"], "system")
        self.assertIn("Notes saved from earlier conversations", injected["content"])
        self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "pizza"}]})
        self.assertEqual(CALLS[-1]["messages"][0]["role"], "user")  # unrelated: nothing injected

    def test_memory_crud(self):
        r, d = self.req("POST", "/v1/memory", {"text": "Python 3.12 is installed on the server"})
        mid = json.loads(d)["id"]
        r, d = self.req("GET", "/v1/memory?q=python")
        self.assertIn(mid, [m["id"] for m in json.loads(d)["data"]])
        r, d = self.req("DELETE", "/v1/memory/" + mid)
        self.assertEqual(r.status, 200)

    def test_agent_mode_runs_code(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "AGENT:print(17 * 23)"}]}, {"X-Dark-Agent": "1"})
        self.assertEqual(r.status, 200, d)
        j = json.loads(d)
        self.assertIn("391", j["choices"][0]["message"]["content"])
        self.assertIn("exit_code: 0", j["choices"][0]["message"]["content"])
        self.assertEqual(r.getheader("X-Dark-Agent-Steps"), "1")
        self.assertEqual(len(j["dark_agent_steps"]), 1)

    def test_agent_mode_timeout_and_error(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "AGENT:while True: pass"}]}, {"X-Dark-Agent": "1"})
        self.assertIn("timeout after 2s", json.loads(d)["choices"][0]["message"]["content"])
        r, d = self.req("POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "AGENT:1/0"}]}, {"X-Dark-Agent": "1"})
        c = json.loads(d)["choices"][0]["message"]["content"]
        self.assertIn("exit_code: 1", c)
        self.assertIn("ZeroDivisionError", c)

    def test_agent_mode_stream(self):
        r, d = self.req("POST", "/v1/chat/completions",
                        {"stream": True, "messages": [{"role": "user", "content": "AGENT:print(6*7)"}]}, {"X-Dark-Agent": "1"})
        self.assertEqual(r.status, 200)
        self.assertIn(b"42", d)
        self.assertIn(b"[DONE]", d)

    def test_no_agent_header_no_run_code(self):
        CALLS.clear()
        self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "AGENT:print(1)"}]})
        self.assertFalse(any("run_code" in json.dumps(c.get("tools") or []) for c in CALLS))


if __name__ == "__main__":
    unittest.main()
