#!/usr/bin/env python3
"""
Dark proxy - an OpenAI-compatible front door for llama-server.

  client --> proxy (:7860, API key) --> llama-server (127.0.0.1:8081, model "dark")
                         |--> llama-server --embedding (127.0.0.1:8082) for memory (optional)

Features (each one off unless turned on):
  * Verify pass   draft -> self-check -> final answer. Turn on per request with the header
                  `X-Dark-Verify: 1` or body field `"verify": true`, or for everything with VERIFY_DEFAULT=1.
  * Memory (RAG)  facts/solutions saved in SQLite with embeddings; the closest ones are added
                  to the prompt. MEMORY=1. Saved from thumbs-up feedback or POST /v1/memory.
  * Chat logging  opt-in LOG_CONVERSATIONS=1. Secrets are redacted before anything is stored.
                  Per-request opt-out: header `X-Dark-Log: 0`. Pushed to a private HF dataset
                  (FEEDBACK_REPO) every LOG_PUSH_MINUTES when HF_TOKEN is set.
  * Feedback      POST /v1/feedback {"id": "<completion id>", "rating": "up"|"down", "comment": "..."}
  * Agent mode    header `X-Dark-Agent: 1` (Crystal v2): a `run_code` tool is added to the request; when the
                  model calls it, the proxy runs the Python in a sandboxed subprocess (own temp dir, timeout,
                  CPU/memory/file-size limits, no inherited env) and feeds the output back, up to AGENT_MAX_STEPS
                  rounds, so the model can test its own code. Other tool calls go back to the client as usual.
                  The sandbox is a plain subprocess, not a container: only enable it behind your API key.
                  AGENT_RUN_CODE=0 turns it off.

Python standard library only (huggingface_hub is used for the push if it is installed).
"""
import array
import http.client
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


def _flag(name, default="0"):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


PORT = int(os.environ.get("PROXY_PORT", os.environ.get("PORT", "7860")))
UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:8081")
UPSTREAM_KEY = os.environ.get("UPSTREAM_KEY", "")
API_KEYS = [k.strip() for k in os.environ.get("API_KEY", "").split(",") if k.strip()]
MODEL_NAME = os.environ.get("MODEL_ALIAS", "dark")
VERIFY_DEFAULT = _flag("VERIFY_DEFAULT")
VERIFY_MAX_TOKENS = int(os.environ.get("VERIFY_MAX_TOKENS", "400"))
MEMORY = _flag("MEMORY")
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8082")
MEMORY_TOP_K = int(os.environ.get("MEMORY_TOP_K", "3"))
MEMORY_MIN_SIM = float(os.environ.get("MEMORY_MIN_SIM", "0.5"))
# bge models want this prefix on search queries (not on stored passages)
EMBED_QUERY_PREFIX = os.environ.get("EMBED_QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
LOG = _flag("LOG_CONVERSATIONS")
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
HF_TOKEN = os.environ.get("HF_TOKEN", "")
FEEDBACK_REPO = os.environ.get("FEEDBACK_REPO", "")
LOG_PUSH_MINUTES = float(os.environ.get("LOG_PUSH_MINUTES", "30"))
UPSTREAM_TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "900"))
AGENT_RUN_CODE = _flag("AGENT_RUN_CODE", "1")
AGENT_MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "6"))
AGENT_CODE_TIMEOUT = int(os.environ.get("AGENT_CODE_TIMEOUT", "20"))
AGENT_MEM_MB = int(os.environ.get("AGENT_MEM_MB", "1024"))

DEFAULT_SYSTEM = ("You are Dark, a helpful AI assistant made for coding and multi-step agent tasks. Think step by "
                  "step, check your work before you answer, and say plainly when you are not sure. When tools are "
                  "available, use them to look things up instead of guessing.")

# ----------------------------------------------------------------------------- redaction
_SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "[REDACTED_JWT]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-]{12,}"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token|access[_-]?key)(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\S+)"),
     r"\1\2[REDACTED]"),
]


def redact(x):
    if isinstance(x, str):
        for pat, rep in _SECRET_PATTERNS:
            x = pat.sub(rep, x)
        return x
    if isinstance(x, list):
        return [redact(i) for i in x]
    if isinstance(x, dict):
        return {k: redact(v) for k, v in x.items()}
    return x


# ----------------------------------------------------------------------------- storage
os.makedirs(DATA_DIR, exist_ok=True)
_db_lock = threading.Lock()
_db = sqlite3.connect(os.path.join(DATA_DIR, "dark.sqlite3"), check_same_thread=False)
_db.executescript("""
CREATE TABLE IF NOT EXISTS logs (id TEXT PRIMARY KEY, ts REAL, updated REAL, request TEXT, response TEXT,
                                 verify TEXT, verify_score REAL, feedback INTEGER, comment TEXT);
CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, ts REAL, text TEXT, emb BLOB, source TEXT);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
""")


def db(sql, args=(), fetch=False):
    with _db_lock:
        cur = _db.execute(sql, args)
        rows = cur.fetchall() if fetch else None
        _db.commit()
        return rows


# ----------------------------------------------------------------------------- upstream http
def _conn(base, timeout=UPSTREAM_TIMEOUT):
    u = urlparse(base)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout), u.path.rstrip("/")


def upstream(method, path, body=None, base=UPSTREAM, key=UPSTREAM_KEY):
    c, prefix = _conn(base)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    c.request(method, prefix + path, body=json.dumps(body).encode() if body is not None else None, headers=headers)
    return c, c.getresponse()


def upstream_json(path, body):
    c, r = upstream("POST", path, body)
    try:
        data = r.read()
        if r.status != 200:
            raise RuntimeError("upstream %s: %s" % (r.status, data[:300]))
        return json.loads(data)
    finally:
        c.close()


# ----------------------------------------------------------------------------- memory (RAG)
def embed(text):
    c, r = upstream("POST", "/v1/embeddings", {"input": text[:4000], "model": "embed"}, base=EMBED_URL, key=UPSTREAM_KEY)
    try:
        data = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError("embedding server %s: %s" % (r.status, str(data)[:200]))
        v = data["data"][0]["embedding"]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]
    finally:
        c.close()


def memory_add(text, source="manual"):
    v = embed(text)
    mid = "mem_" + uuid.uuid4().hex[:12]
    db("INSERT INTO memories VALUES (?,?,?,?,?)", (mid, time.time(), text, array.array("f", v).tobytes(), source))
    return mid


def memory_search(query, k=MEMORY_TOP_K, min_sim=MEMORY_MIN_SIM):
    q = embed(EMBED_QUERY_PREFIX + query)
    out = []
    for mid, text, blob in db("SELECT id, text, emb FROM memories", fetch=True):
        v = array.array("f")
        v.frombytes(blob)
        if len(v) != len(q):
            continue
        s = sum(a * b for a, b in zip(q, v))
        if s >= min_sim:
            out.append((s, mid, text))
    out.sort(reverse=True)
    return [{"id": m, "score": round(s, 3), "text": t} for s, m, t in out[:k]]


def last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return c or ""
    return ""


def inject_memories(body):
    q = last_user_text(body.get("messages", []))
    if not q:
        return []
    hits = memory_search(q)
    if not hits:
        return []
    notes = "\n".join("- " + h["text"].replace("\n", " ")[:800] for h in hits)
    block = ("Notes saved from earlier conversations (may be outdated; use them only if they fit, "
             "and verify before relying on them):\n" + notes)
    msgs = body["messages"]
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n\n" + block)
    else:
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM + "\n\n" + block})
    return [h["id"] for h in hits]


# ----------------------------------------------------------------------------- verify pass
CRITIC_SYSTEM = ("You are a strict reviewer. You check an assistant's draft answer for: factual errors, claims "
                 "that are not supported by the conversation or that the assistant could not know, invented "
                 "APIs/URLs/versions/quotes, bugs or missing edge cases in code, wrong arithmetic, skipped steps, "
                 "and parts of the question that were not answered. Be concrete and brief. If the draft is "
                 "correct and complete, reply exactly: NO ISSUES. Always end with a line 'SCORE: N/10' where 10 "
                 "means fully correct and well supported.")


def render_transcript(messages, limit=12000):
    parts = []
    for m in messages[-12:]:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        if m.get("tool_calls"):
            c = (c or "") + "\n[tool calls] " + json.dumps(m["tool_calls"])[:1500]
        parts.append("[%s]\n%s" % (m.get("role"), c or ""))
    t = "\n\n".join(parts)
    return t[-limit:]


def verify_pass(body):
    """Returns (draft_message, critique_text, score, needs_revision)."""
    draft_req = dict(body, stream=False)
    draft = upstream_json("/v1/chat/completions", draft_req)
    msg = draft["choices"][0]["message"]
    if msg.get("tool_calls"):
        return draft, "", None, False  # tool calls go straight back; the check happens on the next turn
    critic_req = {
        "model": body.get("model", MODEL_NAME), "stream": False, "temperature": 0.2, "max_tokens": VERIFY_MAX_TOKENS,
        "messages": [{"role": "system", "content": CRITIC_SYSTEM},
                     {"role": "user", "content": "Conversation so far:\n\n" + render_transcript(body["messages"]) +
                      "\n\n---\nDraft answer to review:\n\n" + (msg.get("content") or "")}],
    }
    crit = upstream_json("/v1/chat/completions", critic_req)["choices"][0]["message"].get("content") or ""
    m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)\s*/\s*10", crit)
    score = float(m.group(1)) if m else None
    ok = crit.strip().upper().startswith("NO ISSUES") or (score is not None and score >= 9)
    return draft, crit, score, not ok


def revision_body(body, draft_msg, critique):
    msgs = list(body["messages"]) + [
        {"role": "assistant", "content": draft_msg.get("content") or ""},
        {"role": "user", "content": "Review notes on your draft above:\n" + critique +
         "\n\nWrite the final answer for the original request. Fix every real problem in the notes, remove or "
         "clearly mark anything you cannot verify (say you are not sure), and call a tool if one is available and "
         "would settle a fact. Reply with the final answer only; do not mention the review."},
    ]
    return dict(body, messages=msgs)


# ----------------------------------------------------------------------------- logging
def log_completion(cid, req_body, response_msg, verify=None, score=None, memories=None):
    if not LOG:
        return
    req = {k: v for k, v in req_body.items() if k in ("messages", "tools", "tool_choice", "temperature")}
    if memories:
        req["memories_used"] = memories
    db("INSERT OR REPLACE INTO logs (id, ts, updated, request, response, verify, verify_score, feedback, comment) "
       "VALUES (?,?,?,?,?,?,?,COALESCE((SELECT feedback FROM logs WHERE id=?),NULL),"
       "COALESCE((SELECT comment FROM logs WHERE id=?),NULL))",
       (cid, time.time(), time.time(), json.dumps(redact(req), ensure_ascii=False),
        json.dumps(redact(response_msg), ensure_ascii=False), verify, score, cid, cid))


def push_logs_once():
    """Upload rows changed since the last push (and the memory table) to the private HF dataset."""
    if not (HF_TOKEN and FEEDBACK_REPO):
        return "skipped (HF_TOKEN/FEEDBACK_REPO not set)"
    from huggingface_hub import HfApi  # optional dependency
    last = db("SELECT v FROM meta WHERE k='last_push'", fetch=True)
    since = float(last[0][0]) if last else 0.0
    now = time.time()
    rows = db("SELECT id, ts, updated, request, response, verify, verify_score, feedback, comment FROM logs "
              "WHERE updated > ?", (since,), fetch=True)
    api = HfApi(token=HF_TOKEN)
    api.create_repo(FEEDBACK_REPO, repo_type="dataset", private=True, exist_ok=True)
    pushed = 0
    if rows:
        lines = [json.dumps({"id": r[0], "ts": r[1], "updated": r[2], "request": json.loads(r[3]),
                             "response": json.loads(r[4]), "verify": r[5], "verify_score": r[6],
                             "feedback": r[7], "comment": r[8]}, ensure_ascii=False) for r in rows]
        name = "logs/%s-%s.jsonl" % (time.strftime("%Y%m%d-%H%M%S", time.gmtime(now)), uuid.uuid4().hex[:6])
        api.upload_file(path_or_fileobj=("\n".join(lines) + "\n").encode(), path_in_repo=name,
                        repo_id=FEEDBACK_REPO, repo_type="dataset", commit_message="chat logs")
        pushed = len(rows)
    mems = db("SELECT id, ts, text, emb, source FROM memories", fetch=True)
    if mems:
        out = []
        for mid, ts, text, blob, src in mems:
            v = array.array("f")
            v.frombytes(blob)
            out.append(json.dumps({"id": mid, "ts": ts, "text": text, "source": src, "emb": list(v)}))
        api.upload_file(path_or_fileobj=("\n".join(out) + "\n").encode(), path_in_repo="memories.jsonl",
                        repo_id=FEEDBACK_REPO, repo_type="dataset", commit_message="memory snapshot")
    db("INSERT OR REPLACE INTO meta VALUES ('last_push', ?)", (str(now),))
    return "pushed %d log rows, %d memories" % (pushed, len(mems))


def restore_memories():
    """Spaces have no persistent disk: on start, pull the memory snapshot back from the dataset."""
    if not (HF_TOKEN and FEEDBACK_REPO) or db("SELECT COUNT(*) FROM memories", fetch=True)[0][0]:
        return
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(FEEDBACK_REPO, "memories.jsonl", repo_type="dataset", token=HF_TOKEN)
        n = 0
        for line in open(p, encoding="utf-8"):
            if line.strip():
                m = json.loads(line)
                db("INSERT OR IGNORE INTO memories VALUES (?,?,?,?,?)",
                   (m["id"], m["ts"], m["text"], array.array("f", m["emb"]).tobytes(), m.get("source", "restore")))
                n += 1
        print("restored %d memories from %s" % (n, FEEDBACK_REPO), flush=True)
    except Exception as e:
        print("memory restore skipped:", str(e)[:200], flush=True)


def push_loop():
    while True:
        time.sleep(max(60, LOG_PUSH_MINUTES * 60))
        try:
            print("push:", push_logs_once(), flush=True)
        except Exception as e:
            print("push failed:", str(e)[:300], flush=True)


# ----------------------------------------------------------------------------- agent mode: run_code
def _load_run_code_tool():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_tools.json")
    try:
        for t in json.load(open(path)):
            if t["function"]["name"] == "run_code":
                return t
    except Exception:
        pass
    return {"type": "function", "function": {"name": "run_code",
            "description": "Run Python code in a sandbox and return stdout, stderr and the exit code. Use it to test code, check math and verify results before answering.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python source to run."},
                           "timeout": {"type": "integer", "description": "Seconds before the run is stopped (default 20)."}},
                           "required": ["code"]}}}


RUN_CODE_TOOL = _load_run_code_tool()


def format_run(rc, out, err, timeout=None):
    """Same format the model was trained on (kaggle/train_v2.py)."""
    out, err = (out or "")[-4000:], (err or "")[-4000:]
    head = "exit_code: timeout after %ss" % timeout if rc is None else "exit_code: %d" % rc
    return "%s\nstdout:\n%s\nstderr:\n%s" % (head, out.rstrip("\n"), err.rstrip("\n"))


def run_code_sandbox(code, timeout=None):
    try:
        t = int(timeout or AGENT_CODE_TIMEOUT)
    except (TypeError, ValueError):
        t = AGENT_CODE_TIMEOUT
    t = max(1, min(t, AGENT_CODE_TIMEOUT))
    mem = AGENT_MEM_MB * 1024 * 1024

    def limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (t + 1, t + 1))
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="dark-run-") as d:
        with open(os.path.join(d, "main.py"), "w") as f:
            f.write(code or "")
        p = subprocess.Popen([sys.executable, "-I", "main.py"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             stdin=subprocess.DEVNULL, text=True, start_new_session=True, preexec_fn=limits,
                             env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": d, "PYTHONDONTWRITEBYTECODE": "1"})
        try:
            out, err = p.communicate(timeout=t)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()
            out, err = p.communicate()
            return format_run(None, out, (err or "").replace(d + "/", ""), t)
        return format_run(p.returncode, out, (err or "").replace(d + "/", ""))


def _args(tc):
    a = (tc.get("function") or {}).get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            a = {"code": a}
    return a if isinstance(a, dict) else {}


# ----------------------------------------------------------------------------- HTTP handler
def sse_from_message(cid, model, msg):
    """Turn a finished (non-stream) message into OpenAI streaming chunks."""
    base = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model}
    delta = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(msg["tool_calls"])]
    finish = "tool_calls" if msg.get("tool_calls") else "stop"
    yield dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
    yield dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "dark-proxy/1.0"

    def log_message(self, fmt, *args):
        if not self.path.startswith("/health"):
            print("%s %s" % (self.address_string(), fmt % args), flush=True)

    # --- helpers
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Dark-Verify, X-Dark-Memory, X-Dark-Log, X-Dark-Agent")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _json(self, code, obj, extra=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code, msg, typ="invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

    def _auth(self):
        if not API_KEYS:
            return True
        h = self.headers.get("Authorization", "")
        tok = h[7:].strip() if h.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        if tok in API_KEYS:
            return True
        self._err(401, "Invalid API key", "authentication_error")
        return False

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _start_stream(self, extra=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self._cors()
        self.end_headers()

    def _chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def _end_stream(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _hdr_flag(self, name, default):
        v = self.headers.get(name)
        return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")

    # --- routes
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = urlparse(self.path)
        if p.path in ("/", "/health"):
            try:
                c, r = upstream("GET", "/health")
                ok = r.status == 200
                r.read()
                c.close()
            except Exception:
                ok = False
            return self._json(200 if ok else 503, {"status": "ok" if ok else "loading", "model": MODEL_NAME,
                                                   "verify_default": VERIFY_DEFAULT, "memory": MEMORY, "logging": LOG})
        if not self._auth():
            return
        if p.path == "/v1/memory":
            if not MEMORY:
                return self._err(400, "memory is off (MEMORY=1 to enable)")
            q = (parse_qs(p.query).get("q") or [""])[0]
            if q:
                return self._json(200, {"data": memory_search(q, k=10, min_sim=0.0)})
            rows = db("SELECT id, ts, text, source FROM memories ORDER BY ts DESC LIMIT 200", fetch=True)
            return self._json(200, {"data": [{"id": a, "ts": b, "text": c, "source": d} for a, b, c, d in rows]})
        return self._passthrough("GET")

    def do_DELETE(self):
        if not self._auth():
            return
        p = urlparse(self.path)
        if p.path.startswith("/v1/memory/"):
            db("DELETE FROM memories WHERE id=?", (p.path.rsplit("/", 1)[-1],))
            return self._json(200, {"deleted": True})
        return self._err(404, "not found")

    def do_POST(self):
        if not self._auth():
            return
        p = urlparse(self.path).path
        try:
            body = self._body()
        except Exception:
            return self._err(400, "body must be JSON")
        try:
            if p == "/v1/chat/completions":
                return self._chat(body)
            if p == "/v1/feedback":
                return self._feedback(body)
            if p == "/v1/memory":
                if not MEMORY:
                    return self._err(400, "memory is off (MEMORY=1 to enable)")
                text = (body.get("text") or "").strip()
                if not text:
                    return self._err(400, "text is required")
                return self._json(200, {"id": memory_add(redact(text), "manual")})
            if p == "/admin/push" and LOG:
                return self._json(200, {"result": push_logs_once()})
            return self._passthrough("POST", body)
        except (ConnectionError, OSError, RuntimeError) as e:
            return self._err(502, "upstream error: %s" % str(e)[:300], "upstream_error")

    def _feedback(self, body):
        cid, rating = body.get("id"), str(body.get("rating", "")).lower()
        if not cid or rating not in ("up", "down", "1", "-1", "+1"):
            return self._err(400, 'need {"id": "<completion id>", "rating": "up" | "down"}')
        val = 1 if rating in ("up", "1", "+1") else -1
        row = db("SELECT request, response FROM logs WHERE id=?", (cid,), fetch=True)
        if not row:
            return self._err(404, "unknown completion id (logging is %s)" % ("on" if LOG else "off"))
        db("UPDATE logs SET feedback=?, comment=?, updated=? WHERE id=?",
           (val, redact(str(body.get("comment") or ""))[:2000], time.time(), cid))
        mem_id = None
        if val > 0 and MEMORY:
            req, resp = json.loads(row[0][0]), json.loads(row[0][1])
            q, a = last_user_text(req.get("messages", [])), (resp.get("content") or "")
            if q and a and not resp.get("tool_calls"):
                try:
                    mem_id = memory_add("Q: %s\nA: %s" % (q[:600], a[:1600]), "feedback")
                except Exception as e:
                    print("memory add failed:", e, flush=True)
        return self._json(200, {"ok": True, "memory_id": mem_id})

    def _chat(self, body):
        verify = bool(body.pop("verify", False)) or self._hdr_flag("X-Dark-Verify", VERIFY_DEFAULT)
        use_mem = MEMORY and self._hdr_flag("X-Dark-Memory", True)
        do_log = LOG and self._hdr_flag("X-Dark-Log", True)
        stream = bool(body.get("stream"))
        body.setdefault("model", MODEL_NAME)
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            return self._err(400, "messages is required")
        orig = json.loads(json.dumps(body))  # what the client sent (logged)
        mems = []
        if use_mem:
            try:
                mems = inject_memories(body)
            except Exception as e:
                print("memory lookup failed:", str(e)[:200], flush=True)

        if AGENT_RUN_CODE and self._hdr_flag("X-Dark-Agent", False):
            return self._agent(body, orig if do_log else None, mems)
        if not verify:
            return self._forward_chat(body, orig if do_log else None, mems)

        draft, critique, score, revise = verify_pass(body)
        hdr = {"X-Dark-Verify": "revised" if revise else "draft-ok"}
        if score is not None:
            hdr["X-Dark-Verify-Score"] = str(score)
        if not revise:
            msg = draft["choices"][0]["message"]
            cid = draft.get("id") or "chatcmpl-" + uuid.uuid4().hex
            if do_log:
                log_completion(cid, orig, msg, "draft-ok", score, mems)
            if not stream:
                draft["model"] = body["model"]
                return self._json(200, draft, hdr)
            self._start_stream(hdr)
            for ch in sse_from_message(cid, body["model"], msg):
                self._chunk(b"data: " + json.dumps(ch).encode() + b"\n\n")
            self._chunk(b"data: [DONE]\n\n")
            return self._end_stream()
        final_body = revision_body(body, draft["choices"][0]["message"], critique)
        return self._forward_chat(final_body, orig if do_log else None, mems, verify_info=("revised", score), extra=hdr)

    def _agent(self, body, log_req, mems):
        """Agent mode: let the model call run_code, run it here, feed the result back, repeat."""
        stream = bool(body.pop("stream", False))
        body.pop("stream_options", None)
        tools = list(body.get("tools") or [])
        if not any((t.get("function") or {}).get("name") == "run_code" for t in tools):
            tools.append(RUN_CODE_TOOL)
        body["tools"] = tools
        msgs, steps, ran = list(body["messages"]), 0, []
        while True:
            resp = upstream_json("/v1/chat/completions", dict(body, messages=msgs, stream=False))
            msg = resp["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            mine = [c for c in calls if (c.get("function") or {}).get("name") == "run_code"]
            if not calls or len(mine) != len(calls) or steps >= AGENT_MAX_STEPS:
                break   # final answer, or a tool the client must run
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                a = _args(c)
                out = run_code_sandbox(a.get("code", ""), a.get("timeout"))
                msgs.append({"role": "tool", "tool_call_id": c.get("id") or "", "content": out})
                ran.append({"code": a.get("code", "")[:4000], "output": out[:4000]})
            steps += 1
        resp["model"] = body["model"]
        resp["dark_agent_steps"] = ran
        cid = resp.get("id") or "chatcmpl-" + uuid.uuid4().hex
        hdr = {"X-Dark-Agent-Steps": str(steps)}
        if log_req is not None:
            log_completion(cid, log_req, msg, memories=mems)
        if not stream:
            return self._json(200, resp, hdr)
        self._start_stream(hdr)
        for ch in sse_from_message(cid, body["model"], msg):
            self._chunk(b"data: " + json.dumps(ch).encode() + b"\n\n")
        self._chunk(b"data: [DONE]\n\n")
        return self._end_stream()

    def _forward_chat(self, body, log_req, mems, verify_info=(None, None), extra=None):
        stream = bool(body.get("stream"))
        c, r = upstream("POST", "/v1/chat/completions", body)
        try:
            if not stream or r.status != 200:
                data = r.read()
                if r.status == 200 and log_req is not None:
                    try:
                        j = json.loads(data)
                        log_completion(j.get("id") or "chatcmpl-" + uuid.uuid4().hex, log_req,
                                       j["choices"][0]["message"], verify_info[0], verify_info[1], mems)
                    except Exception as e:
                        print("log failed:", e, flush=True)
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self._cors()
                self.end_headers()
                self.wfile.write(data)
                return
            self._start_stream(extra)
            cid, text, calls = None, [], {}
            for line in r:  # SSE lines
                self._chunk(line)
                if log_req is not None and line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    try:
                        ch = json.loads(line[6:])
                        cid = cid or ch.get("id")
                        d = (ch.get("choices") or [{}])[0].get("delta") or {}
                        if d.get("content"):
                            text.append(d["content"])
                        for tc in d.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"type": "function", "function": {"name": "", "arguments": ""}})
                            f = tc.get("function") or {}
                            slot["function"]["name"] += f.get("name") or ""
                            slot["function"]["arguments"] += f.get("arguments") or ""
                    except Exception:
                        pass
            self._end_stream()
            if log_req is not None:
                msg = {"role": "assistant", "content": "".join(text)}
                if calls:
                    msg["tool_calls"] = [calls[k] for k in sorted(calls)]
                log_completion(cid or "chatcmpl-" + uuid.uuid4().hex, log_req, msg, verify_info[0], verify_info[1], mems)
        finally:
            c.close()

    def _passthrough(self, method, body=None):
        c, r = upstream(method, self.path, body)
        try:
            data = r.read()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)
        finally:
            c.close()


def main():
    if MEMORY:
        restore_memories()
    if LOG and HF_TOKEN and FEEDBACK_REPO:
        threading.Thread(target=push_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print("dark proxy on :%d -> %s | verify_default=%s memory=%s logging=%s auth=%s" % (
        PORT, UPSTREAM, VERIFY_DEFAULT, MEMORY, LOG, "on" if API_KEYS else "OFF"), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
