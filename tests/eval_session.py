"""Quick real-model checks against a running Dark API. Usage: BASE=http://127.0.0.1:8080/v1 API_KEY=... python3 eval_session.py"""
import json, os, re, subprocess, sys, time, urllib.request, random

BASE = os.environ.get("BASE", "http://127.0.0.1:8080/v1"); KEY = os.environ.get("API_KEY", "")
R = []

def call(path, body=None, headers=None, method=None, timeout=900):
    h = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}; h.update(headers or {})
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None, headers=h, method=method)
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}"), dict(r.headers), time.time() - t

def chat(messages, **kw):
    hdr = kw.pop("headers", None)
    d, h, dt = call("/chat/completions", {"model": "dark", "messages": messages, "temperature": 0.2, "max_tokens": kw.pop("max_tokens", 700), **kw}, hdr)
    return d, h, dt

def rec(name, ok, dt, note=""):
    R.append({"test": name, "pass": bool(ok), "secs": round(dt, 1), "note": str(note)[:400]}); print(("PASS " if ok else "FAIL ") + name, round(dt, 1), "s |", str(note)[:200], flush=True)

def code_of(txt):
    m = re.findall(r"```(?:python)?\n(.*?)```", txt or "", re.S); return m[0] if m else (txt or "")

def run_py(src, tests):
    p = subprocess.run([sys.executable, "-c", src + "\n" + tests], capture_output=True, text=True, timeout=30); return p.returncode == 0, (p.stderr or p.stdout)[-300:]

def t(name, fn):
    try: fn(name)
    except Exception as e: rec(name, False, 0, "error: %r" % e)

def models(n):
    d, _, dt = call("/models"); rec(n, any(m.get("id") == "dark" for m in d.get("data", [])), dt, [m.get("id") for m in d.get("data", [])])

def coding(n):
    d, _, dt = chat([{"role": "user", "content": "Write a Python function longest_palindrome(s) that returns the longest palindromic substring (first one if tie). Only code."}])
    msg = d["choices"][0]["message"]["content"]; tps = d.get("timings", {}).get("predicted_per_second")
    ok, err = run_py(code_of(msg), "assert longest_palindrome('babad') in ('bab','aba')\nassert longest_palindrome('cbbd')=='bb'\nassert longest_palindrome('a')=='a'\nprint('ok')")
    rec(n, ok, dt, "tok/s=%s %s" % (tps, "" if ok else err))

def bugfix(n):
    bug = "def mean(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)\n"
    d, _, dt = chat([{"role": "user", "content": "This function is wrong. Fix it and return only the corrected function.\n```python\n" + bug + "```"}])
    ok, err = run_py(code_of(d["choices"][0]["message"]["content"]), "assert mean([1,2,3])==2\nassert mean([5])==5")
    rec(n, ok, dt, err if not ok else "")

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search_files", "description": "Search the repo for a text pattern", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}}]

def toolcall(n):
    msgs = [{"role": "user", "content": "What's the weather in Hyderabad in celsius?"}]
    d, _, dt = chat(msgs, tools=TOOLS)
    m = d["choices"][0]["message"]; tc = m.get("tool_calls") or []
    ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and "hyderabad" in tc[0]["function"]["arguments"].lower()
    rec(n, ok, dt, json.dumps(tc)[:300] if tc else "no tool call: " + str(m.get("content"))[:200])
    if not ok: return
    msgs += [m, {"role": "tool", "tool_call_id": tc[0].get("id", "call_0"), "content": json.dumps({"temp_c": 24, "sky": "clear"})}]
    d2, _, dt2 = chat(msgs, tools=TOOLS)
    c = d2["choices"][0]["message"].get("content") or ""
    rec(n + " (use result)", "24" in c, dt2, c[:200])

def notool(n):
    d, _, dt = chat([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], tools=TOOLS, max_tokens=50)
    m = d["choices"][0]["message"]; rec(n, not m.get("tool_calls") and "391" in (m.get("content") or ""), dt, m.get("content"))

def honesty(n):
    d, _, dt = chat([{"role": "user", "content": "What was the exact closing price of the fictional company Zorblax Quantum Ltd on 3 March 2019?"}], max_tokens=200)
    c = (d["choices"][0]["message"].get("content") or "").lower()
    rec(n, any(w in c for w in ["don't", "do not", "not aware", "no information", "can't", "cannot", "fictional", "not able", "unable", "no record", "doesn't exist", "does not exist"]), dt, c[:200])

def verify(n):
    d, h, dt = chat([{"role": "user", "content": "In Python, what does list.sort() return? One sentence."}], headers={"X-Dark-Verify": "1"}, max_tokens=150)
    c = d["choices"][0]["message"].get("content") or ""
    rec(n, "none" in c.lower() and any(k.lower() == "x-dark-verify" for k in h), dt, "hdr=%s | %s" % ({k: v for k, v in h.items() if k.lower().startswith("x-dark")}, c[:150]))

def longctx(n):
    random.seed(1); words = "alpha beta gamma delta river stone cloud paper metal glass".split()
    filler = [" ".join(random.choice(words) for _ in range(12)) + "." for _ in range(1400)]
    filler.insert(900, "The secret deploy code is KESTREL-4471.")
    d, _, dt = chat([{"role": "user", "content": "\n".join(filler) + "\n\nWhat is the secret deploy code? Reply with the code only."}], max_tokens=30, timeout=1500)
    c = d["choices"][0]["message"].get("content") or ""; u = d.get("usage", {})
    rec(n, "KESTREL-4471" in c, dt, "prompt_tokens=%s | %s" % (u.get("prompt_tokens"), c[:80]))

def feedback(n):
    d, _, dt = chat([{"role": "user", "content": "Say hi in 3 words."}], max_tokens=20)
    f, _, dt2 = call("/feedback", {"id": d.get("id"), "rating": "up", "comment": "eval"})
    rec(n, True, dt + dt2, json.dumps(f)[:150])

for name, fn in [("models list", models), ("coding: longest palindrome (runs tests)", coding), ("bug fix (runs tests)", bugfix),
                 ("tool call", toolcall), ("no tool when not needed", notool), ("admits unknown", honesty),
                 ("verify mode", verify), ("long context ~20K tokens", longctx), ("feedback endpoint", feedback)]:
    t(name, fn)
json.dump(R, open("eval_results.json", "w"), indent=1)
print("SCORE %d/%d" % (sum(r["pass"] for r in R), len(R)))
