#!/usr/bin/env python3
"""
Dark Model - LoRA fine-tune of Qwen3-4B-Instruct-2507 with Unsloth on one Kaggle T4.

Phases (all in one Kaggle run):
  1. build the training mix from open, permissively licensed datasets (streamed, capped)
  2. LoRA SFT with Unsloth (4-bit base, fp16 on T4), hard time budget
  3. merge LoRA -> 16-bit weights, convert to GGUF, quantize to Q4_K_M with llama.cpp
  4. upload LoRA adapter, merged weights and GGUF to the Hugging Face repo in HF_REPO

Secrets (Kaggle: Add-ons -> Secrets, attach to this notebook): HF_TOKEN, HF_REPO.

Local test (no GPU):  DRY_RUN=1 TOKENIZER_PATH=<dir> python kaggle/train.py
  -> only builds a tiny sample of the mix, applies the chat template, prints token stats.
"""
import ast
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

# Filled in by kaggle/build_kernel.py (Kaggle script kernels upload one file only).
EMBEDDED_FILES = {}  # @@EMBED@@

# run_config.json is written by kaggle/build_kernel.py (Kaggle kernels can't take env vars from the CLI).
for _k, _v in json.loads(EMBEDDED_FILES.get("run_config.json", "{}")).items():
    os.environ.setdefault(_k.upper(), str(_v))

# ----------------------------------------------------------------------------- config
def env(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return type(default)(v) if not isinstance(default, bool) else v.lower() in ("1", "true", "yes", "on")

DRY_RUN = env("DRY_RUN", False)
BASE_MODEL = env("BASE_MODEL", "unsloth/Qwen3-4B-Instruct-2507")
MAX_SEQ_LEN = env("MAX_SEQ_LEN", 4096)          # T4 16 GB: 4096 is the safe default; 8192 is untested
TRAIN_HOURS = env("TRAIN_HOURS", 7.5)           # hard stop for the training loop (Kaggle session = 12 h)
EST_TOKENS_PER_SEC = env("EST_TOKENS_PER_SEC", 900.0)  # conservative T4 guess for 4B QLoRA; used to size max_steps
LORA_R = env("LORA_R", 32)
LR = env("LR", 1e-4)
BATCH = env("BATCH", 2)
GRAD_ACC = env("GRAD_ACC", 8)
SEED = env("SEED", 3407)
SAMPLE_SCALE = env("SAMPLE_SCALE", 1.0)         # multiply every cap (e.g. 0.5 for a quicker run)
DRY_N = env("DRY_N", 8)                         # rows per source in DRY_RUN
WORK = env("WORK_DIR", "/tmp/dark")  # outside /kaggle/working (20 GB output cap); free space is logged
LLAMA_CPP_TAG = env("LLAMA_CPP_TAG", "b13171")
GGUF_QUANT = env("GGUF_QUANT", "Q4_K_M")
TOKENIZER_PATH = env("TOKENIZER_PATH", "")      # local tokenizer dir for DRY_RUN
MODE = env("MODE", "full")                      # full = first training; grow = feedback + replay on top of last adapter
FEEDBACK_REPEAT = env("FEEDBACK_REPEAT", 2)     # grow mode: each good-rated chat is seen this many times

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

def read_repo_file(rel):
    if rel in EMBEDDED_FILES:
        return EMBEDDED_FILES[rel]
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
        return f.read()

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ----------------------------------------------------------------------------- data mix
# name, HF id, config, split, cap, group, license (checked on each dataset's HF page, Dec 2026)
SOURCES = [
    # agent / tool use + real-world coding agents (SWE-smith: multi-file repo debugging)
    ("swe_smith",      "SWE-bench/SWE-smith-trajectories",          None,                 "tool",  1200, "agent", "MIT"),
    ("toucan",         "Agent-Ark/Toucan-1.5M",                     "SFT",                "train", 2000, "agent", "Apache-2.0"),
    ("toolace",        "Team-ACE/ToolACE",                          None,                 "train", 1500, "agent", "Apache-2.0"),
    ("hermes_fc",      "NousResearch/hermes-function-calling-v1",   "func_calling",       "train", 1200, "agent", "Apache-2.0"),
    ("hermes_glaive",  "NousResearch/hermes-function-calling-v1",   "glaive_func_calling","train", 1000, "agent", "Apache-2.0"),
    ("when2call",      "nvidia/When2Call",                          "train_sft",          "train", 1200, "agent", "CC-BY-4.0"),
    # advanced code (multi-turn debugging with execution feedback, tested solutions)
    ("code_feedback",  "m-a-p/Code-Feedback",                       None,                 "train", 2800, "code",  "Apache-2.0"),
    ("opencodeinstruct","nvidia/OpenCodeInstruct",                  None,                 "train", 2500, "code",  "CC-BY-4.0"),
    ("magicoder_oss",  "ise-uiuc/Magicoder-OSS-Instruct-75K",       None,                 "train", 1300, "code",  "MIT"),
    ("self_oss",       "bigcode/self-oss-instruct-sc2-exec-filter-50k", None,             "train", 1000, "code",  "ODC-BY"),
    ("codefeedback_f", "m-a-p/CodeFeedback-Filtered-Instruction",   None,                 "train", 1000, "code",  "Apache-2.0"),
    # think-then-check reasoning (short <think> traces with self-verification)
    ("openthoughts",   "open-thoughts/OpenThoughts-114k",           "default",            "train", 1000, "reason","Apache-2.0"),
    # general chat (small share)
    ("smoltalk",       "HuggingFaceTB/smoltalk",                    "smol-magpie-ultra",  "train", 1200, "chat",  "Apache-2.0"),
]
CORE_REPEAT = 3  # data/dark_core.jsonl (identity, "I'm not sure", tool-instead-of-guess) repeated 3x

def _json(x):
    if isinstance(x, (list, dict)):
        return x
    if x is None:
        return None
    try:
        return json.loads(x)
    except Exception:
        return ast.literal_eval(x)

_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]")
def clean_name(n):
    return _NAME_RE.sub("_", str(n).strip())[:64] or "tool"

def fix_schema(p):
    """Turn loose schemas ("dict", "str", "int") into JSON-schema types."""
    m = {"dict": "object", "str": "string", "int": "integer", "float": "number", "bool": "boolean",
         "list": "array", "tuple": "array", "any": "string"}
    if isinstance(p, dict):
        out = {}
        for k, v in p.items():
            if k == "type" and isinstance(v, str):
                base = v.split(",")[0].strip().lower()
                base = re.sub(r"\[.*\]", "", base)
                out[k] = m.get(base, base)
            else:
                out[k] = fix_schema(v)
        return out
    if isinstance(p, list):
        return [fix_schema(x) for x in p]
    return p

def as_tool(t):
    t = _json(t)
    if "function" in t:
        t = t["function"]
    params = fix_schema(t.get("parameters") or {"type": "object", "properties": {}})
    if isinstance(params, dict) and params.get("type") != "object":
        params["type"] = "object"
    return {"type": "function", "function": {"name": clean_name(t.get("name")),
            "description": str(t.get("description") or "")[:1500], "parameters": params}}

def call(name, args):
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return {"type": "function", "function": {"name": clean_name(name), "arguments": args}}

TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TR_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)

def conv_hermes(row):
    msgs, tools = [], []
    for t in row["conversations"]:
        role, val = t["from"], t["value"]
        if role == "system":
            blocks = [b for b in re.findall(r"<tools>\s*(.*?)\s*</tools>", val, re.S) if b.strip()]
            if blocks:
                raw = max(blocks, key=len).strip()
                try:
                    parsed = _json(raw)
                except Exception:   # several objects one after another, not a list
                    parsed, dec, i = [], json.JSONDecoder(), 0
                    while i < len(raw):
                        o, j = dec.raw_decode(raw, i)
                        parsed.append(o)
                        i = j
                        while i < len(raw) and raw[i] in " \n\r\t,":
                            i += 1
                tools = [as_tool(x) for x in (parsed if isinstance(parsed, list) else [parsed])]
        elif role == "human":
            msgs.append({"role": "user", "content": val})
        elif role == "gpt":
            calls = []
            for c in TC_RE.findall(val):
                c = _json(c)
                calls.append(call(c["name"], c.get("arguments", {})))
            text = TC_RE.sub("", val).strip()
            m = {"role": "assistant", "content": text}
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
        elif role == "tool":
            parts = TR_RE.findall(val) or [val]
            for p in parts:
                msgs.append({"role": "tool", "content": p.strip()})
    return {"messages": msgs, "tools": tools}

def _split_calls(s):
    """'[A(x=1), B c(y="2")]' -> [('A', 'x=1'), ('B c', 'y="2"')]"""
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    s, out, i = s[1:-1], [], 0
    while i < len(s):
        j = s.find("(", i)
        if j < 0:
            break
        name = s[i:j].strip().lstrip(",").strip()
        depth, k, q = 0, j, None
        while k < len(s):
            ch = s[k]
            if q:
                if ch == "\\":
                    k += 1
                elif ch == q:
                    q = None
            elif ch in "\"'":
                q = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        out.append((name, s[j + 1:k]))
        i = k + 1
    return out or None

def _parse_kwargs(argstr):
    tree = ast.parse("f(%s)" % argstr, mode="eval")
    res = {}
    for kw in tree.body.keywords:
        try:
            res[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            src = ast.unparse(kw.value)
            res[kw.arg] = {"true": True, "false": False, "null": None}.get(src, src)
    return res

def conv_toolace(row):
    sysmsg = row["system"]
    k = sysmsg.find("[", sysmsg.find("functions in JSON format"))
    raw, _ = json.JSONDecoder().raw_decode(sysmsg[k:])
    tools = [as_tool(t) for t in raw]
    msgs = []
    for t in row["conversations"]:
        role, val = t["from"], t["value"]
        if role == "user":
            msgs.append({"role": "user", "content": val})
        elif role == "assistant":
            calls = _split_calls(val)
            if calls:
                msgs.append({"role": "assistant", "content": "",
                             "tool_calls": [call(n, _parse_kwargs(a)) for n, a in calls]})
            else:
                msgs.append({"role": "assistant", "content": val})
        elif role == "tool":
            try:
                res = json.loads(val)
                for r in (res if isinstance(res, list) else [res]):
                    msgs.append({"role": "tool", "content": json.dumps(r.get("results", r), ensure_ascii=False)})
            except Exception:
                msgs.append({"role": "tool", "content": val})
    return {"messages": msgs, "tools": tools}

W2C_RE = re.compile(r"<TOOLCALL>\s*(.*?)\s*</TOOLCALL>", re.S)
def conv_when2call(row):
    tools = [as_tool(t) for t in (row.get("tools") or [])]
    msgs = []
    for m in row["messages"]:
        if m["role"] == "assistant" and W2C_RE.search(m["content"] or ""):
            calls = _json(W2C_RE.search(m["content"]).group(1))
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [call(c["name"], c.get("arguments", {})) for c in calls]})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    return {"messages": msgs, "tools": tools}

def conv_toucan(row):
    tools = [as_tool(t) for t in _json(row["tools"])]
    msgs = []
    for m in _json(row["messages"]):
        role, content = m.get("role"), m.get("content") or ""
        if role in ("system", "user"):
            msgs.append({"role": role, "content": content})
        elif role == "assistant":
            msgs.append({"role": "assistant", "content": content})
        elif role == "tool_call":
            c = _json(content)
            tc = call(c["name"], c.get("arguments", {}))
            if msgs and msgs[-1]["role"] == "assistant":
                msgs[-1].setdefault("tool_calls", []).append(tc)
            else:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
        elif role == "tool_response":
            msgs.append({"role": "tool", "content": content if isinstance(content, str) else json.dumps(content)})
    return {"messages": msgs, "tools": tools}

SWE_TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a bash command in the repository sandbox and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to run."}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "str_replace_editor", "description": "View, create and edit files. Commands: view, create, str_replace, insert, undo_edit.",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
         "path": {"type": "string", "description": "Absolute path to a file or directory."},
         "file_text": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"},
         "insert_line": {"type": "integer"}, "view_range": {"type": "array", "items": {"type": "integer"}}},
         "required": ["command", "path"]}}},
    {"type": "function", "function": {"name": "submit", "description": "Submit the final changes when the task is done.",
     "parameters": {"type": "object", "properties": {}}}},
]

def _text(c):
    c = _json(c) if isinstance(c, str) and c[:2] in ("[{", "[ ") else c
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""

FN_RE = re.compile(r"<function=([\w\-]+)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([\w\-]+)>(.*?)</parameter>", re.S)

def conv_swe(row):
    """SWE-smith rows come in two shapes: OpenAI-style tool_calls, or XML-style
    <function=name><parameter=k>v</parameter></function> inside the text with
    'OBSERVATION:' user turns. Both become native tool calls + tool results."""
    if str(row.get("resolved")).lower() not in ("true", "1"):
        return None
    msgs, pending_xml = [], False
    for m in _json(row["messages"]):
        role = m.get("role")
        if role == "system":
            msgs.append({"role": "system", "content": "You are a helpful assistant that can interact with a computer to solve tasks."})
        elif role == "user":
            txt = _text(m.get("content"))
            if pending_xml and txt.startswith("OBSERVATION:"):
                msgs.append({"role": "tool", "content": txt[len("OBSERVATION:"):].strip()})
            else:
                msgs.append({"role": "user", "content": txt})
            pending_xml = False
        elif role == "assistant":
            txt = _text(m.get("content"))
            out = {"role": "assistant", "content": FN_RE.sub("", txt).strip()}
            calls = []
            tcs = _json(m.get("tool_calls")) if m.get("tool_calls") else []
            for t in tcs:
                calls.append(call(t["function"]["name"], t["function"].get("arguments", {})))
            for fname, body in FN_RE.findall(txt):
                args = {k: v.strip("\n") for k, v in PARAM_RE.findall(body)}
                if "insert_line" in args:
                    try:
                        args["insert_line"] = int(args["insert_line"])
                    except ValueError:
                        pass
                calls.append(call(fname, args))
                pending_xml = True
            if calls:
                out["tool_calls"] = calls
            msgs.append(out)
        elif role == "tool":
            txt = _text(m.get("content"))
            msgs.append({"role": "tool", "content": txt[len("OBSERVATION:"):].strip() if txt.startswith("OBSERVATION:") else txt})
    return {"messages": msgs, "tools": SWE_TOOLS, "truncate_ok": True}

def conv_pair(q, a):
    return lambda r: {"messages": [{"role": "user", "content": r[q]}, {"role": "assistant", "content": r[a]}]}

def conv_messages(r):
    return {"messages": [{"role": m["role"], "content": m["content"]} for m in _json(r["messages"])]}

def conv_oci(r):
    try:
        if float(r.get("average_test_score") or 0) < 0.9:
            return None
    except Exception:
        return None
    return {"messages": [{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}]}

def conv_smoltalk(r):
    if str(r.get("quality", "")).lower() not in ("good", "excellent"):
        return None
    return conv_messages(r)

def conv_openthoughts(r):
    conv = r["conversations"]
    user = next(t["value"] for t in conv if t["from"] == "user")
    ans = next(t["value"] for t in conv if t["from"] == "assistant")
    th = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", ans, re.S)
    so = re.search(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", ans, re.S)
    if not (th and so):
        return None
    thought, sol = th.group(1).strip(), so.group(1).strip()
    if len(thought) > 9000:  # keep short traces only (~2.5k tokens); long ones blow the T4 budget
        return None
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": "<think>\n%s\n</think>\n\n%s" % (thought, sol)}]}

CONVERTERS = {
    "swe_smith": conv_swe, "toucan": conv_toucan, "toolace": conv_toolace,
    "hermes_fc": conv_hermes, "hermes_glaive": conv_hermes, "when2call": conv_when2call,
    "code_feedback": conv_messages, "opencodeinstruct": conv_oci,
    "magicoder_oss": conv_pair("problem", "solution"), "self_oss": conv_pair("instruction", "response"),
    "codefeedback_f": conv_pair("query", "answer"), "openthoughts": conv_openthoughts,
    "smoltalk": conv_smoltalk,
}

def valid(ex):
    m = ex.get("messages") or []
    if not m or not any(x["role"] == "assistant" for x in m):
        return False
    if m[-1]["role"] != "assistant":
        return False
    for x in m:
        if x["role"] not in ("system", "user", "assistant", "tool"):
            return False
        if not isinstance(x.get("content", ""), str):
            return False
    return True

def render(tok, ex, template):
    kw = {"tools": ex["tools"]} if ex.get("tools") else {}
    return tok.apply_chat_template(ex["messages"], tokenize=False, chat_template=template, **kw)

def fit(tok, ex, template, max_len):
    """Return (text, n_tokens) or None. Long agent trajectories are cut after the last assistant
    turn that still fits, so the model still learns the first steps of the trajectory."""
    text = render(tok, ex, template)
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    if n <= max_len:
        return text, n
    if not ex.get("truncate_ok"):
        return None
    msgs = ex["messages"]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    lo, hi, best = 0, len(idx) - 1, None
    while lo <= hi:  # binary search on the number of turns kept
        mid = (lo + hi) // 2
        cut = dict(ex, messages=msgs[: idx[mid] + 1])
        t = render(tok, cut, template)
        k = len(tok(t, add_special_tokens=False)["input_ids"])
        if k <= max_len:
            best, lo = (t, k), mid + 1
        else:
            hi = mid - 1
    if best and best[1] > 600:   # keep only cuts with real work in them
        return best
    return None

def load_rows(hf_id, config, split, n):
    from datasets import load_dataset
    ds = load_dataset(hf_id, config, split=split, streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=min(10000, max(100, n * 4)))
    return ds

def build_mix(tok, template):
    rng = random.Random(SEED)
    rows, stats = [], {}
    only = [x for x in os.environ.get("ONLY_SOURCES", "").split(",") if x]
    for name, hf_id, cfg, split, cap, group, lic in SOURCES:
        if only and name not in only:
            continue
        want = DRY_N if DRY_RUN else max(1, int(cap * SAMPLE_SCALE))
        conv, got, seen, fails, toks = CONVERTERS[name], 0, 0, 0, 0
        t0 = time.time()
        try:
            for r in load_rows(hf_id, cfg, split, want):
                seen += 1
                if seen > want * 6 + 50:
                    break
                try:
                    ex = conv(r)
                    if not ex or not valid(ex):
                        fails += 1
                        continue
                    f = fit(tok, ex, template, MAX_SEQ_LEN)
                except Exception:
                    fails += 1
                    continue
                if not f:
                    fails += 1
                    continue
                rows.append({"text": f[0], "source": name, "n_tokens": f[1]})
                toks += f[1]
                got += 1
                if got >= want:
                    break
        except Exception as e:
            log("!! source %s failed: %s" % (name, str(e)[:300]))
        stats[name] = {"kept": got, "seen": seen, "rejected": fails, "tokens": toks, "group": group,
                       "license": lic, "avg_tokens": round(toks / got) if got else 0, "secs": round(time.time() - t0)}
        log("source %-16s kept %5d / seen %5d  avg_tokens %5d  (%s)" % (name, got, seen, stats[name]["avg_tokens"], lic))
    core = [json.loads(l) for l in read_repo_file("data/dark_core.jsonl").splitlines() if l.strip()]
    nk = 0
    for _ in range(CORE_REPEAT):
        for ex in core:
            f = fit(tok, ex, template, MAX_SEQ_LEN)
            if f:
                rows.append({"text": f[0], "source": "dark_core", "n_tokens": f[1]})
                nk += 1
    if MODE == "grow" and ("data/feedback.jsonl" in EMBEDDED_FILES or os.path.exists(os.path.join(REPO_ROOT, "data/feedback.jsonl"))):
        fb = [json.loads(l) for l in read_repo_file("data/feedback.jsonl").splitlines() if l.strip()]
        nf = 0
        for _ in range(FEEDBACK_REPEAT):
            for ex in fb:
                try:
                    if not valid(ex):
                        continue
                    f = fit(tok, dict(ex, truncate_ok=True), template, MAX_SEQ_LEN)
                except Exception:
                    continue
                if f:
                    rows.append({"text": f[0], "source": "feedback", "n_tokens": f[1]})
                    nf += 1
        stats["feedback"] = {"kept": nf, "unique": len(fb), "group": "user feedback (thumbs up)", "license": "user's own chats"}
        log("feedback rows: %d (from %d good-rated chats)" % (nf, len(fb)))
    stats["dark_core"] = {"kept": nk, "group": "identity/abstain", "license": "Apache-2.0 (this repo)",
                          "tokens": sum(r["n_tokens"] for r in rows if r["source"] == "dark_core")}
    rng.shuffle(rows)
    return rows, stats

# ----------------------------------------------------------------------------- secrets
def secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None

def sh(cmd, **kw):
    log("$ " + cmd)
    subprocess.run(cmd, shell=True, check=True, **kw)

# ----------------------------------------------------------------------------- main
def main():
    template = read_repo_file("templates/chat_template.jinja")
    os.makedirs(WORK, exist_ok=True)

    if DRY_RUN:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH or "Qwen/Qwen3-4B-Instruct-2507")
        rows, stats = build_mix(tok, template)
        tag = os.environ.get("ONLY_SOURCES", "all").replace(",", "_")
        out = os.path.join(WORK, "dry_run_stats_%s.json" % tag)
        json.dump(stats, open(out, "w"), indent=2)
        with open(os.path.join(WORK, "dry_run_samples_%s.jsonl" % tag), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log("DRY RUN done: %d rows -> %s" % (len(rows), out))
        return

    hf_token, hf_repo = secret("HF_TOKEN"), secret("HF_REPO")
    use_hf = bool(hf_token and hf_repo)
    OUT = "/kaggle/working/dark" if os.path.isdir("/kaggle/working") else os.path.join(WORK, "out")
    if not use_hf:
        if MODE == "grow":
            sys.exit("grow mode needs HF_TOKEN and HF_REPO secrets")
        log("No HF_TOKEN/HF_REPO: LoRA + GGUF will be saved to Kaggle output at", OUT)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Unsloth trains on one GPU; T4 x2 -> use the first
    t_start = time.time()

    # Install inside the run so the script works on a fresh Kaggle image.
    sh(f"{sys.executable} -m pip install -q --upgrade unsloth")

    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402
    from unsloth.chat_templates import train_on_responses_only     # noqa: E402
    import torch                                                   # noqa: E402
    from datasets import Dataset                                   # noqa: E402
    from trl import SFTTrainer, SFTConfig                          # noqa: E402
    from transformers import TrainerCallback                       # noqa: E402

    log("GPU:", torch.cuda.get_device_name(0), "| free disk on WORK:", shutil.disk_usage(WORK).free // 2**30, "GB")
    model, tok = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN,
                                                   load_in_4bit=True, dtype=None)
    tok.chat_template = template

    rows, stats = build_mix(tok, template)
    total_tokens = sum(r["n_tokens"] for r in rows)
    log("mix: %d samples, %.1fM tokens" % (len(rows), total_tokens / 1e6))
    json.dump(stats, open(os.path.join(WORK, "mix_stats.json"), "w"), indent=2)

    # Size the run to the time budget: 1 epoch, or fewer steps if the estimate says it won't fit.
    per_step = BATCH * GRAD_ACC
    steps_epoch = max(1, len(rows) // per_step)
    avg_tok = total_tokens / max(1, len(rows))
    est_step_secs = per_step * avg_tok / EST_TOKENS_PER_SEC
    remaining = TRAIN_HOURS * 3600 - (time.time() - t_start)   # setup and data prep already used some
    max_steps = max(10, int(min(steps_epoch, remaining / est_step_secs)))
    log("steps/epoch %d, est %.1fs/step -> max_steps %d (~%.1fh)" % (steps_epoch, est_step_secs, max_steps,
                                                                    max_steps * est_step_secs / 3600))

    model = FastLanguageModel.get_peft_model(
        model, r=LORA_R, lora_alpha=LORA_R, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=SEED)

    if MODE == "grow":
        # continue from the last published adapter instead of starting over
        from huggingface_hub import snapshot_download
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        prev = snapshot_download(hf_repo, allow_patterns=["lora/*"], token=hf_token, local_dir=os.path.join(WORK, "prev"))
        res = set_peft_model_state_dict(model, load_file(os.path.join(prev, "lora", "adapter_model.safetensors")))
        log("loaded previous adapter; unexpected keys:", len(getattr(res, "unexpected_keys", []) or []))

    ds = Dataset.from_list([{"text": r["text"]} for r in rows])

    class TimeBudget(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() - t_start > TRAIN_HOURS * 3600:
                log("time budget reached at step %d, stopping" % state.global_step)
                control.should_training_stop = True
                control.should_save = True
            if state.global_step == 20:
                el = time.time() - t_train0
                log("measured %.1fs/step over 20 steps -> full run ~%.1fh" % (el / 20, el / 20 * max_steps / 3600))

    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        args=SFTConfig(
            dataset_text_field="text", packing=False,   # every row already fits MAX_SEQ_LEN
            per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
            warmup_steps=30, max_steps=max_steps, learning_rate=LR, lr_scheduler_type="cosine",
            fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
            optim="adamw_8bit", weight_decay=0.01, logging_steps=10, seed=SEED,
            output_dir=os.path.join(WORK, "ckpt"), save_strategy="steps", save_steps=300,
            save_total_limit=1, report_to="none", dataset_num_proc=2),
        callbacks=[TimeBudget()])
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    t_train0 = time.time()
    trainer.train()
    log("training done in %.2fh" % ((time.time() - t_train0) / 3600))

    # quick smoke test
    FastLanguageModel.for_inference(model)
    for msgs, tools in [([{"role": "user", "content": "Who are you? One sentence."}], None),
                        ([{"role": "user", "content": "What's the weather in Pune right now?"}],
                         [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])]:
        kw = {"tools": tools} if tools else {}
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **kw)
        ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to("cuda")
        out = model.generate(input_ids=ids, max_new_tokens=128, do_sample=False)
        log("SMOKE:", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)[:500])

    # save adapter + merged 16-bit
    lora_dir, merged_dir = os.path.join(WORK, "lora"), os.path.join(WORK, "merged")
    model.save_pretrained(lora_dir)
    tok.save_pretrained(lora_dir)
    if use_hf:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.create_repo(hf_repo, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(repo_id=hf_repo, folder_path=lora_dir, path_in_repo="lora", commit_message="LoRA adapter")
        log("uploaded LoRA adapter (safety copy)")
    else:
        os.makedirs(OUT, exist_ok=True)
        shutil.copytree(lora_dir, os.path.join(OUT, "lora"), dirs_exist_ok=True)
        log("saved LoRA adapter to", OUT)

    model.save_pretrained_merged(merged_dir, tok, save_method="merged_16bit")
    with open(os.path.join(merged_dir, "chat_template.jinja"), "w") as f:
        f.write(template)
    shutil.rmtree(os.path.join(WORK, "ckpt"), ignore_errors=True)

    # GGUF: convert with llama.cpp's script, quantize with its prebuilt release binary
    lc = os.path.join(WORK, "llama.cpp")
    if not os.path.isdir(lc):
        sh(f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp {lc}")
    sh(f"{sys.executable} -m pip install -q {lc}/gguf-py sentencepiece protobuf")
    f16 = os.path.join(WORK, "dark-f16.gguf")
    q = os.path.join(WORK, f"dark-{GGUF_QUANT}.gguf")
    sh(f"{sys.executable} {lc}/convert_hf_to_gguf.py {merged_dir} --outtype f16 --outfile {f16}")
    bindir = os.path.join(WORK, "llama-bin")
    if not os.path.isdir(bindir):
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
        sh(f"mkdir -p {bindir} && curl -sL {url} | tar xz -C {bindir} --strip-components=1")
    sh(f"LD_LIBRARY_PATH={bindir} {bindir}/llama-quantize {f16} {q} {GGUF_QUANT}")
    os.remove(f16)

    if use_hf:
        api.upload_folder(repo_id=hf_repo, folder_path=merged_dir, commit_message="merged 16-bit weights")
        api.upload_file(repo_id=hf_repo, path_or_fileobj=q, path_in_repo=os.path.basename(q), commit_message="GGUF")
        api.upload_file(repo_id=hf_repo, path_or_fileobj=os.path.join(WORK, "mix_stats.json"),
                        path_in_repo="mix_stats.json", commit_message="data mix stats")
        log("ALL DONE in %.2fh -> https://huggingface.co/%s" % ((time.time() - t_start) / 3600, hf_repo))
    else:
        shutil.copy(q, os.path.join(OUT, os.path.basename(q)))
        shutil.copy(os.path.join(WORK, "mix_stats.json"), os.path.join(OUT, "mix_stats.json"))
        shutil.copy(os.path.join(merged_dir, "chat_template.jinja"), os.path.join(OUT, "chat_template.jinja"))
        log("ALL DONE in %.2fh -> Kaggle output %s" % ((time.time() - t_start) / 3600, OUT))

if __name__ == "__main__":
    main()
