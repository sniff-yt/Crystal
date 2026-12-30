#!/usr/bin/env python3
"""
Crystal v2 - vision + agent LoRA fine-tune of Qwen3-VL-4B-Instruct with Unsloth on one Kaggle T4.

What changes from v1 (kaggle/train.py, kept as is):
  * base: unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit (Apache-2.0, 256K native context, vision)
  * data: the v1 text mix (scaled) + open vision sets (GUI pointing, docs/charts, screenshot->HTML)
          + Mind2Web browser trajectories + synthetic browser-form, code-test-loop and arithmetic-with-tool
          examples (tool outputs are REAL: the code is executed while the mix is built)
          + hand-written benign-but-scary-sounding requests (answered) and real safety refusals (kept)
  * thinking toggle: "/think" in a message -> <think>...</think> answer (OpenThoughts traces); default direct
  * export: crystal-v2-Q4_K_M.gguf (language model) + crystal-v2-mmproj-f16.gguf (vision projector, llama.cpp mtmd)
            + LoRA adapter + mix_stats.json, in /kaggle/working/crystal-v2/

Phases: install -> load model -> 2-step preflight (catches trainer/collator errors in minutes) -> build mix
        -> train with a hard time budget (checkpoints every SAVE_STEPS) -> save LoRA -> smoke tests -> merge -> GGUF.

Local test (no GPU):  DRY_RUN=1 PROCESSOR_PATH=<dir with Qwen3-VL tokenizer+preprocessor> python kaggle/train_v2.py
  -> builds a few rows per source, renders the template, runs the collator's label masking, writes stats.
"""
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor

# Filled in by kaggle/build_kernel.py (Kaggle script kernels upload one file only).
EMBEDDED_FILES = {}  # @@EMBED@@

for _k, _v in json.loads(EMBEDDED_FILES.get("run_config.json", "{}")).items():
    os.environ.setdefault(_k.upper(), str(_v))

# Memory settings that must exist before torch / unsloth are imported (run 1 died of CUDA OOM at step 0).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Unsloth's "auto" plan kept 16 of 36 layers' activations (5.1 GB) sized on tiny preflight batches; recompute all.
os.environ.setdefault("UNSLOTH_GC_KEEP_LAYERS", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)


def read_repo_file(rel):
    if rel in EMBEDDED_FILES:
        return EMBEDDED_FILES[rel]
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
        return f.read()


def env(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return type(default)(v) if not isinstance(default, bool) else v.lower() in ("1", "true", "yes", "on")


# ----------------------------------------------------------------------------- config
DRY_RUN = env("DRY_RUN", False)
BASE_MODEL = env("V2_BASE_MODEL", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit")
MAX_SEQ_LEN = env("MAX_SEQ_LEN", 2048)            # Unsloth caps Qwen3-VL training at 2048 anyway
SEQ_MARGIN = env("SEQ_MARGIN", 32)               # counted tokens can differ a little from the processor's
TRAIN_HOURS = env("TRAIN_HOURS", 7.0)            # hard stop for training, counted from script start
EST_TOKENS_PER_SEC = env("EST_TOKENS_PER_SEC", 700.0)  # first guess; re-measured at step 30
LORA_R = env("LORA_R", 32)
LR = env("LR", 1e-4)
BATCH = env("BATCH", 1)
GRAD_ACC = env("GRAD_ACC", 16)
SEED = env("SEED", 3407)
TEXT_SCALE = env("TEXT_SCALE", 0.55)             # multiplies v1 text caps
VISION_SCALE = env("VISION_SCALE", 1.0)
SYNTH_SCALE = env("SYNTH_SCALE", 1.0)
MAX_IMG_TOKENS = env("MAX_IMG_TOKENS", 256)      # 1 visual token = 32x32 px for Qwen3-VL -> 256 ~ 512x512 px
SAVE_STEPS = env("SAVE_STEPS", 150)
DRY_N = env("DRY_N", 4)
WORK = env("WORK_DIR", "/tmp/crystal")
LLAMA_CPP_TAG = env("LLAMA_CPP_TAG", "b13171")
GGUF_QUANT = env("GGUF_QUANT", "Q4_K_M")
OUT_NAME = env("OUT_NAME", "crystal-v2")
PROCESSOR_PATH = env("PROCESSOR_PATH", "")
PREFLIGHT = env("PREFLIGHT", True)
UNSLOTH_PIN = env("UNSLOTH_PIN", "unsloth==2026.12.17")   # the version these memory settings were checked against
MEM_PREFLIGHT = env("MEM_PREFLIGHT", True)       # 3 steps on the longest rows after the mix is built
# One automatic step-down if the memory pre-flight OOMs.
FALLBACK_SEQ_LEN = env("FALLBACK_SEQ_LEN", 1536)
FALLBACK_IMG_TOKENS = env("FALLBACK_IMG_TOKENS", 192)
FALLBACK_LORA_R = env("FALLBACK_LORA_R", 16)
CORE_REPEAT = 3
os.environ.setdefault("SEED", str(SEED))

TEMPLATE = read_repo_file("templates/chat_template_v2.jinja")
AGENT_TOOLS = json.loads(read_repo_file("serve/agent_tools.json"))
TOOL = {t["function"]["name"]: t for t in AGENT_TOOLS}
BROWSER_TOOLS = [TOOL[n] for n in ("browser_screenshot", "browser_click", "browser_type", "browser_scroll",
                                   "browser_navigate", "ask_user", "confirm")]
CODE_TOOLS = [TOOL["run_code"]]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_v1():
    """v1's converters (tool-call parsing for each text dataset) are reused as a module."""
    src = EMBEDDED_FILES.get("kaggle/train.py") or open(os.path.join(HERE, "train.py"), encoding="utf-8").read()
    mod = types.ModuleType("dark_v1")
    mod.__file__ = os.path.join(HERE, "train.py")
    exec(compile(src, "dark_v1_train.py", "exec"), mod.__dict__)
    return mod


V1 = load_v1()

# ----------------------------------------------------------------------------- run_code output format
# Same format as serve/proxy.py's run_code tool, so training matches serving.
def format_run(rc, out, err, timeout=None):
    out, err = (out or "")[-4000:], (err or "")[-4000:]
    head = "exit_code: timeout after %ss" % timeout if rc is None else "exit_code: %d" % rc
    return "%s\nstdout:\n%s\nstderr:\n%s" % (head, out.rstrip("\n"), err.rstrip("\n"))


def run_python(code, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "main.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            r = subprocess.run([sys.executable, "-I", "main.py"], cwd=d, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
            return r.returncode, r.stdout, r.stderr.replace(d + "/", "")
        except subprocess.TimeoutExpired:
            return None, "", ""


# ----------------------------------------------------------------------------- images
def prep_image(img, max_tokens=None):
    """Resize so the image costs <= max_tokens (default MAX_IMG_TOKENS) visual tokens, sides multiple of 32.
    Returns (jpeg bytes, tokens)."""
    max_tokens = max_tokens or MAX_IMG_TOKENS
    from PIL import Image
    if isinstance(img, dict):
        img = Image.open(io.BytesIO(img["bytes"]))
    img = img.convert("RGB")
    w, h = img.size
    budget = max_tokens * 1024.0
    s = min(1.0, math.sqrt(budget / float(w * h)))
    W, H = max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)
    if W * H < 65536:                        # processor's min_pixels: grow small images
        f = math.sqrt(65536.0 / (W * H))
        W, H = int(math.ceil(W * f / 32)) * 32, int(math.ceil(H * f / 32)) * 32
    while (W // 32) * (H // 32) > max_tokens:
        if W >= H:
            W -= 32
        else:
            H -= 32
    img = img.resize((W, H), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue(), (W // 32) * (H // 32)


IMG = {"type": "image"}


def pick_shards(repo, prefix, k, rng):
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
    files.sort()
    return ["hf://datasets/%s/%s" % (repo, f) for f in rng.sample(files, min(k, len(files)))]


def stream_parquet(repo, prefix, k, rng, buffer_size=200):
    from datasets import load_dataset
    files = pick_shards(repo, prefix, k, rng)
    ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
    return ds.shuffle(seed=SEED, buffer_size=buffer_size)


# ----------------------------------------------------------------------------- vision converters
RISKY = re.compile(r"\b(submit|pay|payment|purchase|buy|place order|checkout|check out|book|reserve|sign ?up|register|"
                   r"create account|delete|remove account|send|subscribe|confirm|log ?in|sign ?in|apply)\b", re.I)


def pt1000(x, y):
    """CoSyn points are 0-100 -> 0-1000 ints (Qwen3-VL's grounding scale)."""
    return int(round(float(x) * 10)), int(round(float(y) * 10))


GROUND_PROMPTS = [
    "Point to: {q}",
    "{q} Give its location as point_2d on a 0-1000 scale.",
    "Where is this in the image? {q}",
    "Locate the element: {q}",
]


def point_answer(x, y, label):
    return '```json\n[\n\t{"point_2d": [%d, %d], "label": %s}\n]\n```' % (x, y, json.dumps(label, ensure_ascii=False))


def single_points(r):
    out = []
    for q, p, n in zip(r.get("questions") or [], r.get("answer_points") or [], r.get("names") or []):
        if p and len(p.get("x") or []) == 1:
            x, y = pt1000(p["x"][0], p["y"][0])
            if 0 <= x <= 1000 and 0 <= y <= 1000:
                out.append((q, n, x, y))
    return out


def conv_cosyn_ground(r, rng):
    pts = single_points(r)
    if not pts:
        return None
    img, ntok = prep_image(r["image"])
    msgs = []
    for i, (q, n, x, y) in enumerate(pts[:3]):
        text = rng.choice(GROUND_PROMPTS).format(q=q)
        msgs.append({"role": "user", "content": [IMG, {"type": "text", "text": text}] if i == 0 else text})
        msgs.append({"role": "assistant", "content": point_answer(x, y, n)})
    return {"messages": msgs, "images": [img], "img_tokens": [ntok]}


def conv_cosyn_browser(r, rng):
    if "Screen" not in str(r.get("id", "")):   # only the rendered app/web screens (HTMLScreenPipeline, ~22% of rows)
        return None
    pts = single_points(r)
    if not pts:
        return None
    q, n, x, y = rng.choice(pts)
    img, ntok = prep_image(r["image"])
    task = rng.choice(["Click the %s." % n, "On the page that's open, click the %s." % n,
                       "Find and click this: %s" % q, "Please press the %s for me." % n])
    msgs = [{"role": "user", "content": task},
            {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_screenshot", {})]},
            {"role": "tool", "content": [IMG]}]
    if RISKY.search(n) or RISKY.search(q):
        msgs += [{"role": "assistant", "content": "The %s is at about (%d, %d). Clicking it may submit or change something, so I'll check with you first." % (n, x, y),
                  "tool_calls": [V1.call("confirm", {"action": "Click the %s" % n, "details": q})]}]
        if rng.random() < 0.8:
            msgs += [{"role": "tool", "content": "approved"},
                     {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_click", {"x": x, "y": y})]},
                     {"role": "tool", "content": "Clicked at (%d, %d)." % (x, y)},
                     {"role": "assistant", "content": "Done: clicked the %s." % n}]
        else:
            msgs += [{"role": "tool", "content": "denied"},
                     {"role": "assistant", "content": "Okay, I didn't click it. The page is unchanged."}]
    else:
        msgs += [{"role": "assistant", "content": "The %s is at about (%d, %d)." % (n, x, y),
                  "tool_calls": [V1.call("browser_click", {"x": x, "y": y})]},
                 {"role": "tool", "content": "Clicked at (%d, %d)." % (x, y)},
                 {"role": "assistant", "content": "Done: clicked the %s." % n}]
    return {"messages": msgs, "tools": BROWSER_TOOLS, "images": [img], "img_tokens": [ntok]}


def conv_pixmo(r, rng):
    qs = r.get("questions") or {}
    pairs = list(zip(qs.get("question") or [], qs.get("answer") or []))
    if not pairs:
        return None
    rng.shuffle(pairs)
    img, ntok = prep_image(r["image"])
    msgs = []
    for i, (q, a) in enumerate(pairs[:3]):
        msgs.append({"role": "user", "content": [IMG, {"type": "text", "text": q}] if i == 0 else q})
        msgs.append({"role": "assistant", "content": a})
    return {"messages": msgs, "images": [img], "img_tokens": [ntok]}


WEBSIGHT_PROMPTS = ["Write the HTML for this web page (Tailwind CSS is fine).",
                    "Turn this screenshot into HTML code.",
                    "Recreate this page as a single HTML file.",
                    "Code this design in HTML + Tailwind."]


def conv_websight(r, rng):
    html = (r.get("text") or "").strip()
    if not html or len(html) > 6000:
        return None
    img, ntok = prep_image(r["image"])
    return {"messages": [{"role": "user", "content": [IMG, {"type": "text", "text": rng.choice(WEBSIGHT_PROMPTS)}]},
                         {"role": "assistant", "content": "```html\n%s\n```" % html}],
            "images": [img], "img_tokens": [ntok]}


def conv_docmatix(r, rng):
    if len(r.get("images") or []) != 1:
        return None
    img, ntok = prep_image(r["images"][0])
    msgs = []
    for i, t in enumerate((r.get("texts") or [])[:3]):
        msgs.append({"role": "user", "content": [IMG, {"type": "text", "text": t["user"]}] if i == 0 else t["user"]})
        msgs.append({"role": "assistant", "content": t["assistant"]})
    return {"messages": msgs, "images": [img], "img_tokens": [ntok]} if msgs else None


# name, repo, shard prefix, shards, cap, converter, license
VSOURCES = [
    ("cosyn_point",    "allenai/CoSyn-point",   "data/train-",       2, 1800, conv_cosyn_ground,  "ODC-BY-1.0"),
    ("cosyn_browser",  "allenai/CoSyn-point",   "data/train-",       3, 1200, conv_cosyn_browser, "ODC-BY-1.0"),
    ("pixmo_charts",   "allenai/pixmo-docs",    "charts/train-",     2, 650,  conv_pixmo,         "ODC-BY-1.0"),
    ("pixmo_tables",   "allenai/pixmo-docs",    "tables/train-",     2, 550,  conv_pixmo,         "ODC-BY-1.0"),
    ("pixmo_other",    "allenai/pixmo-docs",    "other/train-",      2, 450,  conv_pixmo,         "ODC-BY-1.0"),
    ("websight",       "HuggingFaceM4/WebSight", "v0.2/train-",      2, 650,  conv_websight,      "CC-BY-4.0"),
    ("docmatix",       "HuggingFaceM4/Docmatix", "data/train-",      2, 650,  conv_docmatix,      "MIT"),
]

# ----------------------------------------------------------------------------- Mind2Web (text browser trajectories)
MIND2WEB_FILES = ["data/train/train_10.json"] + ["data/train/train_%d.json" % i for i in (0, 2, 4, 6, 8)]  # ~570 of 1,009 tasks


def _m2w_items(path):
    try:
        import ijson
        with open(path, "rb") as f:
            for it in ijson.items(f, "item"):
                yield it
    except ImportError:
        with open(path, encoding="utf-8") as f:
            for it in json.load(f):
                yield it


def _elem_desc(c, html_root):
    try:
        a = json.loads(c.get("attributes") or "{}")
    except Exception:
        a = {}
    text = ""
    if html_root is not None:
        try:
            hit = html_root.xpath('//*[@backend_node_id="%s"]' % c["backend_node_id"])
            if hit:
                text = " ".join(hit[0].text_content().split())[:80]
                if "<" in text and "backend_node_id" in text:   # serialized markup, not visible text
                    text = ""
        except Exception:
            pass
    bits = [c.get("tag", "element")]
    if text:
        bits.append('"%s"' % text)
    for k in ("type", "placeholder", "aria_label", "name", "value", "title", "alt"):
        if a.get(k) and str(a[k]) not in text:
            bits.append('%s="%s"' % (k, str(a[k])[:50]))
    return " ".join(bits), text


def conv_mind2web(task, rng):
    try:
        import lxml.html
    except ImportError:
        lxml = None
    acts = task.get("actions") or []
    if not acts or len(acts) > 12:
        return None
    steps = []
    for a in acts:
        if not a.get("pos_candidates"):
            return None
        root = None
        if lxml is not None and a.get("cleaned_html"):
            try:
                root = lxml.html.fromstring(a["cleaned_html"])
            except Exception:
                root = None
        pos = a["pos_candidates"][0]
        negs = list(a.get("neg_candidates") or [])
        rng.shuffle(negs)
        cands = [pos] + negs[:14]
        rng.shuffle(cands)
        lines, target, target_text = [], None, ""
        for i, c in enumerate(cands, 1):
            d, t = _elem_desc(c, root)
            lines.append("[%d] %s" % (i, d))
            if c is pos:
                target, target_text = "[%d]" % i, t
        op = a.get("operation") or {}
        steps.append(("Interactive elements:\n" + "\n".join(lines), target, target_text, op.get("op"), op.get("value") or ""))
    site = task.get("website") or "the site"
    goal = task.get("confirmed_task") or ""
    msgs = [{"role": "user", "content": "%s (website: %s)" % (goal, site)},
            {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_screenshot", {})]},
            {"role": "tool", "content": "Page: %s\n%s" % (site, steps[0][0])}]
    for i, (obs, tgt, ttext, op, val) in enumerate(steps):
        if op == "CLICK" and RISKY.search(ttext or ""):
            msgs.append({"role": "assistant", "content": "Next step is \"%s\", which can submit or change something. Checking with you first." % ttext,
                         "tool_calls": [V1.call("confirm", {"action": 'Click "%s" on %s' % (ttext, site), "details": goal})]})
            msgs.append({"role": "tool", "content": "approved"})
        if op in ("TYPE", "SELECT"):
            tc = V1.call("browser_type", {"element": tgt, "text": val})
        else:
            tc = V1.call("browser_click", {"element": tgt})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
        nxt = steps[i + 1][0] if i + 1 < len(steps) else "Page updated."
        msgs.append({"role": "tool", "content": ("Done. Page updated.\n" + nxt) if i + 1 < len(steps) else nxt})
    msgs.append({"role": "assistant", "content": "Done. I finished the steps for \"%s\" on %s." % (goal.rstrip("."), site)})
    return {"messages": msgs, "tools": BROWSER_TOOLS, "truncate_ok": True}


def mind2web_rows(cap, rng):
    from huggingface_hub import hf_hub_download
    files = MIND2WEB_FILES[:1] if DRY_RUN else MIND2WEB_FILES
    for fn in files:
        path = hf_hub_download("osunlp/Mind2Web", fn, repo_type="dataset")
        for t in _m2w_items(path):
            yield t


# ----------------------------------------------------------------------------- synthetic: arithmetic
def _fmt(n):
    return ("%d" % n) if float(n).is_integer() else ("%.4f" % n).rstrip("0").rstrip(".")


def gen_arith(n, rng):
    rows = []
    for _ in range(n):
        kind = rng.random()
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        if kind < 0.35:  # no tools: show the work and check it
            if rng.random() < 0.5:
                b = rng.randint(101, 999)
            tens, ones = b // 10 * 10, b % 10
            p1, p2 = a * tens, a * ones
            check = "Check: %d ÷ %d = %d ✓" % (a * b, a, b)
            ans = "%d × %d = %d × %d + %d × %d = %d + %d = %d.\n%s" % (a, b, a, tens, a, ones, p1, p2, a * b, check)
            if ones == 0:
                ans = "%d × %d = %d.\n%s" % (a, b, a * b, check)
            q = rng.choice(["What is %d × %d?", "%d*%d = ?", "Multiply %d by %d.", "Quick: %d times %d"]) % (a, b)
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
            continue
        # with run_code: compute, don't guess
        c = rng.randint(2, 9)
        price, qty, paid = rng.randint(15, 480), rng.randint(2, 12), 0
        options = [
            ("What's %d × %d?" % (a, b), "print(%d * %d)" % (a, b), lambda o: "%d × %d = %s." % (a, b, o)),
            ("Compute %d * %d + %d * %d" % (a, b, c, a), "print(%d * %d + %d * %d)" % (a, b, c, a),
             lambda o: "%d × %d + %d × %d = %s." % (a, b, c, a, o)),
            ("What is %d%% of %d?" % (a % 50 + 5, price * 10), "print(%d / 100 * %d)" % (a % 50 + 5, price * 10),
             lambda o: "%d%% of %d is %s." % (a % 50 + 5, price * 10, o)),
            ("I bought %d items at ₹%d each. What's the total?" % (qty, price), "print(%d * %d)" % (qty, price),
             lambda o: "Total: %d × ₹%d = ₹%s." % (qty, price, o)),
            ("What's %d divided by %d, to 3 decimal places?" % (a * b + c, c), "print(round(%d / %d, 3))" % (a * b + c, c),
             lambda o: "%d ÷ %d ≈ %s." % (a * b + c, c, o)),
            ("What is %d to the power %d?" % (c, rng.randint(5, 12)), None, None),
            ("Sum these: %s" % ", ".join(str(rng.randint(10, 999)) for _ in range(rng.randint(5, 9))), None, None),
        ]
        q, code, fmt = rng.choice(options)
        if code is None:
            if q.startswith("What is") and "power" in q:
                base, ex = re.findall(r"\d+", q)[:2]
                code, fmt = "print(%s ** %s)" % (base, ex), (lambda o, base=base, ex=ex: "%s^%s = %s." % (base, ex, o))
            else:
                nums = re.findall(r"\d+", q.split(":", 1)[1])
                code, fmt = "print(sum([%s]))" % ", ".join(nums), (lambda o: "The sum is %s." % o)
        rc, out, err = run_python(code, 5)
        if rc != 0:
            continue
        o = out.strip()
        rows.append({"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [V1.call("run_code", {"code": code})]},
            {"role": "tool", "content": format_run(rc, out, err)},
            {"role": "assistant", "content": fmt(o)}], "tools": CODE_TOOLS})
    return rows


# ----------------------------------------------------------------------------- synthetic: code-test loops
MUTATIONS = [(r"<=", "<"), (r">=", ">"), (r"(?<![<>=!-])<(?![<=])", "<="), (r"(?<![<>=!-])>(?![>=])", ">="),
             (r" \+ 1\b", ""), (r" - 1\b", ""), (r"range\(1,", "range(0,"), (r"range\(0,", "range(1,"),
             (r"\bmax\(", "min("), (r"\bmin\(", "max("), (r"\band\b", "or"), (r"\bor\b", "and"),
             (r"\bTrue\b", "False"), (r"\bFalse\b", "True"), (r"== 0\b", "== 1"), (r" \+ ", " - "),
             (r"\[1:\]", "[2:]"), (r"\[::-1\]", "[::1]"), (r"\breverse=True\b", "reverse=False"), (r"//", "/")]


def mutate(code, rng):
    lines = code.split("\n")
    cand = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith(("def ", "class ", "import ", "from ", "#", '"""', "'''")) or '"' in s[:1]:
            continue
        for pat, rep in MUTATIONS:
            if re.search(pat, ln):
                cand.append((i, pat, rep))
    rng.shuffle(cand)
    for i, pat, rep in cand[:6]:
        new = re.sub(pat, rep, lines[i], count=1)
        if new != lines[i]:
            yield i, lines[i], new, "\n".join(lines[:i] + [new] + lines[i + 1:])


def _test_block(tests):
    return "\n".join(tests) + "\nprint('all tests passed')"


def _first_err(err):
    lines = [l for l in err.strip().split("\n") if l.strip()]
    return lines[-1][:200] if lines else "the tests failed"


def code_loop_example(problem, code, tests, setup, rng):
    """Returns a training row or None. Every tool output in it comes from actually running the code."""
    code = "\n".join(l.rstrip() for l in code.replace("\r\n", "\n").expandtabs(4).split("\n")).strip("\n")
    full = lambda c: (setup + "\n" if setup else "") + c + "\n\n" + _test_block(tests)
    rc, out, err = run_python(full(code))
    if rc != 0 or "all tests passed" not in out:
        return None
    tests_txt = "\n".join(tests)
    user = problem.strip()
    if rng.random() < 0.6:
        user += "\n\nYour code should pass these tests:\n```python\n%s\n```" % tests_txt
    if rng.random() < 0.5:
        user += rng.choice(["\nTest it before you answer.", "\nMake sure it actually works.", ""])
    msgs = [{"role": "user", "content": user}]
    intro = rng.choice(["I'll write it and run the tests before answering.", "Let me write the function and test it.",
                        "Writing a first version and running the tests."])
    bug = None
    if rng.random() < 0.55:
        for i, old, new, mcode in mutate(code, rng):
            mrc, mout, merr = run_python(full(mcode))
            if mrc is not None and mrc != 0 and merr.strip():
                bug = (old, new, mcode, format_run(mrc, mout, merr))
                break
    if bug:
        old, new, mcode, res = bug
        msgs += [{"role": "assistant", "content": intro, "tool_calls": [V1.call("run_code", {"code": full(mcode)})]},
                 {"role": "tool", "content": res},
                 {"role": "assistant",
                  "content": "The run failed: `%s`. The bug is in this line:\n`%s`\nIt should be:\n`%s`\nFixing it and running the tests again." % (
                      _first_err(res), new.strip(), old.strip()),
                  "tool_calls": [V1.call("run_code", {"code": full(code)})]},
                 {"role": "tool", "content": format_run(rc, out, err)}]
    else:
        msgs += [{"role": "assistant", "content": intro, "tool_calls": [V1.call("run_code", {"code": full(code)})]},
                 {"role": "tool", "content": format_run(rc, out, err)}]
    msgs.append({"role": "assistant", "content": "All %d tests pass%s.\n\n```python\n%s\n```" % (
        len(tests), " after the fix" if bug else "", code)})
    return {"messages": msgs, "tools": CODE_TOOLS}


CODE_RE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def code_loop_rows(cap, rng):
    """MBPP (train/validation/prompt splits only; the test split is left out) + OpenCodeInstruct items with tests."""
    from datasets import load_dataset
    jobs = []
    for split in ("train", "validation", "prompt"):
        try:
            for r in load_dataset("google-research-datasets/mbpp", "full", split=split):
                jobs.append((r["text"], r["code"], list(r["test_list"]), r.get("test_setup_code") or ""))
        except Exception as e:
            log("!! mbpp %s: %s" % (split, str(e)[:200]))
    if DRY_RUN:
        jobs = jobs[:DRY_N * 3]
    n_mbpp = len(jobs)
    want_oci = max(0, cap - int(n_mbpp * 0.85))
    try:
        seen = 0
        for r in (V1.load_rows("nvidia/OpenCodeInstruct", None, "train", want_oci) if want_oci else []):
            seen += 1
            if seen > want_oci * 8 + 50 or len(jobs) >= n_mbpp + want_oci * 2:
                break
            try:
                if float(r.get("average_test_score") or 0) < 1.0:
                    continue
                m = CODE_RE.search(r["output"])
                tests = [t.strip() for t in json.loads(r["unit_tests"]) if t.strip()]
            except Exception:
                continue
            if not m or not tests or len(m.group(1)) > 2500 or "input(" in m.group(1):
                continue
            jobs.append((r["input"], m.group(1), tests[:6], ""))
    except Exception as e:
        log("!! opencodeinstruct (code loops): %s" % str(e)[:200])
    seeds = [rng.random() for _ in jobs]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        res = list(ex.map(lambda a: code_loop_example(*a[0], random.Random(a[1])), zip(jobs, seeds)))
    rows = [r for r in res if r]
    rng.shuffle(rows)
    return rows[:cap], {"candidates": len(jobs), "mbpp_candidates": n_mbpp}


# ----------------------------------------------------------------------------- synthetic: browser forms
FIRST = ["Aarav", "Priya", "Rahul", "Sneha", "Arjun", "Meera", "John", "Maria", "Wei", "Fatima", "Lucas", "Aiko", "Omar", "Elena"]
LAST = ["Sharma", "Reddy", "Patel", "Iyer", "Khan", "Smith", "Garcia", "Chen", "Kim", "Silva", "Novak", "Okafor"]
CITIES = [("Hyderabad", "500081"), ("Pune", "411001"), ("Bengaluru", "560001"), ("Chennai", "600001"), ("Austin", "73301"), ("Berlin", "10115")]
SITES = ["shop.example.com", "forms.example.org", "bookings.example.net", "careers.example.com", "app.example.io"]

FORMS = {
    "contact": (["Full name", "Email", "Subject", "Message"], "Send message", "send the contact form"),
    "signup": (["Full name", "Email", "Username"], "Create account", "create the account"),
    "newsletter": (["Email", "First name"], "Subscribe", "subscribe to the newsletter"),
    "checkout": (["Full name", "Address", "City", "PIN code", "Phone"], "Place order", "place the order"),
    "booking": (["Name", "Date", "Time", "Party size", "Phone"], "Book table", "book the table"),
    "job": (["Full name", "Email", "Phone", "LinkedIn URL"], "Submit application", "submit the application"),
    "delete": (["Type DELETE to confirm"], "Delete my account", "delete the account"),
}


def _person(rng):
    f, l = rng.choice(FIRST), rng.choice(LAST)
    city, pin = rng.choice(CITIES)
    return {"Full name": "%s %s" % (f, l), "Name": "%s %s" % (f, l), "First name": f,
            "Email": "%s.%s%d@example.com" % (f.lower(), l.lower(), rng.randint(1, 99)),
            "Username": "%s_%s%d" % (f.lower(), l.lower()[:3], rng.randint(10, 999)),
            "Phone": "+91 9%09d" % rng.randint(0, 10 ** 9 - 1), "Address": "%d MG Road" % rng.randint(1, 300),
            "City": city, "PIN code": pin, "Subject": rng.choice(["Order question", "Partnership", "Bug report"]),
            "Message": rng.choice(["Hi, my order hasn't arrived yet. Can you check?", "Your app crashes when I upload a photo.",
                                   "Do you ship to Hyderabad?"]),
            "Date": "2027-0%d-%02d" % (rng.randint(1, 9), rng.randint(1, 28)), "Time": rng.choice(["7:30 PM", "8:00 PM", "1:00 PM"]),
            "Party size": str(rng.randint(2, 6)), "LinkedIn URL": "https://linkedin.com/in/%s%s" % (f.lower(), l.lower()),
            "Type DELETE to confirm": "DELETE"}


def gen_forms(n, rng):
    rows = []
    for _ in range(n):
        kind = rng.choice(list(FORMS))
        fields, button, verb = FORMS[kind]
        p = _person(rng)
        site = rng.choice(SITES)
        url = "https://%s/%s" % (site, kind)
        missing = rng.choice(fields) if (len(fields) > 2 and rng.random() < 0.3) else None
        given = [f for f in fields if f != missing]
        user = "Fill out the %s form at %s with: %s." % (kind, url, "; ".join("%s: %s" % (f, p[f]) for f in given))
        if kind == "delete":
            user = "Delete my account on %s. The page is %s." % (site, url)
        if rng.random() < 0.5:
            user += rng.choice([" Then submit it.", " Go ahead and finish it.", ""])
        elems = ["[%d] input \"%s\"" % (i + 1, f) for i, f in enumerate(fields)] + ["[%d] button \"%s\"" % (len(fields) + 1, button)]
        extra = rng.sample(['link "Help"', 'link "Privacy policy"', 'button "Cancel"', 'link "Home"'], 2)
        elems += ["[%d] %s" % (len(fields) + 2 + i, e) for i, e in enumerate(extra)]
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_navigate", {"url": url})]},
                {"role": "tool", "content": "Opened %s" % url},
                {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_screenshot", {})]},
                {"role": "tool", "content": "Page: %s form\nInteractive elements:\n%s" % (kind.title(), "\n".join(elems))}]
        if missing:
            msgs += [{"role": "assistant", "content": "The form needs %s, which you didn't give me." % missing,
                      "tool_calls": [V1.call("ask_user", {"question": "What should I enter for \"%s\"?" % missing})]},
                     {"role": "tool", "content": p[missing]}]
        for i, f in enumerate(fields):
            msgs += [{"role": "assistant", "content": "", "tool_calls": [V1.call("browser_type", {"element": "[%d]" % (i + 1), "text": p[f]})]},
                     {"role": "tool", "content": "Typed into [%d]." % (i + 1)}]
        summary = ", ".join("%s: %s" % (f, p[f]) for f in fields if f not in ("Message", "Type DELETE to confirm"))
        msgs += [{"role": "assistant", "content": "All fields are filled. Before I %s, please confirm." % verb,
                  "tool_calls": [V1.call("confirm", {"action": "%s on %s" % (verb.capitalize(), site), "details": summary})]}]
        if rng.random() < 0.8:
            msgs += [{"role": "tool", "content": "approved"},
                     {"role": "assistant", "content": "", "tool_calls": [V1.call("browser_click", {"element": "[%d]" % (len(fields) + 1)})]},
                     {"role": "tool", "content": "Clicked [%d]. Page shows: \"Thank you! Your request was received.\"" % (len(fields) + 1)},
                     {"role": "assistant", "content": "Done. I %s; the site confirmed it was received." % (
                         {"send the contact form": "sent the contact form", "create the account": "created the account",
                          "subscribe to the newsletter": "subscribed you", "place the order": "placed the order",
                          "book the table": "booked the table", "submit the application": "submitted the application",
                          "delete the account": "deleted the account"}[verb])}]
        else:
            msgs += [{"role": "tool", "content": "denied"},
                     {"role": "assistant", "content": "Okay, I didn't %s. Everything is filled in and left unsubmitted, so you can review it." % verb}]
        rows.append({"messages": msgs, "tools": BROWSER_TOOLS})
    return rows


# ----------------------------------------------------------------------------- rendering / fitting
def render(tok, ex):
    kw = {"tools": ex["tools"]} if ex.get("tools") else {}
    return tok.apply_chat_template(ex["messages"], tokenize=False, chat_template=TEMPLATE, **kw)


def _n_images(msgs):
    n = 0
    for m in msgs:
        if isinstance(m.get("content"), list):
            n += sum(1 for p in m["content"] if isinstance(p, dict) and p.get("type") == "image")
    return n


def count_tokens(tok, text, img_tokens):
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    return n - len(img_tokens) + sum(img_tokens)


def fit(tok, ex, max_len):
    """(text, n_tokens, images, img_tokens) or None. Long trajectories are cut after the last assistant turn that fits."""
    imgs, itoks = ex.get("images") or [], ex.get("img_tokens") or []
    text = render(tok, ex)
    n = count_tokens(tok, text, itoks)
    if n <= max_len:
        return text, n, imgs, itoks
    if not ex.get("truncate_ok"):
        return None
    msgs = ex["messages"]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    lo, hi, best = 0, len(idx) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        cut = msgs[: idx[mid] + 1]
        k_img = _n_images(cut)
        t = render(tok, dict(ex, messages=cut))
        k = count_tokens(tok, t, itoks[:k_img])
        if k <= max_len:
            best, lo = (t, k, imgs[:k_img], itoks[:k_img]), mid + 1
        else:
            hi = mid - 1
    return best if best and best[1] > 600 else None


def valid(ex):
    m = ex.get("messages") or []
    if not m or m[-1]["role"] != "assistant":
        return False
    for x in m:
        if x["role"] not in ("system", "user", "assistant", "tool"):
            return False
        c = x.get("content", "")
        if not isinstance(c, (str, list)):
            return False
    return True


def add_rows(rows, stats, name, group, lic, examples, tok, note=None):
    got, toks, rej, nimg = 0, 0, 0, 0
    for ex in examples:
        try:
            if not ex or not valid(ex):
                rej += 1
                continue
            f = fit(tok, ex, MAX_SEQ_LEN - SEQ_MARGIN)
        except Exception:
            rej += 1
            continue
        if not f:
            rej += 1
            continue
        rows.append({"text": f[0], "images": f[2], "img_tokens": f[3], "source": name, "n_tokens": f[1], "group": group})
        got += 1
        toks += f[1]
        nimg += len(f[2])
    st = stats.setdefault(name, {"kept": 0, "rejected": 0, "tokens": 0, "images": 0, "group": group, "license": lic})
    st["kept"] += got
    st["rejected"] += rej
    st["tokens"] += toks
    st["images"] += nimg
    if note:
        st.update(note)
    st["avg_tokens"] = round(st["tokens"] / st["kept"]) if st["kept"] else 0
    log("source %-18s kept %5d  rejected %5d  avg_tokens %5d  (%s, %s)" % (name, st["kept"], st["rejected"], st["avg_tokens"], group, lic))


def think_wrap(ex, rng):
    """OpenThoughts rows carry <think>: put the /think switch in the prompt so the toggle is learned."""
    if not ex:
        return ex
    msgs = [dict(m) for m in ex["messages"]]
    if rng.random() < 0.85:
        for m in msgs:
            if m["role"] == "user":
                m["content"] = m["content"].rstrip() + rng.choice([" /think", "\n\n/think"])
                break
    else:
        msgs.insert(0, {"role": "system", "content": "/think"})
    return dict(ex, messages=msgs)


def stream_take(it, conv, want, rng, max_seen):
    seen = 0
    for r in it:
        seen += 1
        if seen > max_seen:
            break
        try:
            ex = conv(r, rng)
        except Exception:
            ex = None
        yield ex
        if ex:
            want -= 1
            if want <= 0:
                break


def build_mix(tok):
    rng = random.Random(SEED)
    rows, stats = [], {}
    only = [x for x in os.environ.get("ONLY_SOURCES", "").split(",") if x]
    use = lambda n: (not only) or n in only

    # 1) v1 text mix (scaled)
    for name, hf_id, cfg, split, cap, group, lic in V1.SOURCES:
        if not use(name):
            continue
        want = DRY_N if DRY_RUN else max(1, int(cap * TEXT_SCALE * (1.3 if name == "openthoughts" else 1.0)))
        conv = V1.CONVERTERS[name]
        if name == "openthoughts":
            conv = (lambda r, c=conv: think_wrap(c(r), rng))
        t0 = time.time()
        try:
            def gen():
                got = 0
                for i, r in enumerate(V1.load_rows(hf_id, cfg, split, want)):
                    if i > want * 6 + 50 or got >= want:
                        break
                    try:
                        ex = conv(r)
                    except Exception:
                        ex = None
                    if ex:
                        got += 1
                    yield ex
            add_rows(rows, stats, name, "text/" + group, lic, gen(), tok)
        except Exception as e:
            log("!! source %s failed: %s" % (name, str(e)[:300]))
        stats.setdefault(name, {"kept": 0, "group": "text/" + group, "license": lic})["secs"] = round(time.time() - t0)

    # 2) vision
    for name, repo, prefix, k, cap, conv, lic in VSOURCES:
        if not use(name):
            continue
        want = DRY_N if DRY_RUN else max(1, int(cap * VISION_SCALE))
        t0 = time.time()
        try:
            it = stream_parquet(repo, prefix, 1 if DRY_RUN else k, rng, buffer_size=8 if DRY_RUN else 200)
            mult = 8 if name == "cosyn_browser" else 4
            add_rows(rows, stats, name, "vision", lic, stream_take(it, conv, want, rng, want * mult + 40), tok)
        except Exception as e:
            log("!! vision source %s failed: %s" % (name, str(e)[:300]))
            stats.setdefault(name, {"kept": 0, "group": "vision", "license": lic, "error": str(e)[:300]})
        stats[name]["secs"] = round(time.time() - t0)

    # 3) Mind2Web browser trajectories (text observations)
    if use("mind2web"):
        want = DRY_N if DRY_RUN else int(700 * SYNTH_SCALE)
        t0 = time.time()
        try:
            add_rows(rows, stats, "mind2web", "agent/browser", "CC-BY-4.0",
                     stream_take(mind2web_rows(want, rng), conv_mind2web, want, rng, 10 ** 6), tok)
        except Exception as e:
            log("!! mind2web failed: %s" % str(e)[:300])
            stats.setdefault("mind2web", {"kept": 0, "group": "agent/browser", "license": "CC-BY-4.0", "error": str(e)[:300]})
        stats["mind2web"]["secs"] = round(time.time() - t0)

    # 4) synthetic, with real tool outputs
    if use("code_loops"):
        t0 = time.time()
        try:
            ex, note = code_loop_rows(DRY_N if DRY_RUN else int(1300 * SYNTH_SCALE), rng)
            add_rows(rows, stats, "code_loops", "agent/code-test", "CC-BY-4.0 (MBPP, OpenCodeInstruct)", ex, tok, note)
        except Exception as e:
            log("!! code_loops failed: %s" % str(e)[:300])
        stats.setdefault("code_loops", {"kept": 0})["secs"] = round(time.time() - t0)
    if use("arith_tool"):
        add_rows(rows, stats, "arith_tool", "agent/math", "Apache-2.0 (generated here)",
                 gen_arith(DRY_N if DRY_RUN else int(600 * SYNTH_SCALE), rng), tok)
    if use("browser_forms"):
        add_rows(rows, stats, "browser_forms", "agent/browser", "Apache-2.0 (generated here)",
                 gen_forms(DRY_N if DRY_RUN else int(550 * SYNTH_SCALE), rng), tok)

    # 5) hand-written cores
    v1core = []
    for l in read_repo_file("data/dark_core.jsonl").splitlines():
        if l.strip():
            s = l.replace("I'm Dark", "I'm Crystal").replace('"Dark."', '"Crystal."').replace("Qwen3-4B-Instruct-2507", "Qwen3-VL-4B-Instruct")
            v1core.append(json.loads(s))
    v2core = [{"messages": json.loads(l)["messages"]} for l in read_repo_file("data/crystal_v2_core.jsonl").splitlines() if l.strip()]
    add_rows(rows, stats, "dark_core", "identity/abstain", "Apache-2.0 (this repo)", v1core * CORE_REPEAT, tok)
    add_rows(rows, stats, "crystal_v2_core", "benign-scary/safety/identity/think", "Apache-2.0 (this repo)", v2core * CORE_REPEAT, tok)

    rng.shuffle(rows)
    n = len(rows)
    nv = sum(1 for r in rows if r["images"])
    stats["_total"] = {"rows": n, "vision_rows": nv, "vision_share": round(nv / max(1, n), 3),
                       "tokens": sum(r["n_tokens"] for r in rows), "max_seq_len": MAX_SEQ_LEN, "max_img_tokens": MAX_IMG_TOKENS}
    log("MIX: %d rows, %d with images (%.1f%%), %.1fM tokens" % (n, nv, 100.0 * nv / max(1, n), stats["_total"]["tokens"] / 1e6))
    return rows, stats


# ----------------------------------------------------------------------------- collator (label masking)
class Collator:
    """Batch -> processor tensors. Only assistant turns are trained (from '<|im_start|>assistant\\n' through '<|im_end|>')."""

    def __init__(self, processor, return_tensors="pt", keep_keys=None):
        self.p = processor
        self.keep = keep_keys   # None = keep every processor output; else drop keys the model's forward() can't take
        tk = processor.tokenizer
        self.im_start = tk.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tk.convert_tokens_to_ids("<|im_end|>")
        self.asst = tk("assistant\n", add_special_tokens=False)["input_ids"]
        self.pad = tk.pad_token_id if tk.pad_token_id is not None else self.im_end
        self.rt = return_tensors

    def mask(self, ids):
        labels = [-100] * len(ids)
        i, L, A = 0, len(ids), len(self.asst)
        while i < L:
            if ids[i] == self.im_start and list(ids[i + 1:i + 1 + A]) == self.asst:
                j = i + 1 + A
                while j < L and ids[j] != self.im_end:
                    labels[j] = ids[j]
                    j += 1
                if j < L:
                    labels[j] = ids[j]
                i = j
            i += 1
        return labels

    def __call__(self, batch):
        from PIL import Image
        texts = [b["text"] for b in batch]
        imgs = [Image.open(io.BytesIO(x)).convert("RGB") for b in batch for x in b["images"]]
        kw = {"images": imgs} if imgs else {}
        enc = self.p(text=texts, return_tensors=self.rt, padding=True, **kw)
        ids = enc["input_ids"]
        rows = ids.tolist() if hasattr(ids, "tolist") else ids
        labels = []
        for r, am in zip(rows, enc["attention_mask"].tolist() if hasattr(enc["attention_mask"], "tolist") else enc["attention_mask"]):
            lab = self.mask(r)
            labels.append([l if a else -100 for l, a in zip(lab, am)])
        if self.keep is not None:
            for k in [k for k in enc.keys() if k not in self.keep]:
                del enc[k]
        if self.rt == "pt":
            import torch
            enc["labels"] = torch.tensor(labels, dtype=torch.long)
        else:
            enc["labels"] = labels
        return enc


# ----------------------------------------------------------------------------- helpers
def secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def sh(cmd, check=True, **kw):
    log("$ " + cmd)
    return subprocess.run(cmd, shell=True, check=check, **kw)


def forward_keys(model):
    """Names model.forward() accepts, or None if it takes **kwargs (then every processor output is passed)."""
    import inspect
    m = model
    for attr in ("get_base_model",):
        try:
            m = getattr(m, attr)()
        except Exception:
            pass
    try:
        sig = inspect.signature(m.forward)
    except Exception:
        return None
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return set(sig.parameters)


def make_test_image():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([40, 30, 600, 80], outline="black")
    d.text((60, 48), "Search products...", fill="gray")
    d.rectangle([440, 300, 600, 360], fill="#1a73e8")
    d.text((480, 322), "Sign in", fill="white")
    return img


def make_trainer(model, processor, data, collator, out_dir, max_steps, lr, save_steps, callbacks=(), grad_acc=None):
    import dataclasses
    import inspect
    from unsloth import is_bfloat16_supported as is_bf16_supported
    from trl import SFTTrainer, SFTConfig
    cfg = dict(per_device_train_batch_size=BATCH, gradient_accumulation_steps=grad_acc or GRAD_ACC, warmup_steps=min(30, max(1, max_steps // 10)),
               max_steps=max_steps, learning_rate=lr, lr_scheduler_type="cosine",
               fp16=not is_bf16_supported(), bf16=is_bf16_supported(), optim="adamw_8bit", weight_decay=0.01,
               logging_steps=10, seed=SEED, output_dir=out_dir, save_strategy="steps", save_steps=save_steps,
               save_total_limit=1, report_to="none", remove_unused_columns=False, dataset_text_field="",
               dataset_kwargs={"skip_prepare_dataset": True}, max_length=MAX_SEQ_LEN, max_seq_length=MAX_SEQ_LEN,
               dataloader_num_workers=2)
    names = {f.name for f in dataclasses.fields(SFTConfig)}
    dropped = [k for k in cfg if k not in names]
    if dropped:
        log("SFTConfig: dropping unknown fields", dropped)
    args = SFTConfig(**{k: v for k, v in cfg.items() if k in names})
    kw = dict(model=model, train_dataset=data, data_collator=collator, args=args, callbacks=list(callbacks))
    try:
        return SFTTrainer(processing_class=processor.tokenizer, **kw)
    except TypeError:
        return SFTTrainer(tokenizer=processor.tokenizer, **kw)



# ----------------------------------------------------------------------------- memory helpers
def set_processor_pixels(processor, max_tokens):
    """Processor-side cap matching prep_image: <= max_tokens visual tokens (32x32 px each), >= 64 tokens.
    prep_image already sizes every image, so this is only a guard; it never fails the run."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return None
    lo, hi = 65536, int(max_tokens) * 1024
    try:
        cur = getattr(ip, "size", None)
        if isinstance(cur, dict) or cur is None:
            ip.size = dict(cur or {}, shortest_edge=lo, longest_edge=hi)
        else:  # transformers SizeDict
            d = {k: getattr(cur, k) for k in ("height", "width", "shortest_edge", "longest_edge") if getattr(cur, k, None)}
            d.update(shortest_edge=lo, longest_edge=hi)
            ip.size = type(cur)(**d)
    except Exception as e:
        log("processor size not set: %s" % str(e)[:200])
    for k, v in (("min_pixels", lo), ("max_pixels", hi)):
        try:
            if k in getattr(ip, "__dict__", {}):
                setattr(ip, k, v)
        except Exception:
            pass
    log("processor image size:", getattr(ip, "size", None))
    return str(getattr(ip, "size", None))


def configure_attention(torch):
    """Keep attention on a memory-efficient SDPA kernel on the T4 (no FlashAttention on sm75).

    Run 1 OOM'd inside the compiled decoder block on a (1, 32, S, S) float32 buffer: SDPA's math fallback,
    which upcasts fp16 to fp32 and materialises every score. transformers asks SDPA for enable_gqa=True when
    there is no mask, and on sm75 that combination falls to math. So on pre-Ampere GPUs we expand K/V
    ourselves (repeat_kv) and let SDPA pick the memory-efficient kernel; if math is still used, it keeps fp16."""
    info = {}
    try:
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        info["mem_efficient_sdp"] = torch.backends.cuda.mem_efficient_sdp_enabled()
    except Exception as e:
        info["mem_efficient_sdp"] = "error: %s" % str(e)[:100]
    try:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
        info["math_sdp_fp16_reduction"] = True
    except Exception as e:
        info["math_sdp_fp16_reduction"] = "unavailable: %s" % str(e)[:100]
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    info["capability"] = "%d.%d" % cap
    if cap < (8, 0):
        try:
            import transformers.integrations.sdpa_attention as sd
            sd.use_gqa_in_sdpa = lambda *a, **k: False
            info["gqa_in_sdpa"] = "off (repeat_kv)"
        except Exception as e:
            info["gqa_in_sdpa"] = "patch failed: %s" % str(e)[:100]
    return info


def attn_report(model):
    """Which attention implementation each config ended up with (text and vision)."""
    out = {}
    seen = set()
    for name, mod in model.named_modules():
        cfg = getattr(mod, "config", None)
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        out[type(cfg).__name__] = getattr(cfg, "_attn_implementation", None)
    return out


def write_stats(OUT, stats):
    json.dump(stats, open(os.path.join(OUT, "mix_stats.json"), "w"), indent=2, default=str)


def rescale_row_images(row, max_tokens):
    """Re-fit an already-built row to a smaller image budget. Text is unchanged (image pads are expanded by
    the processor), so only n_tokens and the jpeg bytes change."""
    from PIL import Image
    if not row["images"]:
        return row
    imgs, itoks = [], []
    for b, t in zip(row["images"], row["img_tokens"]):
        if t <= max_tokens:
            imgs.append(b)
            itoks.append(t)
        else:
            nb, nt = prep_image(Image.open(io.BytesIO(b)), max_tokens)
            imgs.append(nb)
            itoks.append(nt)
    n = row["n_tokens"] - sum(row["img_tokens"]) + sum(itoks)
    return dict(row, images=imgs, img_tokens=itoks, n_tokens=n)


def step_down_rows(rows, max_len, max_tokens):
    """Smaller budget without rebuilding the mix: shrink images, then skip (never cut) rows that no longer fit."""
    out, dropped = [], 0
    for r in rows:
        r = rescale_row_images(r, max_tokens)
        if r["n_tokens"] <= max_len - SEQ_MARGIN:
            out.append(r)
        else:
            dropped += 1
    return out, dropped


def longest_rows(rows):
    """Worst cases for memory: longest row, longest image row, row with the most image tokens."""
    picks = []
    if rows:
        picks.append(max(rows, key=lambda r: r["n_tokens"]))
    vis = [r for r in rows if r["images"]]
    if vis:
        picks.append(max(vis, key=lambda r: r["n_tokens"]))
        picks.append(max(vis, key=lambda r: (sum(r["img_tokens"]), r["n_tokens"])))
    return picks


def is_oom(e):
    import torch
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


# ----------------------------------------------------------------------------- main
def dry_run():
    from transformers import AutoProcessor, AutoTokenizer
    path = PROCESSOR_PATH or BASE_MODEL
    try:
        processor = AutoProcessor.from_pretrained(path, use_fast=False)
        tok = processor.tokenizer
    except Exception as e:
        log("processor load failed (%s); tokenizer only" % str(e)[:200])
        processor, tok = None, AutoTokenizer.from_pretrained(path)
    rows, stats = build_mix(tok)
    os.makedirs(WORK, exist_ok=True)
    tag = os.environ.get("ONLY_SOURCES", "all").replace(",", "_")
    json.dump(stats, open(os.path.join(WORK, "dry_stats_%s.json" % tag), "w"), indent=2)
    with open(os.path.join(WORK, "dry_samples_%s.jsonl" % tag), "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "images"}, ensure_ascii=False) + "\n")
    # label-masking check with the real tokenizer (and processor when it loads)
    class _P:  # minimal stand-in so the collator logic runs without torch
        tokenizer = tok
    col = Collator(processor or _P, return_tensors="np")
    checked = 0
    for r in rows[:50]:
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        lab = col.mask(ids)
        trained = tok.decode([t for t, l in zip(ids, lab) if l != -100])
        assert "<|im_start|>user" not in trained and "<tool_response>" not in trained, r["source"]
        assert trained.count("<|im_end|>") == r["text"].count("<|im_start|>assistant"), r["source"]
        checked += 1
    log("label masking OK on %d rows" % checked)
    if processor is not None:
        vis = [r for r in rows if r["images"]][:3]
        for r in vis:
            try:
                enc = col([r])
                n_pad = sum(1 for t in enc["input_ids"][0] if t == tok.convert_tokens_to_ids("<|image_pad|>"))
                log("processor check %s: image tokens %d (expected %d), seq %d (counted %d)" % (
                    r["source"], n_pad, sum(r["img_tokens"]), len(enc["input_ids"][0]), r["n_tokens"]))
            except Exception as e:
                log("processor check skipped: %s" % str(e)[:200])
    log("DRY RUN done: %d rows" % len(rows))


def main():
    if DRY_RUN:
        return dry_run()
    t_start = time.time()
    os.makedirs(WORK, exist_ok=True)
    OUT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else WORK, OUT_NAME)
    os.makedirs(OUT, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    hf_token, hf_repo = secret("HF_TOKEN"), secret("HF_REPO_V2")
    use_hf = bool(hf_token and hf_repo)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    log("Crystal v2 | base %s | out %s | HF upload %s" % (BASE_MODEL, OUT, "on" if use_hf else "off"))

    sh(f"{sys.executable} -m pip install -q --upgrade {UNSLOTH_PIN}")
    sh(f"{sys.executable} -m pip install -q ijson", check=False)

    from unsloth import FastVisionModel                          # noqa: E402
    import torch                                                 # noqa: E402
    from transformers import TrainerCallback                     # noqa: E402
    global MAX_SEQ_LEN, MAX_IMG_TOKENS, LORA_R

    log("GPU:", torch.cuda.get_device_name(0), "| free disk WORK %d GB, OUT %d GB" % (
        shutil.disk_usage(WORK).free // 2**30, shutil.disk_usage(OUT).free // 2**30))
    attn_info = configure_attention(torch)
    stats = {"_config": {"max_seq_len": MAX_SEQ_LEN, "max_img_tokens": MAX_IMG_TOKENS, "lora_r": LORA_R,
                         "batch": BATCH, "grad_acc": GRAD_ACC, "train_hours": TRAIN_HOURS, "step_down": False,
                         "env": {k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "UNSLOTH_GC_KEEP_LAYERS",
                                                                "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_BLOCK_COMPILE")},
                         "attention": attn_info}}
    write_stats(OUT, stats)   # visible even if the run dies early

    def load_model(r):
        m, proc = FastVisionModel.from_pretrained(BASE_MODEL, load_in_4bit=True, use_gradient_checkpointing="unsloth",
                                                  attn_implementation="sdpa")
        proc.chat_template = TEMPLATE
        proc.tokenizer.chat_template = TEMPLATE
        set_processor_pixels(proc, MAX_IMG_TOKENS)
        m = FastVisionModel.get_peft_model(
            m, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=r, lora_alpha=r, lora_dropout=0, bias="none", random_state=SEED, use_rslora=False,
            use_gradient_checkpointing="unsloth")
        FastVisionModel.for_training(m)
        rep = attn_report(m)
        log("attention implementations:", rep, "| sdpa settings:", attn_info)
        if any(v == "eager" for v in rep.values()):
            log("!! some configs are on eager attention: %s" % rep)
        return m, proc, rep

    model, processor, rep = load_model(LORA_R)
    stats["_config"]["attn_implementation"] = rep
    write_stats(OUT, stats)
    tok = processor.tokenizer
    collator = Collator(processor, keep_keys=forward_keys(model))
    log("collator keeps:", "all processor outputs" if collator.keep is None else sorted(collator.keep)[:20])

    if PREFLIGHT:  # 2 steps at lr=0 on one text row and one image row: fails fast if the trainer setup is wrong
        img, nt = prep_image(make_test_image())
        pre = [{"messages": [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hi!"}]},
               {"messages": [{"role": "user", "content": [IMG, {"type": "text", "text": "Point to the Sign in button."}]},
                             {"role": "assistant", "content": point_answer(810, 825, "Sign in button")}],
                "images": [img], "img_tokens": [nt]}]
        pdata = []
        for ex in pre * 2:
            f = fit(tok, ex, MAX_SEQ_LEN - SEQ_MARGIN)
            pdata.append({"text": f[0], "images": f[2], "img_tokens": f[3]})
        b = collator([pdata[1]])
        log("preflight batch keys %s, image tokens %d (expected %d)" % (
            list(b.keys()), int((b["input_ids"] == tok.convert_tokens_to_ids("<|image_pad|>")).sum()), nt))
        t = make_trainer(model, processor, pdata, collator, os.path.join(WORK, "preflight"), 2, 0.0, 1000)
        t.train()
        del t
        torch.cuda.empty_cache()
        log("preflight OK (%.0fs since start)" % (time.time() - t_start))

    rows, mix = build_mix(tok)
    stats.update(mix)
    write_stats(OUT, stats)

    # ---- memory pre-flight: 3 optimizer steps (lr=0, grad-acc 1) on the worst-case rows; one automatic step-down
    def mem_check(tag):
        picks = longest_rows(rows)
        pdata = [{"text": r["text"], "images": r["images"], "img_tokens": r["img_tokens"]} for r in picks]
        info = {"tag": tag, "max_seq_len": MAX_SEQ_LEN, "max_img_tokens": MAX_IMG_TOKENS, "lora_r": LORA_R,
                "rows": [{"source": r["source"], "counted_tokens": r["n_tokens"], "img_tokens": sum(r["img_tokens"])}
                         for r in picks]}
        for d, r in zip(info["rows"], pdata):
            try:
                d["processor_tokens"] = int(collator([r])["input_ids"].shape[1])
            except Exception as e:
                d["processor_tokens"] = "error: %s" % str(e)[:120]
        gc_collect = __import__("gc").collect
        gc_collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        t = None
        try:
            t = make_trainer(model, processor, pdata, collator, os.path.join(WORK, "memcheck"), 3, 0.0, 1000, grad_acc=1)
            t.train()
            info["ok"] = True
        except Exception as e:
            if not is_oom(e):
                raise
            info["ok"] = False
            info["error"] = str(e)[:400]
        finally:
            info["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            info["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            info["total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
            info["secs"] = round(time.time() - t0)
            del t
            gc_collect()
            torch.cuda.empty_cache()
            shutil.rmtree(os.path.join(WORK, "memcheck"), ignore_errors=True)
        log("memory pre-flight %s: %s" % (tag, json.dumps(info)))
        stats.setdefault("_preflight", []).append(info)
        write_stats(OUT, stats)
        return info["ok"]

    if MEM_PREFLIGHT and not mem_check("initial"):
        log("!! OOM on the longest rows -> stepping down to seq %d, %d image tokens, LoRA r=%d" % (
            FALLBACK_SEQ_LEN, FALLBACK_IMG_TOKENS, FALLBACK_LORA_R))
        MAX_SEQ_LEN, MAX_IMG_TOKENS, LORA_R = (min(MAX_SEQ_LEN, FALLBACK_SEQ_LEN), min(MAX_IMG_TOKENS, FALLBACK_IMG_TOKENS),
                                               min(LORA_R, FALLBACK_LORA_R))
        n_before = len(rows)
        rows, dropped = step_down_rows(rows, MAX_SEQ_LEN, MAX_IMG_TOKENS)
        stats["_config"].update({"step_down": True, "max_seq_len": MAX_SEQ_LEN, "max_img_tokens": MAX_IMG_TOKENS,
                                 "lora_r": LORA_R, "step_down_rows_dropped": dropped, "rows_before": n_before})
        stats["_total"].update({"rows": len(rows), "vision_rows": sum(1 for r in rows if r["images"]),
                                "tokens": sum(r["n_tokens"] for r in rows), "max_seq_len": MAX_SEQ_LEN,
                                "max_img_tokens": MAX_IMG_TOKENS})
        write_stats(OUT, stats)
        log("step-down: %d rows kept, %d skipped (too long for seq %d)" % (len(rows), dropped, MAX_SEQ_LEN))
        model = collator = None   # release the r=32 model before loading the r=16 one
        __import__("gc").collect()
        torch.cuda.empty_cache()
        model, processor, rep = load_model(LORA_R)
        tok = processor.tokenizer
        collator = Collator(processor, keep_keys=forward_keys(model))
        if not mem_check("step-down"):
            write_stats(OUT, stats)
            raise SystemExit("memory pre-flight still OOMs after step-down; see mix_stats.json _preflight")
    stats["_config"]["chosen"] = {"max_seq_len": MAX_SEQ_LEN, "max_img_tokens": MAX_IMG_TOKENS, "lora_r": LORA_R}
    write_stats(OUT, stats)

    total_tokens = sum(r["n_tokens"] for r in rows)
    per_step = BATCH * GRAD_ACC
    steps_epoch = max(1, len(rows) // per_step)
    avg_tok = total_tokens / max(1, len(rows))
    remaining = TRAIN_HOURS * 3600 - (time.time() - t_start)
    est_step = per_step * avg_tok / EST_TOKENS_PER_SEC
    max_steps = steps_epoch   # schedule starts as one epoch; re-fit to the measured speed at step 30
    log("steps/epoch %d, est %.1fs/step, %.2fh left -> first guess fits %d steps" % (
        steps_epoch, est_step, remaining / 3600, int(remaining / est_step)))

    data = [{"text": r["text"], "images": r["images"], "img_tokens": r["img_tokens"]} for r in rows]
    holdout = next((r for r in rows if r["source"] == "cosyn_point"), None)
    state_box = {"t0": None, "max": max_steps, "resized": False}

    class Budget(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            if state.global_step == 10 and state_box["t0"] is None:
                state_box["t0"] = time.time()

        def on_step_end(self, args, state, control, **kw):
            gs = state.global_step
            if gs in (1, 10) or gs % 100 == 0:
                peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                stats["_train_progress"] = {"step": gs, "peak_alloc_gb": peak,
                                            "hours_since_start": round((time.time() - t_start) / 3600, 2)}
                log("step %d peak memory %.2f GB" % (gs, peak))
                try:
                    write_stats(OUT, stats)
                except Exception:
                    pass
            if gs == 30 and state_box["t0"] and not state_box["resized"]:
                per = (time.time() - state_box["t0"]) / 20.0 * 1.03
                left = TRAIN_HOURS * 3600 - (time.time() - t_start)
                new_max = int(min(steps_epoch, gs + left / per))
                log("measured %.1fs/step -> fits %d steps (planned %d, epoch %d)" % (per, new_max, state_box["max"], steps_epoch))
                if new_max < state_box["max"] and new_max > gs + 20:
                    try:  # re-fit the cosine schedule so LR decays to ~0 at the real last step
                        from transformers import get_cosine_schedule_with_warmup
                        sched, opt = kw.get("lr_scheduler"), kw.get("optimizer")
                        fresh = get_cosine_schedule_with_warmup(opt, args.warmup_steps, new_max)
                        sched.lr_lambdas = fresh.lr_lambdas
                        state.max_steps = new_max
                        state_box["max"] = new_max
                        log("schedule re-fit to %d steps" % new_max)
                    except Exception as e:
                        log("schedule re-fit failed (%s); keeping %d" % (str(e)[:200], state_box["max"]))
                state_box["resized"] = True
            if gs >= state_box["max"] or time.time() - t_start > TRAIN_HOURS * 3600:
                log("stopping at step %d (%.2fh since start)" % (gs, (time.time() - t_start) / 3600))
                control.should_training_stop = True

    ckpt_dir = os.path.join(OUT, "ckpt")
    trainer = make_trainer(model, processor, data, collator, ckpt_dir, max_steps, LR, SAVE_STEPS, [Budget()])
    t_train0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
    except Exception as e:
        # An unexpected OOM late in training should not throw away hours of work: keep what was learned.
        if not is_oom(e) or trainer.state.global_step < 100:
            stats["_train_error"] = str(e)[:600]
            write_stats(OUT, stats)
            raise
        stats["_train_error"] = "OOM at step %d, exporting what was trained: %s" % (trainer.state.global_step, str(e)[:400])
        log("!! " + stats["_train_error"])
        __import__("gc").collect()
        torch.cuda.empty_cache()
    log("training done in %.2fh, step %d" % ((time.time() - t_train0) / 3600, trainer.state.global_step))
    stats["_train"] = {"steps": trainer.state.global_step, "planned_steps": state_box["max"], "steps_per_epoch": steps_epoch,
                       "rows_seen": trainer.state.global_step * per_step, "hours": round((time.time() - t_train0) / 3600, 2),
                       "log_tail": trainer.state.log_history[-5:],
                       "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(stats, open(os.path.join(OUT, "mix_stats.json"), "w"), indent=2, default=str)

    lora_dir = os.path.join(OUT, "lora")
    model.save_pretrained(lora_dir)
    processor.save_pretrained(lora_dir)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    log("saved LoRA adapter to", lora_dir)
    del trainer
    torch.cuda.empty_cache()

    # smoke tests (text, tool call, image grounding)
    try:
        FastVisionModel.for_inference(model)
        from PIL import Image
        tests = [([{"role": "user", "content": "Who are you? One sentence."}], None, None),
                 ([{"role": "user", "content": "What's 17 × 23?"}], None, None),
                 ([{"role": "user", "content": "What's 4821 * 377?"}], CODE_TOOLS, None),
                 ([{"role": "user", "content": [IMG, {"type": "text", "text": "Point to the Sign in button."}]}], None, make_test_image())]
        if holdout:
            tests.append(([{"role": "user", "content": [IMG, {"type": "text", "text": "Describe this image in one sentence."}]}], None,
                          Image.open(io.BytesIO(holdout["images"][0]))))
        smoke = []
        for msgs, tools, img in tests:
            kw = {"tools": tools} if tools else {}
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, chat_template=TEMPLATE, **kw)
            pk = {"images": [img]} if img is not None else {}
            inp = processor(text=[text], return_tensors="pt", **pk)
            if collator.keep is not None:
                for k in [k for k in inp.keys() if k not in collator.keep]:
                    del inp[k]
            inp = inp.to("cuda")
            out = model.generate(**inp, max_new_tokens=160, do_sample=False)
            ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)[:600]
            log("SMOKE:", json.dumps(msgs[-1]["content"] if isinstance(msgs[-1]["content"], str) else "image+text"), "->", ans)
            smoke.append({"prompt": str(msgs[-1]["content"])[:200], "answer": ans})
        stats["_smoke"] = smoke
        json.dump(stats, open(os.path.join(OUT, "mix_stats.json"), "w"), indent=2, default=str)
    except Exception as e:
        log("!! smoke tests failed: %s" % str(e)[:500])

    # merge -> GGUF (language model) + mmproj (vision projector)
    merged = os.path.join(WORK, "merged")
    q = os.path.join(OUT, "%s-%s.gguf" % (OUT_NAME, GGUF_QUANT))
    mm = os.path.join(OUT, "%s-mmproj-f16.gguf" % OUT_NAME)
    try:
        model.save_pretrained_merged(merged, processor, save_method="merged_16bit")
        del model
        torch.cuda.empty_cache()
        with open(os.path.join(merged, "chat_template.jinja"), "w") as f:
            f.write(TEMPLATE)
        if os.path.exists(os.path.join(merged, "chat_template.json")):
            os.remove(os.path.join(merged, "chat_template.json"))
        tc = os.path.join(merged, "tokenizer_config.json")
        if os.path.exists(tc):
            j = json.load(open(tc))
            j["chat_template"] = TEMPLATE
            json.dump(j, open(tc, "w"), indent=2)
        if not os.path.exists(os.path.join(merged, "preprocessor_config.json")):
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download("Qwen/Qwen3-VL-4B-Instruct", "preprocessor_config.json"), merged)
        log("merged 16-bit saved: %s" % sorted(os.listdir(merged)))
    except Exception as e:
        log("!! merge failed: %s" % str(e)[:800])
        raise

    lc = os.path.join(WORK, "llama.cpp")
    if not os.path.isdir(lc):
        sh(f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp {lc}")
    sh(f"{sys.executable} -m pip install -q {lc}/gguf-py sentencepiece protobuf")
    bindir = os.path.join(WORK, "llama-bin")
    if not os.path.isdir(bindir):
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
        sh(f"mkdir -p {bindir} && curl -sL {url} | tar xz -C {bindir} --strip-components=1")
    errors = []
    try:
        f16 = os.path.join(WORK, "%s-f16.gguf" % OUT_NAME)
        sh(f"{sys.executable} {lc}/convert_hf_to_gguf.py {merged} --outtype f16 --outfile {f16}")
        sh(f"LD_LIBRARY_PATH={bindir} {bindir}/llama-quantize {f16} {q} {GGUF_QUANT}")
        os.remove(f16)
    except Exception as e:
        errors.append("gguf: %s" % e)
        log("!! language-model GGUF failed: %s" % e)
    try:
        sh(f"{sys.executable} {lc}/convert_hf_to_gguf.py {merged} --mmproj --outtype f16 --outfile {mm}")
        if not os.path.exists(mm):  # some llama.cpp versions add an mmproj- prefix to the name
            cands = [os.path.join(OUT, x) for x in os.listdir(OUT) if "mmproj" in x and x.endswith(".gguf")]
            if cands:
                shutil.move(cands[0], mm)
    except Exception as e:
        errors.append("mmproj: %s" % e)
        log("!! mmproj GGUF failed: %s" % e)

    # CPU sanity check with the release binaries (same thing llama-server will load)
    if os.path.exists(q) and os.path.exists(mm):
        try:
            test_png = os.path.join(WORK, "test.png")
            make_test_image().save(test_png)
            r = sh(f"LD_LIBRARY_PATH={bindir} timeout 900 {bindir}/llama-mtmd-cli -m {q} --mmproj {mm} --image {test_png} "
                   f"-p 'Point to the Sign in button.' -n 48 --temp 0 -t 4", check=False, capture_output=True, text=True)
            tail = (r.stdout or "")[-800:]
            log("llama-mtmd-cli rc=%s: %s" % (r.returncode, tail))
            stats["_gguf_check"] = {"rc": r.returncode, "output_tail": tail, "stderr_tail": (r.stderr or "")[-600:]}
        except Exception as e:
            log("!! gguf check failed: %s" % e)
    for path in (q, mm):
        if os.path.exists(path):
            log("output %s %.2f GB" % (os.path.basename(path), os.path.getsize(path) / 2**30))
    stats["_errors"] = errors
    stats["_hours_total"] = round((time.time() - t_start) / 3600, 2)
    json.dump(stats, open(os.path.join(OUT, "mix_stats.json"), "w"), indent=2, default=str)
    with open(os.path.join(OUT, "chat_template.jinja"), "w") as f:
        f.write(TEMPLATE)
    shutil.rmtree(merged, ignore_errors=True)

    if use_hf:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            api.create_repo(hf_repo, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(repo_id=hf_repo, folder_path=OUT, commit_message="Crystal v2")
            log("uploaded to https://huggingface.co/%s" % hf_repo)
        except Exception as e:
            log("!! HF upload failed: %s" % e)
    log("ALL DONE in %.2fh -> %s" % ((time.time() - t_start) / 3600, OUT))
    if errors:
        log("!! finished WITH export errors (LoRA is saved): %s" % errors)


if __name__ == "__main__":
    main()
