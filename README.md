# Dark Model

Dark is a small open model tuned for **coding and multi-step agent work** (tool calling, planning,
browsing-style tool use), trained for free on a Kaggle T4 and served as an **OpenAI-compatible API**
(`/v1/chat/completions`, `/v1/models`) so any app with a "custom base URL" setting can use it.

- **Base model:** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache-2.0)
- **Training:** LoRA with [Unsloth](https://github.com/unslothai/unsloth) on one Kaggle T4, open datasets only
- **Serving:** [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` on CPU (GGUF Q4_K_M) + a small proxy
- **Model name in the API:** `dark`. No fallback to any other provider.

> **Status: nothing here has been trained or deployed yet.** See [What's tested / untested](#whats-tested--untested).

---

## Crystal v2 (vision + agent) - training launched, untested

`kaggle/train_v2.py` fine-tunes **Qwen3-VL-4B-Instruct** (Apache-2.0, 256K native context, image input) with a 4-bit
LoRA on one Kaggle T4. Build and push: `python kaggle/build_kernel.py --v2 --out build/kernel-v2 && python scripts/kaggle_push.py build/kernel-v2`
(kernel `crystaldeveloper/crystal-v2-train`). Outputs in the kernel's `crystal-v2/` folder:
`crystal-v2-Q4_K_M.gguf`, `crystal-v2-mmproj-f16.gguf` (vision projector), `lora/`, `mix_stats.json`, `chat_template.jinja`.

- **Data:** the v1 text mix (scaled down), ~30% vision rows (GUI pointing, docs/charts, screenshot->HTML), Mind2Web browser
  trajectories, and synthetic code-test loops / arithmetic / form filling where every tool output comes from really running
  the code. Licenses: [DATASETS.md](DATASETS.md#crystal-v2-vision--agent---kaggletrain_v2py).
- **Tools it is trained on:** `serve/agent_tools.json` (browser_screenshot/click/type/scroll/navigate, run_code, ask_user, confirm).
  Clicks use x,y on a 0-1000 scale. It is trained to call `confirm` before submitting forms, paying, or changing accounts.
- **Thinking:** add `/think` to a message for a `<think>...</think>` answer (llama-server returns it as `reasoning_content`).
- **Serving:** `MODEL_GGUF=crystal-v2-Q4_K_M.gguf MMPROJ_GGUF=crystal-v2-mmproj-f16.gguf` (or `MMPROJ_FILE=`) makes
  `start.sh` pass `--mmproj` to llama-server (still `--jinja`); `install_linux.sh` then picks `chat_template_v2.jinja`.
- **Agent mode:** send header `X-Dark-Agent: 1` and the proxy adds a `run_code` tool, runs the model's Python in a sandboxed
  subprocess (timeout, CPU/memory limits) and feeds the result back (`AGENT_MAX_STEPS`, `AGENT_CODE_TIMEOUT`, `AGENT_RUN_CODE=0` to disable).
- **Browser:** `serve/browser_tool.py` is an **untested** Playwright executor for the browser_* tools.

---

## Why this base model

| Candidate | License | Native context | Notes |
|---|---|---|---|
| **Qwen3-4B-Instruct-2507** ✅ | Apache-2.0 | **262,144** | Strongest Apache-2.0 model that still trains on a 16 GB T4 with 4-bit LoRA. Native tool-call format, 256K context with no RoPE tricks. |
| Qwen3-1.7B | Apache-2.0 | 32,768 | Faster to train, clearly weaker at code/agents. Set `BASE_MODEL=unsloth/Qwen3-1.7B` to use it. |
| Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 | 32,768 | Good at code, weaker at agents/tools. |
| Qwen2.5-Coder-3B-Instruct | ❌ Qwen Research license | 32,768 | Not Apache-2.0, so not used. |

4B is a bit above the 1.5B–3B range that was suggested; it was picked because it is the strongest
permissively licensed option that fits the T4, and its 262K native context means YaRN is not needed.

## Training data (open, permissive licenses only)

Licenses were checked on each dataset's Hugging Face page (Dec 2026). No X/Twitter data.
Token counts are estimates from a small sample (see "tested"), after the chat template, capped at 4,096 tokens.

| Source | Use | Rows | ~Tokens | License |
|---|---|---:|---:|---|
| [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) (`tool`, resolved only) | real repo debugging agents (bash + file editor) | 1,200 | 3.5M | MIT |
| [Agent-Ark/Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) (`SFT`) | multi-turn MCP tool use | 2,000 | 3.9M | Apache-2.0 |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | function calling | 1,500 | 2.6M | Apache-2.0 |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`func_calling` + `glaive_func_calling`) | function calling | 2,200 | 3.0M | Apache-2.0 |
| [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) (`train_sft`) | when *not* to call a tool / ask instead of guess | 1,200 | 0.6M | CC-BY-4.0 |
| [m-a-p/Code-Feedback](https://huggingface.co/datasets/m-a-p/Code-Feedback) | multi-turn coding with execution feedback (debugging) | 2,800 | 2.4M | Apache-2.0 |
| [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) (test score ≥ 0.9) | code with unit-tested answers | 2,500 | 1.3M | CC-BY-4.0 |
| [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | real-world-seeded code tasks | 1,300 | 0.9M | MIT |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | execution-filtered code | 1,000 | 0.45M | ODC-BY |
| [m-a-p/CodeFeedback-Filtered-Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) | hard code instructions | 1,000 | 0.4M | Apache-2.0 |
| [open-thoughts/OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) (short traces only) | think → check → answer | 1,000 | 2.7M | Apache-2.0 |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra`, good/excellent) | general chat (small share) | 1,200 | 1.8M | Apache-2.0 |
| `data/dark_core.jsonl` (this repo, ×3) | identity, "I'm not sure", tool instead of guessing, self-checks | 69 | <0.1M | Apache-2.0 |
| **Total** | | **~18,970** | **~23.6M** | |

CC-BY-4.0 and ODC-BY need attribution: see [DATASETS.md](DATASETS.md). Only the assistant turns are
trained on (tool results, user turns and tool schemas are masked out).

### Reducing hallucination (training side)
- **When2Call** teaches asking for missing parameters or saying "I can't" instead of inventing tool calls.
- **OpenThoughts** short traces teach reasoning in `<think>…</think>` with self-checks ("wait, let me verify")
  before the answer. llama-server returns this in `reasoning_content`, not in the answer text.
- **dark_core.jsonl** has hand-written examples: "I'm not sure" for live/unknowable facts, calling
  `web_search`/`fetch_url`/`run_python` instead of guessing, and answers that check themselves.
- **OpenCodeInstruct** is filtered to answers that passed their unit tests; self-oss-instruct is execution-filtered.

### Expected training time
Estimated **~7–8 hours** for one epoch on a T4 at ~900 tokens/s (an **assumed** rate for 4-bit LoRA on a
4B model; not measured). The script makes this safe either way:
- it sizes `max_steps` to fit `TRAIN_HOURS` (default 7.5 h, counted from the start of the run),
- it measures real seconds/step after 20 steps and logs the projected total,
- a hard time limit stops training and still saves + exports.
Then ~1–1.5 h for merging, GGUF conversion, quantizing and uploading. Kaggle allows 12 h per session.
Lower the load with `SAMPLE_SCALE=0.5` or `BASE_MODEL=unsloth/Qwen3-1.7B` if needed.

### Context length (honest version)
- **Model:** 262,144 tokens natively (Qwen3-4B-Instruct-2507). No YaRN needed.
- **Training:** sequences up to **4,096 tokens** (what safely fits a 16 GB T4 with this model).
  `MAX_SEQ_LEN=8192` is possible but **untested** and roughly halves the samples per hour.
  The LoRA does not teach long-context use; the long-context ability comes from the base model and
  may be slightly weaker after fine-tuning. Not measured.
- **Serving:** context is limited by RAM, not the model (table below).

---

## Setup, step by step

You need: a GitHub account (this repo), a Kaggle account with phone verification (for GPU + internet),
and a Hugging Face account.

### 1. Hugging Face token
1. huggingface.co → Settings → Access Tokens → **Create new token** → type **Write** → copy it.
2. Pick a model repo name, e.g. `sniff-yt/dark-model` (it is created automatically on the first upload).

### 2. Kaggle API key
1. kaggle.com (account `crystaldeveloper`) → Settings → **API** → **Create New Token** → a `kaggle.json` downloads.
2. Open it: it has `"username"` and `"key"`.

### 3. Add the secrets
**GitHub** (this repo → Settings → Secrets and variables → Actions):

| Kind | Name | Value |
|---|---|---|
| Secret | `KAGGLE_USERNAME` | `crystaldeveloper` |
| Secret | `KAGGLE_KEY` | the `key` from kaggle.json |
| Secret | `HF_TOKEN` | your HF **write** token (Space deploy + grow loop) |
| Secret | `DARK_API_KEY` | any long random string - the API key apps will use |
| Secret (optional) | `HF_TOKEN_SPACE` | HF token the Space uses (private model repo or chat logging) |
| Variable | `HF_SPACE` | e.g. `sniff-yt/dark-api` |
| Variable | `MODEL_REPO` | same as `HF_REPO` below, e.g. `sniff-yt/dark-model` |
| Variable (optional) | `FEEDBACK_REPO` | e.g. `sniff-yt/dark-feedback` (private dataset for the grow loop) |
| Variable (optional) | `VERIFY_DEFAULT`, `MEMORY`, `LOG_CONVERSATIONS`, `CTX_SIZE` | `1` / `1` / `1` / a number |

**Kaggle** (the kernel's own secrets - Kaggle cannot read GitHub secrets):
1. Run the workflow once (step 4). It creates the notebook `crystaldeveloper/dark-model-train`.
2. Open it on kaggle.com → **Edit** → **Add-ons → Secrets** → add `HF_TOKEN` (write token) and
   `HF_REPO` (e.g. `sniff-yt/dark-model`) → tick both so they are **attached to this notebook**.
3. Check **Settings → Accelerator = GPU T4 x2** and **Internet = On** (the metadata asks for both).
4. Click **Save Version → Save & Run All**. (Later runs from GitHub should keep the attached secrets;
   that is untested - if the log says "HF_TOKEN and HF_REPO secrets are required", re-attach them.)

### 4. Train
GitHub → **Actions → Train on Kaggle → Run workflow**. Tick "poll" to wait for the result
(GitHub stops waiting after ~5.8 h; the Kaggle run keeps going - watch it on kaggle.com).
When it finishes, the HF repo has: `lora/` (adapter), merged 16-bit weights, `dark-Q4_K_M.gguf`, `mix_stats.json`.

### 5. Host the API
Pick one.

#### Option A - your Linux server (e.g. Altare) - works on a free account
```bash
git clone https://github.com/sniff-yt/dark-model && cd dark-model
MODEL_REPO=sniff-yt/dark-model API_KEY=<your DARK_API_KEY> bash serve/install_linux.sh
# add TUNNEL=1 to get a public https://….trycloudflare.com URL (changes on restart)
```
- x86_64 and arm64; no Docker, no root. Uses systemd when available, otherwise `nohup`
  (Altare sandboxes are containers without systemd).
- Settings live in `~/dark/dark.env`. `~/dark/update.sh` pulls the newest GGUF and restarts.
- Default port 8080. If the server only has a private address, use `TUNNEL=1` or Altare's own tunnel.

#### Option B - Hugging Face Space (Docker, free CPU hardware) - **probably needs HF PRO now**
Hugging Face's docs (checked Dec 2026, https://huggingface.co/docs/hub/spaces-overview) say:
*"Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts."*
The **hardware** (CPU Basic: 2 vCPU, 16 GB RAM, 50 GB non-persistent disk) is free, but **creating** a
Docker Space needs PRO ($, card). Free accounts can only host Static Spaces and up to 2 ZeroGPU Gradio
Spaces (5 GPU-minutes/day - too little for an API). If you have or get PRO:
1. Set the `HF_SPACE`, `MODEL_REPO` variables and `HF_TOKEN`, `DARK_API_KEY` secrets (step 3).
2. Actions → **Deploy to Hugging Face Space** → Run workflow. (Also runs on pushes that change `serve/`.)
3. Base URL: `https://<user>-<space>.hf.space/v1`. The first start downloads ~2.5 GB and loads the model.
- Free Spaces **sleep when unused** ("after a period of time", per the docs); the first request after
  that waits for a cold start (download + load, several minutes).
- The Space disk is not persistent: memories and logs survive restarts only through `FEEDBACK_REPO`.

#### Option C - Docker anywhere
```bash
docker build -f serve/Dockerfile -t dark-api .
docker run -p 7860:7860 -e MODEL_REPO=sniff-yt/dark-model -e API_KEY=<key> dark-api
```

### 6. Use it from any app
- Base URL: `http(s)://<host>:<port>/v1` · API key: your `DARK_API_KEY` · Model: `dark`
```bash
curl $BASE/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"dark","messages":[{"role":"user","content":"Hi"}]}'
```
Tools use the normal OpenAI `tools` / `tool_calls` format (llama-server parses the model's
`<tool_call>` output). Streaming works.

---

## Serving details

```
app ──HTTPS──> proxy (:7860 or :8080, API key) ──> llama-server "dark" (127.0.0.1:8081, CPU)
                     │                         └──> llama-server --embedding bge-small (127.0.0.1:8082, only if MEMORY=1)
                     └── SQLite (memories, opt-in chat logs) ──> private HF dataset (FEEDBACK_REPO)
```
`serve/start.sh` runs everything; `PROXY=0` exposes llama-server alone (no verify/memory/logging).
The default system prompt ("You are Dark …") is built into the chat template and is used when a
request has no system message. The longer persona is in `prompts/system_prompt.md` for apps that let you set one.

### Context and RAM (CPU)
Qwen3-4B: 36 layers × 8 KV heads × 128 dims → KV cache **144 MiB per 1K tokens at f16**, ~77 MiB at `q8_0`
(the default, `KV_TYPE`). Weights (Q4_K_M) ≈ 2.5 GB, plus ~0.5 GB of buffers. Computed, not measured:

| Context | KV f16 | KV q8_0 | Total RAM (q8_0) | `CTX_SIZE=auto` picks it at |
|---:|---:|---:|---:|---|
| 8K | 1.1 GB | 0.6 GB | ~3.6 GB | 4 GB RAM |
| 32K | 4.5 GB | 2.4 GB | ~5.4 GB | 7 GB RAM |
| 64K | 9 GB | 4.8 GB | ~7.8 GB | 15 GB RAM (HF Space: 16 GB) |
| 128K | 18 GB | 9.6 GB | ~12.6 GB | 30 GB RAM |
| 256K | 36 GB | 19 GB | ~22 GB | set by hand |

`PARALLEL=N` splits the context across N simultaneous requests. On 2 CPU cores a long prompt is slow to
read (expect tens of tokens/second), so a 64K prompt can take many minutes even though it fits.

**YaRN:** not needed for Qwen3-4B-Instruct-2507 (262K native, `ROPE_SCALING=none`). For a 32K-native base
(Qwen3-1.7B, Qwen2.5) use `ROPE_SCALING=yarn ROPE_SCALE=4 YARN_ORIG_CTX=32768` to reach ~128K.

### Verify pass (serving side)
Send header `X-Dark-Verify: 1` (or body `"verify": true`, or set `VERIFY_DEFAULT=1`):
1. **draft** - normal answer (not shown);
2. **self-check** - the model reviews the draft for errors, unsupported claims, invented APIs/URLs,
   code bugs; ends with `SCORE: N/10`;
3. if the check says `NO ISSUES` or score ≥ 9, the draft is returned; otherwise a **final** answer is
   generated with the notes and streamed.
Response headers: `X-Dark-Verify: draft-ok | revised`, `X-Dark-Verify-Score`. Tool-call drafts are returned
as-is (they get checked on the next turn).

**Latency cost:** 2 calls when the draft passes, 3 when it is revised, and with streaming the first token
only arrives after draft + check. Measured locally with a 0.6B stand-in model on 2 ARM cores: 7.8 s plain
vs 23.5 s with verify (a revised 400-token answer) - **about 3×**. Expect the same ratio with Dark.

### Memory (instant growth, RAG)
`MEMORY=1` starts a small CPU embedding model ([bge-small-en-v1.5](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf),
MIT, ~36 MB) and keeps memories in SQLite. The top 3 matches (similarity ≥ `MEMORY_MIN_SIM`, default 0.5)
are added to the system prompt as "notes from earlier conversations (may be outdated; verify)".
Memories are created by a thumbs-up on a logged answer, or by hand:
```
POST   /v1/memory        {"text": "..."}     add
GET    /v1/memory?q=...                      search (GET /v1/memory lists)
DELETE /v1/memory/<id>                       delete
```
Per request: `X-Dark-Memory: 0` turns it off.

### Learning loop (grows over time)
1. **Logging (opt-in):** `LOG_CONVERSATIONS=1`. Requests/answers are stored with API keys, tokens,
   passwords, private keys and JWTs **redacted**. Per request opt-out: `X-Dark-Log: 0`.
2. **Feedback:** `POST /v1/feedback {"id": "<chat completion id>", "rating": "up" | "down", "comment": "..."}`.
3. **Push:** with `HF_TOKEN` + `FEEDBACK_REPO` set, new/changed rows and the memory table are uploaded to
   that **private** HF dataset every `LOG_PUSH_MINUTES` (30). Memories are restored from it at start.
4. **Grow workflow** (`.github/workflows/grow.yml`, Sundays 02:00 IST + manual): collects thumbs-up chats
   with verify score ≥ 7 (or none), de-duplicates them, needs at least 20, mixes them (×2) with a **12% replay
   slice** of the original mix to avoid forgetting, continues the last LoRA on Kaggle (~3 h limit), uploads the
   new GGUF, then restarts the Space. On your own server run `~/dark/update.sh` afterwards.

---

## What's tested / untested

**Tested here (sandbox: Debian arm64, 2 cores, 7 GB RAM, no GPU):**
- `kaggle/train.py` data pipeline (`DRY_RUN=1`): every dataset loads, converts and renders through the chat
  template with the real Qwen3-4B-Instruct-2507 tokenizer (6 rows per source by streaming; SWE-smith on 60 rows
  of one downloaded shard, because streaming its ~1 GB split was too slow in the sandbox). Tool calls, tool results, SWE-smith XML calls and long-trajectory cutting all checked by eye.
- Grow mode data path: logs → `collect_feedback.py` → kernel bundle → feedback rows in the mix.
- `kaggle/build_kernel.py` bundles a self-contained script that compiles and runs in dry-run mode.
- Chat template: renders identically in jinja2 and transformers; llama.cpp b13171 accepts it, parses tool
  calls into OpenAI `tool_calls`, and splits `<think>` into `reasoning_content`.
- `serve/start.sh` + `serve/proxy.py` with llama.cpp b13171 and **Qwen3-0.6B as a stand-in model**:
  `/v1/models` (id `dark`), auth, chat, streaming, tools, verify (draft-ok and revised), feedback, memory
  add/search/inject, redaction in logs. Plus 9 unit tests against a fake llama-server (`tests/test_proxy.py`).
- `serve/install_linux.sh` end to end on arm64 without systemd (download, nohup start, API answers).
- YaRN flags accepted by llama-server (model loads). Long-context quality not checked.
- Workflow YAML validated with actionlint; shell scripts with `bash -n`.

**Not tested (no GPU, no Kaggle/HF credentials here):**
- Any real training: Unsloth install on Kaggle, T4 memory at 4,096 tokens, real speed (the 7–8 h estimate is an
  assumption), loss, merge, GGUF conversion and quantize, uploads to HF.
- Whether Kaggle keeps the attached secrets when GitHub pushes a new version.
- The Dark model's actual quality (coding, tools, hallucination rate) - nothing has been evaluated.
- The Docker image build and the Hugging Face Space (and whether your account can create a Docker Space).
- Pushing logs/memories to an HF dataset and restoring them; the grow run on Kaggle (adapter reload) and
  Space restart; `kaggle_wait.sh` against the real Kaggle CLI output.
- Real RAM use at large contexts (table above is computed), Cloudflare tunnel, systemd install path.

## Repo layout
```
kaggle/train.py            data mix + Unsloth LoRA + merge + GGUF + upload (one Kaggle run)
kaggle/build_kernel.py     bundles train.py + template + data into one Kaggle script kernel
kaggle/kernel-metadata.json  crystaldeveloper/dark-model-train, GPU T4, internet on
templates/chat_template.jinja  Qwen3 tool-call template + Dark default system prompt
prompts/system_prompt.md   full persona for apps that let you set a system prompt
data/dark_core.jsonl       hand-written identity / "not sure" / tool-use examples
serve/                     start.sh, proxy.py, Dockerfile, install_linux.sh
space/README.md            Space card (Docker SDK, port 7860)
scripts/                   collect_feedback.py, deploy_space.py, kaggle_wait.sh
.github/workflows/         train.yml, grow.yml, deploy-space.yml, ci.yml
tests/                     proxy + template tests
```

License: Apache-2.0 (code). Model weights inherit Qwen3's Apache-2.0; dataset attributions in DATASETS.md.
