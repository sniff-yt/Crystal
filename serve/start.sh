#!/usr/bin/env bash
# Dark launcher: downloads the GGUF if needed, starts llama-server (model "dark") on 127.0.0.1,
# optionally an embedding server for memory, then the OpenAI-compatible proxy on $PORT.
# Works in the Docker image / HF Space and on a plain Linux server (see install_linux.sh).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/dark.env" ] && set -a && . "$HERE/dark.env" && set +a

# ---------------------------------------------------------------- settings (env overrides)
PORT="${PORT:-7860}"                          # public port (HF Spaces expects 7860)
MODEL_REPO="${MODEL_REPO:-}"                  # e.g. sniff-yt/dark-model (your HF_REPO)
MODEL_GGUF="${MODEL_GGUF:-dark-Q4_K_M.gguf}"
MODEL_FILE="${MODEL_FILE:-}"                  # or a local .gguf path
MODEL_DIR="${MODEL_DIR:-${HOME:-/tmp}/.cache/dark-models}"
MODEL_ALIAS="${MODEL_ALIAS:-dark}"
CTX_SIZE="${CTX_SIZE:-auto}"                  # auto = sized from RAM (see README "Context and RAM")
KV_TYPE="${KV_TYPE:-q8_0}"                    # KV cache type: f16 | q8_0 | q4_0 (q8_0 halves KV RAM)
THREADS="${THREADS:-$(nproc)}"
PARALLEL="${PARALLEL:-1}"                     # request slots; each slot gets CTX_SIZE/PARALLEL tokens
ROPE_SCALING="${ROPE_SCALING:-none}"          # none | yarn  (Qwen3-4B-2507 is 262K native: keep none)
ROPE_SCALE="${ROPE_SCALE:-4}"
YARN_ORIG_CTX="${YARN_ORIG_CTX:-32768}"
LLAMA_SERVER="${LLAMA_SERVER:-$(command -v llama-server || echo /app/llama-server)}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
PROXY="${PROXY:-1}"                           # 0 = expose llama-server directly (no verify/memory/logging)
MEMORY="${MEMORY:-0}"
EMBED_PORT="${EMBED_PORT:-8082}"
EMBED_REPO="${EMBED_REPO:-CompendiumLabs/bge-small-en-v1.5-gguf}"   # MIT
EMBED_GGUF="${EMBED_GGUF:-bge-small-en-v1.5-q8_0.gguf}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-}"  # empty = use the template inside the GGUF
MMPROJ_FILE="${MMPROJ_FILE:-}"                # vision projector .gguf (Crystal v2) -> llama-server --mmproj (image input)
MMPROJ_GGUF="${MMPROJ_GGUF:-}"                # or its file name in MODEL_REPO, e.g. crystal-v2-mmproj-f16.gguf
REASONING_FORMAT="${REASONING_FORMAT:-deepseek}"  # <think>..</think> -> message.reasoning_content ("none" keeps it in content)
export API_KEY="${API_KEY:-}"

log() { echo "[start] $*" >&2; }
unset LLAMA_ARG_HOST LLAMA_ARG_PORT || true   # set by the official image; we pass flags instead
mkdir -p "$MODEL_DIR"

fetch() {  # fetch <repo> <file> -> prints local path
  local repo="$1" file="$2" out="$MODEL_DIR/$2"
  if [ ! -s "$out" ]; then
    log "downloading $repo/$file"
    local auth=()
    [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    curl -fL --retry 8 --retry-delay 10 --retry-all-errors "${auth[@]}" -o "$out.part" "https://huggingface.co/$repo/resolve/main/$file" || { rm -f "$out.part"; return 1; }
    mv "$out.part" "$out"
  fi
  echo "$out"
}

if [ -z "$MODEL_FILE" ]; then
  [ -z "$MODEL_REPO" ] && { log "set MODEL_REPO (your Hugging Face model repo) or MODEL_FILE"; exit 1; }
  MODEL_FILE="$(fetch "$MODEL_REPO" "$MODEL_GGUF")"
fi

if [ -z "$MMPROJ_FILE" ] && [ -n "$MMPROJ_GGUF" ] && [ -n "$MODEL_REPO" ]; then
  MMPROJ_FILE="$(fetch "$MODEL_REPO" "$MMPROJ_GGUF")" || { log "mmproj download failed - starting text-only"; MMPROJ_FILE=""; }
fi
if [ -n "$MMPROJ_FILE" ] && [ ! -s "$MMPROJ_FILE" ]; then
  log "MMPROJ_FILE $MMPROJ_FILE not found - starting text-only"; MMPROJ_FILE=""
fi

# ---------------------------------------------------------------- context from RAM
mem_gb() {
  local lim=""
  [ -r /sys/fs/cgroup/memory.max ] && lim="$(cat /sys/fs/cgroup/memory.max)"
  if [[ "$lim" =~ ^[0-9]+$ ]]; then echo $(( lim / 1024 / 1024 / 1024 )); return; fi
  awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo
}
if [ "$CTX_SIZE" = "auto" ]; then
  G="$(mem_gb)"
  # Q4_K_M weights ~2.5 GB; q8_0 KV ~0.075 GB per 1K tokens for Qwen3-4B (36 layers, 8 KV heads, dim 128)
  if   [ "$G" -ge 30 ]; then CTX_SIZE=131072
  elif [ "$G" -ge 15 ]; then CTX_SIZE=65536
  elif [ "$G" -ge 7 ];  then CTX_SIZE=32768
  elif [ "$G" -ge 4 ];  then CTX_SIZE=8192
  else CTX_SIZE=4096; fi
  log "RAM ${G} GB -> CTX_SIZE=$CTX_SIZE (KV $KV_TYPE)"
fi

ARGS=(-m "$MODEL_FILE" --alias "$MODEL_ALIAS" -c "$CTX_SIZE" -t "$THREADS" -np "$PARALLEL"
      --jinja -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" --no-webui --reasoning-format "$REASONING_FORMAT")
[ -n "$CHAT_TEMPLATE_FILE" ] && ARGS+=(--chat-template-file "$CHAT_TEMPLATE_FILE")
if [ -n "$MMPROJ_FILE" ]; then
  ARGS+=(--mmproj "$MMPROJ_FILE")
  log "vision on: --mmproj $MMPROJ_FILE"
fi
if [ "$ROPE_SCALING" = "yarn" ]; then
  ARGS+=(--rope-scaling yarn --rope-scale "$ROPE_SCALE" --yarn-orig-ctx "$YARN_ORIG_CTX")
fi

if [ "$PROXY" = "0" ]; then
  [ -n "$API_KEY" ] && ARGS+=(--api-key "$API_KEY")
  log "llama-server only on :$PORT"
  exec "$LLAMA_SERVER" "${ARGS[@]}" --host 0.0.0.0 --port "$PORT"
fi

# internal key so nothing on the box can skip the proxy's auth
export UPSTREAM_KEY="${UPSTREAM_KEY:-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')}"
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

"$LLAMA_SERVER" "${ARGS[@]}" --host 127.0.0.1 --port "$LLAMA_PORT" --api-key "$UPSTREAM_KEY" &
PIDS+=($!)

if [ "$MEMORY" = "1" ] && ! EMB="$(fetch "$EMBED_REPO" "$EMBED_GGUF")"; then
  log "memory model download failed (Hugging Face busy?) - running WITHOUT memory this time"
  MEMORY=0
fi
if [ "$MEMORY" = "1" ]; then
  "$LLAMA_SERVER" -m "$EMB" --embedding --pooling cls -c 512 -b 512 -ub 512 -t 1 -np 1 --no-webui \
      --host 127.0.0.1 --port "$EMBED_PORT" --api-key "$UPSTREAM_KEY" &
  PIDS+=($!)
  export EMBED_URL="http://127.0.0.1:$EMBED_PORT"
fi

log "waiting for llama-server (loading model)..."
for i in $(seq 1 600); do
  if curl -fs -H "Authorization: Bearer $UPSTREAM_KEY" "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1; then break; fi
  kill -0 "${PIDS[0]}" 2>/dev/null || { log "llama-server exited"; exit 1; }
  sleep 1
done

export UPSTREAM="http://127.0.0.1:$LLAMA_PORT" PROXY_PORT="$PORT" MEMORY MODEL_ALIAS
log "proxy on :$PORT"
python3 "$HERE/proxy.py" &
PIDS+=($!)
wait -n "${PIDS[@]}"
log "a process exited; stopping"
exit 1
