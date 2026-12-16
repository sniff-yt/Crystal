#!/usr/bin/env bash
# Install the Dark API on any Linux box (x86_64 or arm64), e.g. an Altare cloud server.
# No Docker, no root needed. Uses llama.cpp's prebuilt release binaries.
#
#   git clone https://github.com/sniff-yt/dark-model && cd dark-model
#   MODEL_REPO=<you>/dark-model API_KEY=<pick-a-secret> bash serve/install_linux.sh
#   ~/dark/run.sh            # start in the foreground (or it is started for you, see below)
#
# Crystal v2 (vision): also set MODEL_GGUF=crystal-v2-Q4_K_M.gguf and MMPROJ_GGUF=crystal-v2-mmproj-f16.gguf
# (or MMPROJ_FILE=/path/to/mmproj.gguf); the v2 chat template is then used automatically.
#
# Options (env): INSTALL_DIR (~/dark), LLAMA_CPP_TAG (b13171), PORT (8080), CTX_SIZE (auto),
#                MEMORY / VERIFY_DEFAULT / LOG_CONVERSATIONS (0/1), FEEDBACK_REPO, HF_TOKEN,
#                TUNNEL=1 to get a public https URL through a Cloudflare quick tunnel (no account).
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR="${INSTALL_DIR:-$HOME/dark}"
LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b13171}"
PORT="${PORT:-8080}"
[ -n "${MODEL_REPO:-}${MODEL_FILE:-}" ] || { echo "set MODEL_REPO=<hf-user>/dark-model or MODEL_FILE=/path/dark.gguf"; exit 1; }
if [ -z "${API_KEY:-}" ]; then
  API_KEY="dark-$(head -c 18 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  echo "No API_KEY given; generated one: $API_KEY"
fi

case "$(uname -m)" in
  x86_64|amd64) PKG="ubuntu-x64" ;;
  aarch64|arm64) PKG="ubuntu-arm64" ;;
  *) echo "unsupported CPU: $(uname -m)"; exit 1 ;;
esac

need() { command -v "$1" >/dev/null 2>&1 || { echo "missing '$1' - install it (apt/apk/dnf) and rerun"; exit 1; }; }
need curl; need tar; need python3

mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/models" "$INSTALL_DIR/state"
if [ ! -x "$INSTALL_DIR/bin/llama-server" ]; then
  echo "downloading llama.cpp $LLAMA_CPP_TAG ($PKG)"
  curl -fL "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP_TAG/llama-$LLAMA_CPP_TAG-bin-$PKG.tar.gz" \
    | tar xz -C "$INSTALL_DIR/bin" --strip-components=1
fi
if ! LD_LIBRARY_PATH="$INSTALL_DIR/bin" "$INSTALL_DIR/bin/llama-server" --version >/dev/null 2>&1; then
  echo "llama-server does not run here (old glibc?). Build from source instead:"
  echo "  git clone --depth 1 -b $LLAMA_CPP_TAG https://github.com/ggml-org/llama.cpp && cd llama.cpp"
  echo "  cmake -B build -DLLAMA_CURL=OFF && cmake --build build -j --target llama-server"
  echo "  cp build/bin/llama-server $INSTALL_DIR/bin/"
  exit 1
fi

cp "$SRC/serve/start.sh" "$SRC/serve/proxy.py" "$SRC/serve/agent_tools.json" "$SRC/serve/browser_tool.py" "$INSTALL_DIR/"
cp "$SRC/templates/chat_template.jinja" "$INSTALL_DIR/chat_template.jinja"
cp "$SRC/templates/chat_template_v2.jinja" "$INSTALL_DIR/chat_template_v2.jinja"
TEMPLATE_FILE="$INSTALL_DIR/chat_template.jinja"
# v2 GGUF or any vision projector -> v2 template (images, /think, Crystal system prompt)
if [ -n "${MMPROJ_GGUF:-}${MMPROJ_FILE:-}" ] || [[ "${MODEL_GGUF:-}" == crystal-v2* ]]; then
  TEMPLATE_FILE="$INSTALL_DIR/chat_template_v2.jinja"
fi
chmod +x "$INSTALL_DIR/start.sh"
python3 -c "import huggingface_hub" 2>/dev/null || \
  pip3 install --user -q huggingface_hub 2>/dev/null || \
  pip3 install --user -q --break-system-packages huggingface_hub 2>/dev/null || \
  echo "note: huggingface_hub not installed - only needed for pushing chat logs (LOG_CONVERSATIONS=1)"

umask 077
cat > "$INSTALL_DIR/dark.env" <<EOF
PORT=$PORT
MODEL_REPO=${MODEL_REPO:-}
MODEL_FILE=${MODEL_FILE:-}
MODEL_GGUF=${MODEL_GGUF:-dark-Q4_K_M.gguf}
MODEL_DIR=$INSTALL_DIR/models
DATA_DIR=$INSTALL_DIR/state
LLAMA_SERVER=$INSTALL_DIR/bin/llama-server
LD_LIBRARY_PATH=$INSTALL_DIR/bin
CHAT_TEMPLATE_FILE=$TEMPLATE_FILE
MMPROJ_FILE=${MMPROJ_FILE:-}
MMPROJ_GGUF=${MMPROJ_GGUF:-}
API_KEY=$API_KEY
CTX_SIZE=${CTX_SIZE:-auto}
KV_TYPE=${KV_TYPE:-q8_0}
VERIFY_DEFAULT=${VERIFY_DEFAULT:-0}
MEMORY=${MEMORY:-0}
LOG_CONVERSATIONS=${LOG_CONVERSATIONS:-0}
FEEDBACK_REPO=${FEEDBACK_REPO:-}
HF_TOKEN=${HF_TOKEN:-}
EOF
umask 022

cat > "$INSTALL_DIR/run.sh" <<EOF
#!/usr/bin/env bash
cd "$INSTALL_DIR" && exec ./start.sh
EOF
cat > "$INSTALL_DIR/update.sh" <<EOF
#!/usr/bin/env bash
# Pull the newest GGUF from the model repo and restart.
. "$INSTALL_DIR/dark.env"
rm -f "$INSTALL_DIR/models/\${MODEL_GGUF:-dark-Q4_K_M.gguf}"
[ -n "\${MMPROJ_GGUF:-}" ] && rm -f "$INSTALL_DIR/models/\$MMPROJ_GGUF"
if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files dark.service >/dev/null 2>&1; then
  sudo systemctl restart dark
else
  pkill -f "$INSTALL_DIR/start.sh" || true; sleep 2
  nohup "$INSTALL_DIR/run.sh" >> "$INSTALL_DIR/dark.log" 2>&1 &
fi
EOF
chmod +x "$INSTALL_DIR/run.sh" "$INSTALL_DIR/update.sh"

# Start: systemd when we can use it, otherwise nohup (containers like Altare sandboxes have no systemd).
if [ "$(id -u)" = "0" ] && command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  cat > /etc/systemd/system/dark.service <<EOF
[Unit]
Description=Dark API (llama.cpp + proxy)
After=network-online.target
[Service]
ExecStart=$INSTALL_DIR/run.sh
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload && systemctl enable --now dark
  echo "started with systemd: journalctl -u dark -f"
else
  nohup "$INSTALL_DIR/run.sh" >> "$INSTALL_DIR/dark.log" 2>&1 &
  echo "started in the background: tail -f $INSTALL_DIR/dark.log"
fi

if [ "${TUNNEL:-0}" = "1" ]; then
  case "$PKG" in ubuntu-x64) CF=cloudflared-linux-amd64 ;; *) CF=cloudflared-linux-arm64 ;; esac
  [ -x "$INSTALL_DIR/bin/cloudflared" ] || curl -fL -o "$INSTALL_DIR/bin/cloudflared" \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/$CF" && chmod +x "$INSTALL_DIR/bin/cloudflared"
  nohup "$INSTALL_DIR/bin/cloudflared" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$INSTALL_DIR/tunnel.log" 2>&1 &
  sleep 8
  echo "public URL: $(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$INSTALL_DIR/tunnel.log" | head -1)/v1  (changes on every restart)"
fi

echo
echo "Base URL : http://<server-ip>:$PORT/v1   model: dark"
echo "API key  : $API_KEY   (saved in $INSTALL_DIR/dark.env)"
echo "Test     : curl http://127.0.0.1:$PORT/v1/models -H 'Authorization: Bearer $API_KEY'"
