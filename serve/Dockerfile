# Dark API: llama-server (CPU) + OpenAI-compatible proxy.
# Build from the repo root:  docker build -f serve/Dockerfile -t dark-api .
# Run:  docker run -p 7860:7860 -e MODEL_REPO=<you>/dark-model -e API_KEY=<secret> dark-api
# Crystal v2 (vision): add -e MODEL_GGUF=crystal-v2-Q4_K_M.gguf -e MMPROJ_GGUF=crystal-v2-mmproj-f16.gguf
#                          -e CHAT_TEMPLATE_FILE=/app/dark/chat_template_v2.jinja
FROM ghcr.io/ggml-org/llama.cpp:server

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates curl \
 && pip3 install --no-cache-dir --break-system-packages "huggingface_hub>=0.24" \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/dark
COPY serve/start.sh serve/proxy.py serve/agent_tools.json /app/dark/
COPY templates/chat_template.jinja templates/chat_template_v2.jinja /app/dark/
RUN chmod +x /app/dark/start.sh \
 && mkdir -p /data && chmod 777 /data

# HF Spaces run the container as uid 1000 with no persistent disk: keep everything writable in /data.
ENV PORT=7860 \
    LLAMA_SERVER=/app/llama-server \
    MODEL_DIR=/data/models \
    DATA_DIR=/data/state \
    HOME=/data \
    MODEL_GGUF=dark-Q4_K_M.gguf \
    CTX_SIZE=auto \
    KV_TYPE=q8_0 \
    CHAT_TEMPLATE_FILE=/app/dark/chat_template.jinja

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD curl -fs http://localhost:${PORT}/health || exit 1
ENTRYPOINT ["/app/dark/start.sh"]
