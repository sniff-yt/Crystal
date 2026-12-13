---
title: Dark API
emoji: 🌑
colorFrom: gray
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: OpenAI-compatible API for the Dark model (llama.cpp, CPU)
---

# Dark API

OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) for the Dark model, served by llama.cpp on CPU.

- Base URL: `https://<this-space-subdomain>.hf.space/v1`
- Model name: `dark`
- Auth: `Authorization: Bearer <API_KEY>` (set as a Space secret)

This Space is deployed by `.github/workflows/deploy-space.yml` in the GitHub repo. Settings live in Space
variables/secrets: `MODEL_REPO`, `API_KEY` (secret), optional `HF_TOKEN` (secret, private model / logging),
`VERIFY_DEFAULT`, `MEMORY`, `LOG_CONVERSATIONS`, `FEEDBACK_REPO`, `CTX_SIZE`.

Free CPU Spaces sleep when unused; the first request after a sleep waits for the model to download and load.
