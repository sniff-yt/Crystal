# Dataset attributions

Dark's LoRA is trained on samples from these datasets (licenses as listed on each Hugging Face page, checked Dec 2026).
Only small, capped, shuffled subsets are used; see `SOURCES` in `kaggle/train.py`.

| Dataset | License | Attribution |
|---|---|---|
| SWE-bench/SWE-smith-trajectories | MIT | Yang et al., "SWE-smith: Scaling Data for Software Engineering Agents" |
| Agent-Ark/Toucan-1.5M | Apache-2.0 | Agent-Ark, "Toucan: Synthesizing 1.5M Tool-Agentic Data from Real-World MCP Environments" |
| Team-ACE/ToolACE | Apache-2.0 | Liu et al., "ToolACE: Winning the Points of LLM Function Calling" |
| NousResearch/hermes-function-calling-v1 | Apache-2.0 | Nous Research |
| nvidia/When2Call | CC-BY-4.0 | © NVIDIA, "When2Call: When (not) to Call Tools", https://creativecommons.org/licenses/by/4.0/ - converted to chat format, subsampled |
| m-a-p/Code-Feedback | Apache-2.0 | Zheng et al., "OpenCodeInterpreter" |
| nvidia/OpenCodeInstruct | CC-BY-4.0 | © NVIDIA, "OpenCodeInstruct", https://creativecommons.org/licenses/by/4.0/ - filtered to average_test_score ≥ 0.9, subsampled |
| ise-uiuc/Magicoder-OSS-Instruct-75K | MIT | Wei et al., "Magicoder: Empowering Code Generation with OSS-Instruct" |
| bigcode/self-oss-instruct-sc2-exec-filter-50k | ODC-BY | BigCode, "StarCoder2-Instruct / SelfCodeAlign" - Open Data Commons Attribution License |
| m-a-p/CodeFeedback-Filtered-Instruction | Apache-2.0 | Zheng et al., "OpenCodeInterpreter" |
| open-thoughts/OpenThoughts-114k | Apache-2.0 | OpenThoughts team |
| HuggingFaceTB/smoltalk (smol-magpie-ultra subset only) | Apache-2.0 | Hugging Face, "SmolLM2" |
| CompendiumLabs/bge-small-en-v1.5-gguf (serving, memory embeddings) | MIT | BAAI bge-small-en-v1.5 |

Base model: Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0), © Qwen team, Alibaba Cloud.

## Crystal v2 (vision + agent) - `kaggle/train_v2.py`

Licenses re-checked on each Hugging Face page on 2026-12-16. Row counts are caps; the real counts per run are in
`mix_stats.json` next to the GGUF. No X/Twitter data.

v2 reuses the v1 text sources above at 0.55x their caps (OpenThoughts at 0.72x, each with a `/think` switch added
to the prompt), plus:

| Dataset | License | Used for | Rows (cap) | Attribution / notes |
|---|---|---|---:|---|
| Qwen/Qwen3-VL-4B-Instruct (via unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit) | Apache-2.0 | base model | - | © Qwen team, Alibaba Cloud |
| allenai/CoSyn-point | ODC-BY-1.0 | pointing/grounding on rendered docs, charts and app screens (`point_2d`, 0-1000); the HTMLScreenPipeline screens also become `browser_screenshot` -> `browser_click(x,y)` trajectories | 1,800 + 1,200 | Yang et al., "Scaling Text-Rich Image Understanding via Code-Guided Synthetic Multimodal Data Generation" (CoSyn), Ai2. Card note: images come from code written by Claude and questions from GPT-4o-mini, subject to those providers' terms |
| allenai/pixmo-docs (charts, tables, other) | ODC-BY-1.0 | document/chart/table QA | 650 + 550 + 450 | Ai2 (PixMo / Molmo). Same third-party-terms note as CoSyn |
| HuggingFaceM4/WebSight (v0.2) | CC-BY-4.0 | screenshot -> HTML | 650 | Laurençon et al., "Unlocking the conversion of Web Screenshots into HTML Code with the WebSight Dataset", https://creativecommons.org/licenses/by/4.0/ - subsampled, wrapped as chat |
| HuggingFaceM4/Docmatix (single-page rows) | MIT | document QA / OCR | 650 | Hugging Face, "Building and better understanding vision-language models" (Docmatix) |
| osunlp/Mind2Web (train split, 6 of 11 files) | CC-BY-4.0 | real-website browser trajectories, rewritten as `browser_screenshot` / `browser_click(element)` / `browser_type` calls with element lists; `confirm` inserted before submit/pay/book/sign-in clicks | 700 | Deng et al., "Mind2Web: Towards a Generalist Agent for the Web", https://creativecommons.org/licenses/by/4.0/ - converted and subsampled |
| google-research-datasets/mbpp (train/validation/prompt splits; test split NOT used) | CC-BY-4.0 | code -> `run_code` tests -> read error -> fix -> rerun loops (outputs from really running the code; bugs are injected mutations) | with OCI below: 1,300 | Austin et al., "Program Synthesis with Large Language Models", https://creativecommons.org/licenses/by/4.0/ - modified |
| nvidia/OpenCodeInstruct (items with all unit tests passing) | CC-BY-4.0 | same code-test loops | (shared cap) | © NVIDIA, https://creativecommons.org/licenses/by/4.0/ - modified |
| generated in `train_v2.py` | Apache-2.0 | arithmetic with `run_code` (real outputs) and shown work; browser form filling with `ask_user` for missing fields and `confirm` before submit/pay/account actions | 600 + 550 | this repo |
| `data/crystal_v2_core.jsonl` (x3) | Apache-2.0 | benign requests that sound scary (answered), real harmful requests (still refused), Crystal identity, `/think` toggle | 46 | this repo |

Checked and NOT used:
- agent-studio/GroundUI-18K (MIT) - its card says it is a test set and must not be used for training.
- osunlp/Multimodal-Mind2Web - OpenRAIL (use restrictions), not on the allowed list.
- osunlp/UGround-V1-Data - CC-BY-NC-SA-4.0 (non-commercial).
- ChartQA (ahmed-masry / HuggingFaceM4) - GPL-3.0.
- agentsea/wave-ui(-25k), showlab/ShowUI-web/desktop, mlfoundations/Click-100k, smolagents/aguvis-stage-1/2, HuggingFaceM4/the_cauldron - no license on the dataset card (or mixed per-subset licenses).
- OS-Copilot/OS-Atlas-data (Apache-2.0), xlangai/AgentNet (MIT), xlangai/aguvis-stage1/2 (Apache-2.0) - permissive cards, but images ship as multi-GB zip archives (not streamable on Kaggle in the time budget) and they re-package sub-datasets whose own licenses vary. Candidates for a later run.
- ritzzai/GUI-R1 (MIT card) - re-packages other GUI datasets with their own licenses.
- OS-Copilot/ScreenSpot-v2, Hcompany/WebClick - evaluation benchmarks; kept out so they stay usable for testing.
