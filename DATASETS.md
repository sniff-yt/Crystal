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
