# Weixi Lin

I’m a master’s student at Northwestern Polytechnical University. I work on distributed training and inference systems, particularly where they come together in reinforcement learning.

Much of my work happens in open source. I’m a [verl-omni committer](https://github.com/verl-project/verl-omni/blob/main/docs/community/governance.md#active-committers), working on trainer, rollout, and reward systems, and a member of the [Router Models & Inference Runtime working group](https://vllm-sr.ai/community/work-groups/) in vLLM Semantic Router.

## What I'm working on now

- **MAGI-2 post-training (verl-omni):** Leading the [Stage 1a OmniNFT integration](https://github.com/verl-project/verl-omni/issues/1244) for MAGI-2 482B, including FSDP2 sharded loading, a differentiable audio-video transformer, native sequence-parallel rollout, and named LoRA checkpoint safety ([#1257](https://github.com/verl-project/verl-omni/pull/1257), [#1259](https://github.com/verl-project/verl-omni/pull/1259), [#1255](https://github.com/verl-project/verl-omni/pull/1255), [#1260](https://github.com/verl-project/verl-omni/pull/1260)). Also exploring lower activation workspace in vLLM-Omni's MAGI-2 PostAdapter ([draft #13427](https://github.com/vllm-project/vllm-omni/pull/13427)).
- **vLLM:** KV transfer reliability and profiling for disaggregated inference ([#74684](https://github.com/vllm-project/vllm/pull/74684), [#75607](https://github.com/vllm-project/vllm/pull/75607), [#75609](https://github.com/vllm-project/vllm/pull/75609)), multimodal prefix caching for Mamba hybrids ([#56818](https://github.com/vllm-project/vllm/pull/56818)), and dynamic speculative decoding ([#72966](https://github.com/vllm-project/vllm/pull/72966)).
- **SGLang HiSim:** Shared L3 KV cache simulation, multi-instance serving, and cache lifecycle modeling ([#62164](https://github.com/sgl-project/sglang/pull/62164), [#62178](https://github.com/sgl-project/sglang/pull/62178), [#62457](https://github.com/sgl-project/sglang/pull/62457), [#62464](https://github.com/sgl-project/sglang/pull/62464)).
- **NVIDIA Megatron-LM and Model Optimizer:** GDN/GDN2 activation offloading ([#7908](https://github.com/NVIDIA/Megatron-LM/pull/7908), [#9712](https://github.com/NVIDIA/Megatron-LM/pull/9712)) and streaming teacher features from vLLM for EAGLE3 fine-tuning ([Model Optimizer #3473](https://github.com/NVIDIA/Model-Optimizer/pull/3473), [Megatron-LM #9550](https://github.com/NVIDIA/Megatron-LM/pull/9550)).
- **vLLM Router and llm-d:** Request lifecycle and P/D handoff metrics ([#644](https://github.com/vllm-project/router/pull/644), [#778](https://github.com/vllm-project/router/pull/778), [#781](https://github.com/vllm-project/router/pull/781)) and a shared latency prediction protocol ([#4222](https://github.com/llm-d/llm-d-router/pull/4222), [#119](https://github.com/llm-d/llm-d-latency-predictor/pull/119)).

<details>
<summary>Other ongoing contributions</summary>

- **verl-omni:** CPU/Gloo reward sharding and real GPU replica acceptance ([#861](https://github.com/verl-project/verl-omni/pull/861), [#862](https://github.com/verl-project/verl-omni/pull/862)).
- **vLLM-Omni / SGLang-Omni:** Stepwise diffusion denoising, LoRA state handling, and ASR/speculative decoding across prefill/decode ([vLLM-Omni #10864](https://github.com/vllm-project/vllm-omni/pull/10864), [#10938](https://github.com/vllm-project/vllm-omni/pull/10938), [SGLang-Omni #4388](https://github.com/sgl-project/sglang-omni/pull/4388), [#4466](https://github.com/sgl-project/sglang-omni/pull/4466)).
- **vLLM Ascend / SGLang-Omni:** MoE, KDA, Mamba and sampling kernels on Ascend ([#25247](https://github.com/vllm-project/vllm-ascend/pull/25247), [#25427](https://github.com/vllm-project/vllm-ascend/pull/25427), [#25428](https://github.com/vllm-project/vllm-ascend/pull/25428), [#25429](https://github.com/vllm-project/vllm-ascend/pull/25429)), ELLSA 2 motion generation ([#5906](https://github.com/sgl-project/sglang-omni/pull/5906)), and ROCm speech inference ([#5984](https://github.com/sgl-project/sglang-omni/pull/5984), [#5985](https://github.com/sgl-project/sglang-omni/pull/5985), [#5986](https://github.com/sgl-project/sglang-omni/pull/5986)).
- **Megatron-LM / NVIDIA recsys-examples:** Native FSDP2 checkpoint projections and CUDA Graph/offload follow-ups ([#9374](https://github.com/NVIDIA/Megatron-LM/pull/9374), [#8308](https://github.com/NVIDIA/Megatron-LM/pull/8308), [#8543](https://github.com/NVIDIA/Megatron-LM/pull/8543)); DynamicEmb row-wise lookup and cache recovery ([#560](https://github.com/NVIDIA/recsys-examples/pull/560), [#588](https://github.com/NVIDIA/recsys-examples/pull/588), [#563](https://github.com/NVIDIA/recsys-examples/pull/563), [#587](https://github.com/NVIDIA/recsys-examples/pull/587)).
- **NeMo RL / UniRL / Mooncake:** Reward-side KL and Wan2.1 on-policy distillation ([NeMo RL #5646](https://github.com/NVIDIA-NeMo/RL/pull/5646), [UniRL #651](https://github.com/Tencent-Hunyuan/UniRL/pull/651)); multimodal and agent-state disaggregation ([#2836](https://github.com/kvcache-ai/Mooncake/pull/2836)).

</details>

## Selected merged contributions

- **verl-omni:** Asynchronous diffusion rollout and training on shared GPUs ([#742](https://github.com/verl-project/verl-omni/pull/742)); per-sample named reward streaming ([#730](https://github.com/verl-project/verl-omni/pull/730), [#1086](https://github.com/verl-project/verl-omni/pull/1086)); safe rollout recovery after validation ([#929](https://github.com/verl-project/verl-omni/pull/929)); FSDP2 reward models, audio input, single-node reward replicas, and native CLIPScore ([#855](https://github.com/verl-project/verl-omni/pull/855), [#920](https://github.com/verl-project/verl-omni/pull/920), [#859](https://github.com/verl-project/verl-omni/pull/859), [#860](https://github.com/verl-project/verl-omni/pull/860)).
- **vLLM-Omni / SGLang-Omni:** Qwen3-Omni audio embedding precision and remote SeedVR2 restoration ([#8327](https://github.com/vllm-project/vllm-omni/pull/8327), [#8505](https://github.com/vllm-project/vllm-omni/pull/8505)); atomic decode-side KV reservation rollback, incremental PersonaPlex caller history, and SGLive cross-tab routing ([#4384](https://github.com/sgl-project/sglang-omni/pull/4384), [#3103](https://github.com/sgl-project/sglang-omni/pull/3103), [#5700](https://github.com/sgl-project/sglang-omni/pull/5700)).
- **Megatron-LM / Transformer Engine:** FSDP evaluation prefetch fix, partial activation offload test coverage, and CUDA Graph cleanup after warmup failures ([#9372](https://github.com/NVIDIA/Megatron-LM/pull/9372), [#8243](https://github.com/NVIDIA/Megatron-LM/pull/8243), [#3862](https://github.com/NVIDIA/TransformerEngine/pull/3862)).
- **NeMo RL / UniRL:** SingleController coverage for asynchronous Megatron LoRA GRPO and post-refit policy freshness ([#5466](https://github.com/NVIDIA-NeMo/RL/pull/5466), [#5467](https://github.com/NVIDIA-NeMo/RL/pull/5467)); sample-based denoising RNG for Wan2.1 ([#652](https://github.com/Tencent-Hunyuan/UniRL/pull/652)).
- **RL-Kernel:** Colocated weight-refit guards and routing replay, matched-run benchmark infrastructure, and isolated MTP evaluation for Qwen4-35B-A3B ([#1119](https://github.com/RL-Align/RL-Kernel/pull/1119), [#1120](https://github.com/RL-Align/RL-Kernel/pull/1120), [#1122](https://github.com/RL-Align/RL-Kernel/pull/1122); merged into the model's test branch).
- **vLLM Router / Semantic Router / Roller:** Idle-worker generation canaries ([#645](https://github.com/vllm-project/router/pull/645)), circuit breaking for System One ([#8166](https://github.com/vllm-project/semantic-router/pull/8166)), and native Pi session import and verified per-call SFT export ([#192](https://github.com/Valen-Team/Roller/pull/192), [#193](https://github.com/Valen-Team/Roller/pull/193)).

I also review vLLM changes around KV transfer and cache correctness, including [encoder-cache cancellation](https://github.com/vllm-project/vllm/pull/77913#discussion_r5058441677) and [partial Mooncake fan-out failures](https://github.com/vllm-project/vllm/pull/77829#discussion_r5055316911).

<details>
<summary>More merged work</summary>

- **verl-omni:** CPU placement for native reward models, named rewards in the SD3.5 OCR recipe, and reward ordering through the actor update ([#694](https://github.com/verl-project/verl-omni/pull/694), [#695](https://github.com/verl-project/verl-omni/pull/695), [#930](https://github.com/verl-project/verl-omni/pull/930)).
- **Relax:** GDN context-parallel regression efficiency and safe chat-template caching ([#1283](https://github.com/redai-studio/Relax/pull/1283), [#1282](https://github.com/redai-studio/Relax/pull/1282)).
- **OpenDirector:** Local-model preflight and deployment status ([#1351](https://github.com/ThinkFlowLab/OpenDirector/pull/1351)).
- **Roller:** Offline Pi session cookbook and fixtures ([#220](https://github.com/Valen-Team/Roller/pull/220), [#223](https://github.com/Valen-Team/Roller/pull/223)).
- **llm-d-async:** Upgraded the Kubernetes Gateway API Inference Extension ([#558](https://github.com/llm-d/llm-d-async/pull/558)).

</details>

[All public upstream PRs](https://github.com/search?q=author%3AWEIXILIN0307+is%3Apr+-user%3AWEIXILIN0307+is%3Apublic&type=pullrequests)

## Projects

- **[MiniCPM-o on Ascend](https://github.com/WEIXILIN0307/llama.cpp-omni/tree/feat/ascend-cann):** Dual-NPU multimodal inference on Ascend with CPU/NPU overlap, custom CANN ops, graph execution, and W8A8 quantization.
- **[Qwen3-VL-2B Inference](https://github.com/WEIXILIN0307/AICASGC):** KV cache reuse, projection fusion, Triton kernels, and CUDA Graphs for low-latency VLM serving.
- **[MetaX C500 Kernels](https://github.com/WEIXILIN0307/TileOPs-Metax/tree/feat/quant-per-channel-cast-fused):** Fused quantization kernels in TileLang with profiling and numerical checks.

Mostly Python, PyTorch, CUDA, Triton, TileLang, CANN/AscendC, and some Rust.

## Competitions

- **MiniCPM × Ascend Inference Optimization Challenge:** 5th on the public leaderboard
- **IEEE AICAS 2026 Grand Challenge:** 7th place
- **CCF Open Source Innovation Competition:** Third Prize, Mooncake KVCache
- **MetaX Open Source Talent Camp:** Best Engineering Practice Award

## Education

- **Northwestern Polytechnical University:** Master's in Computer Technology, 2025–present
- **Shaanxi Normal University:** Bachelor's in Software Engineering, 2021–2025

Open to AI systems and LLM inference internships: [weixilin307@gmail.com](mailto:weixilin307@gmail.com).
