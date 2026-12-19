# Weixi Lin

I'm a master's student at Northwestern Polytechnical University. I work on distributed training, LLM and multimodal inference, and RL post-training. Lately I've been working on how rollout, training, and reward scoring share hardware, and how inference engines move and recover KV cache state.

I'm a [verl-omni committer](https://github.com/verl-project/verl-omni/blob/main/docs/community/governance.md#active-committers), working on the trainer, rollout and agent loop, and reward system. I'm also a member of the [Router Models & Inference Runtime working group](https://vllm-sr.ai/community/work-groups/) in vLLM Semantic Router.

## Selected merged contributions

- **verl-omni:** Added asynchronous diffusion rollout and training on shared GPUs ([#742](https://github.com/verl-project/verl-omni/pull/742)), per-sample named reward streaming ([#730](https://github.com/verl-project/verl-omni/pull/730)), and safe rollout recovery after synchronous validation ([#929](https://github.com/verl-project/verl-omni/pull/929)). Added audio support to shared reward managers ([#920](https://github.com/verl-project/verl-omni/pull/920)) and opt-in FSDP2 reward model support ([#855](https://github.com/verl-project/verl-omni/pull/855)).
- **vLLM-Omni and SGLang-Omni:** Preserved Qwen3-Omni audio embedding precision and added remote SeedVR2 restoration to ComfyUI ([#8327](https://github.com/vllm-project/vllm-omni/pull/8327), [#8505](https://github.com/vllm-project/vllm-omni/pull/8505)); made decode-side KV reservation rollback atomic and updated PersonaPlex caller history incrementally ([#4384](https://github.com/sgl-project/sglang-omni/pull/4384), [#3103](https://github.com/sgl-project/sglang-omni/pull/3103)).
- **Megatron-LM and Transformer Engine:** Fixed FSDP parameter prefetching during evaluation, added coverage for partial activation offload ([#9372](https://github.com/NVIDIA/Megatron-LM/pull/9372), [#8243](https://github.com/NVIDIA/Megatron-LM/pull/8243)), and fixed CUDA Graph state cleanup after warmup failures ([#3862](https://github.com/NVIDIA/TransformerEngine/pull/3862)).
- **NeMo RL and UniRL:** Added SingleController coverage for asynchronous Megatron LoRA GRPO, including a check that rollout uses updated weights after refit ([#5466](https://github.com/NVIDIA-NeMo/RL/pull/5466), [#5467](https://github.com/NVIDIA-NeMo/RL/pull/5467)); made Wan2.1 denoising noise reproducible by sample across microbatches ([#652](https://github.com/Tencent-Hunyuan/UniRL/pull/652)).
- **vLLM Semantic Router and Roller:** Added circuit breaking for System One signal failover ([#8166](https://github.com/vllm-project/semantic-router/pull/8166)), and native Pi session import and verified per-call SFT export ([#192](https://github.com/Valen-Team/Roller/pull/192), [#193](https://github.com/Valen-Team/Roller/pull/193)).

<details>
<summary>More merged work</summary>

- **verl-omni:** CPU placement for native reward models, named rewards in the SD3.5 OCR recipe, and reward ordering through the actor update ([#694](https://github.com/verl-project/verl-omni/pull/694), [#695](https://github.com/verl-project/verl-omni/pull/695), [#930](https://github.com/verl-project/verl-omni/pull/930)).
- **Roller:** Offline Pi session cookbook and fixtures ([#220](https://github.com/Valen-Team/Roller/pull/220), [#223](https://github.com/Valen-Team/Roller/pull/223)).
- **llm-d-async:** Upgraded the Kubernetes Gateway API Inference Extension ([#558](https://github.com/llm-d/llm-d-async/pull/558)).

</details>

## What I'm working on now

- **vLLM:** NIXL KV transfers for disaggregated serving: draining in-flight WRITEs at shutdown, retrying preparation without reposting WRITEs, and profiling writer delay ([#74684](https://github.com/vllm-project/vllm/pull/74684), [#75607](https://github.com/vllm-project/vllm/pull/75607), [#75609](https://github.com/vllm-project/vllm/pull/75609)). Also working on multimodal cache boundaries for hybrid Mamba models ([#56818](https://github.com/vllm-project/vllm/pull/56818)).
- **verl-omni:** Streaming engine-backed rewards on dedicated resource pools ([#1086](https://github.com/verl-project/verl-omni/pull/1086)), and a separate series for FSDP2 reward replicas, CLIPScore, CPU/Gloo, and acceptance coverage ([#859](https://github.com/verl-project/verl-omni/pull/859), [#860](https://github.com/verl-project/verl-omni/pull/860), [#861](https://github.com/verl-project/verl-omni/pull/861), [#862](https://github.com/verl-project/verl-omni/pull/862)).
- **Megatron-LM and Model Optimizer:** GDN/GDN2 activation offloading ([#7908](https://github.com/NVIDIA/Megatron-LM/pull/7908), [#9712](https://github.com/NVIDIA/Megatron-LM/pull/9712)) and streaming teacher features from vLLM for EAGLE3 fine-tuning ([Model Optimizer #3473](https://github.com/NVIDIA/Model-Optimizer/pull/3473), [Megatron-LM #9550](https://github.com/NVIDIA/Megatron-LM/pull/9550)).
- **vLLM Router:** HTTP and prefill/decode metrics, plus opt-in generation canaries for idle workers ([#644](https://github.com/vllm-project/router/pull/644), [#645](https://github.com/vllm-project/router/pull/645)).

<details>
<summary>Other open work</summary>

- **vLLM and vLLM Ascend:** Speculative decoding, GDN, and hybrid SSM prefill ([#72966](https://github.com/vllm-project/vllm/pull/72966), [#72968](https://github.com/vllm-project/vllm/pull/72968), [#72969](https://github.com/vllm-project/vllm/pull/72969)); Ascend MoE, KDA, Mamba, and sampling kernels ([#25247](https://github.com/vllm-project/vllm-ascend/pull/25247), [#25427](https://github.com/vllm-project/vllm-ascend/pull/25427), [#25428](https://github.com/vllm-project/vllm-ascend/pull/25428), [#25429](https://github.com/vllm-project/vllm-ascend/pull/25429)).
- **vLLM-Omni and SGLang-Omni:** Stepwise SD3 denoising and diffusion LoRA state handling ([#10864](https://github.com/vllm-project/vllm-omni/pull/10864), [#10938](https://github.com/vllm-project/vllm-omni/pull/10938)); DFlash KV transfer across prefill and decode, and DFlash support for Fun-ASR-Nano ([#4388](https://github.com/sgl-project/sglang-omni/pull/4388), [#4466](https://github.com/sgl-project/sglang-omni/pull/4466)).
- **Megatron-LM and NVIDIA recsys-examples:** Native FSDP2 checkpoint projections and CUDA Graph/offload follow-ups ([#9374](https://github.com/NVIDIA/Megatron-LM/pull/9374), [#8308](https://github.com/NVIDIA/Megatron-LM/pull/8308), [#8543](https://github.com/NVIDIA/Megatron-LM/pull/8543)); DynamicEmb row-wise lookup and cache recovery ([#560](https://github.com/NVIDIA/recsys-examples/pull/560), [#588](https://github.com/NVIDIA/recsys-examples/pull/588), [#563](https://github.com/NVIDIA/recsys-examples/pull/563), [#587](https://github.com/NVIDIA/recsys-examples/pull/587)).
- **NeMo RL and UniRL:** Reward-side KL for GRPO/GDPO ([NeMo RL #5646](https://github.com/NVIDIA-NeMo/RL/pull/5646)) and a Wan2.1 on-policy distillation recipe ([UniRL #651](https://github.com/Tencent-Hunyuan/UniRL/pull/651)).
- **llm-d and Mooncake:** [Shared latency feature schema](https://github.com/llm-d/llm-d-router/issues/4218) and [multimodal and agent-state disaggregation](https://github.com/kvcache-ai/Mooncake/pull/2836).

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
