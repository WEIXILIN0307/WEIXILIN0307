# Weixi Lin

Master's student at Northwestern Polytechnical University (NWPU) and committer on [verl-omni](https://github.com/verl-project/verl-omni/blob/main/docs/community/governance.md#active-committers) (trainer, rollout/agent loop, and reward system).

I spend most of my time on distributed training, multimodal and LLM inference, and RL post-training: GPU memory sharing across rollout and training, activation offloading, CUDA Graphs, and prefill/decode serving. Open to AI systems and LLM inference internships: [weixilin307@gmail.com](mailto:weixilin307@gmail.com).

## Open source

### Merged

- **verl-omni:** colocated async diffusion rollout and training on shared GPUs ([#742](https://github.com/verl-project/verl-omni/pull/742)), audio inputs in shared reward managers ([#920](https://github.com/verl-project/verl-omni/pull/920)), opt-in FSDP2 sharding for PickScore ([#855](https://github.com/verl-project/verl-omni/pull/855)), CPU placement for native reward models ([#694](https://github.com/verl-project/verl-omni/pull/694)), and named rewards in the SD3.5 OCR recipe ([#695](https://github.com/verl-project/verl-omni/pull/695)).
- **Megatron-LM & Transformer Engine:** disabled FSDP parameter prefetching during eval forwards ([Megatron-LM #9372](https://github.com/NVIDIA/Megatron-LM/pull/9372)), added activation-offload microbatch fraction tests ([Megatron-LM #8243](https://github.com/NVIDIA/Megatron-LM/pull/8243)), and cleaned up leaked CUDA Graph capture state after warmup failures ([TE #3862](https://github.com/NVIDIA/TransformerEngine/pull/3862)).
- **SGLang-Omni:** atomic rollback for decode-side KV reservations ([#4384](https://github.com/sgl-project/sglang-omni/pull/4384)) and incremental caller-history updates in PersonaPlex ([#3103](https://github.com/sgl-project/sglang-omni/pull/3103)).
- **vLLM-Omni:** Qwen3-Omni Code2Wav embedding dtype preservation ([#8327](https://github.com/vllm-project/vllm-omni/pull/8327)) and remote SeedVR2 restoration for ComfyUI ([#8505](https://github.com/vllm-project/vllm-omni/pull/8505)).
- **Roller:** native Pi session import ([#192](https://github.com/Valen-Team/Roller/pull/192)), verified per-call SFT export ([#193](https://github.com/Valen-Team/Roller/pull/193)), and an offline cookbook with fixtures ([#220](https://github.com/Valen-Team/Roller/pull/220), [#223](https://github.com/Valen-Team/Roller/pull/223)).
- **NeMo-RL, UniRL & llm-d-async:** async Megatron LoRA GRPO coverage in SingleController ([NeMo-RL #5466](https://github.com/NVIDIA-NeMo/RL/pull/5466)), sample-seeded Wan2.1 denoising noise across microbatches ([UniRL #652](https://github.com/Tencent-Hunyuan/UniRL/pull/652)), and Kubernetes Inference Extension v1.6.2 upgrade ([llm-d-async #558](https://github.com/llm-d/llm-d-async/pull/558)).

### In progress

- **verl-omni:** per-sample reward streaming ([#730](https://github.com/verl-project/verl-omni/pull/730)) and safe rollout recovery after sync validation scoring ([#929](https://github.com/verl-project/verl-omni/pull/929)).
- **Megatron-LM & Model Optimizer:** GDN/GDN2 recurrence activation offloading ([#7908](https://github.com/NVIDIA/Megatron-LM/pull/7908), [#9712](https://github.com/NVIDIA/Megatron-LM/pull/9712)) and EAGLE3 teacher-feature streaming from vLLM ([RFC #3474](https://github.com/NVIDIA/Model-Optimizer/issues/3474), [Model-Optimizer #3473](https://github.com/NVIDIA/Model-Optimizer/pull/3473), [Megatron-LM #9550](https://github.com/NVIDIA/Megatron-LM/pull/9550)).
- **vLLM & vLLM-Ascend:** hybrid SSM prefill chunking, zero-sync GDN prefill state, and speculative decoding fixes in vLLM ([#72966](https://github.com/vllm-project/vllm/pull/72966), [#72968](https://github.com/vllm-project/vllm/pull/72968), [#72969](https://github.com/vllm-project/vllm/pull/72969)); Ascend NPU Triton/MoE/Mamba/KDA/SpecDecode kernel optimizations in `vllm-ascend` ([#25247](https://github.com/vllm-project/vllm-ascend/pull/25247), [#25427](https://github.com/vllm-project/vllm-ascend/pull/25427), [#25428](https://github.com/vllm-project/vllm-ascend/pull/25428), [#25429](https://github.com/vllm-project/vllm-ascend/pull/25429)).
- **vLLM-Omni & Router:** stepwise SD3 denoising and same-policy request recovery ([RFC #10529](https://github.com/vllm-project/vllm-omni/issues/10529), [#10864](https://github.com/vllm-project/vllm-omni/pull/10864), [#10938](https://github.com/vllm-project/vllm-omni/pull/10938)); HTTP/P-D metrics, worker generation canaries, and failover circuit breaking across `vllm-project/router` ([#644](https://github.com/vllm-project/router/pull/644), [#645](https://github.com/vllm-project/router/pull/645)) and `semantic-router` ([#8166](https://github.com/vllm-project/semantic-router/pull/8166)).
- **NeMo-RL & SGLang-Omni:** post-refit Megatron LoRA policy freshness probes and reward-side KL for GRPO/GDPO ([NeMo-RL #5467](https://github.com/NVIDIA-NeMo/RL/pull/5467), [#5646](https://github.com/NVIDIA-NeMo/RL/pull/5646)); ASR prefill/decode disaggregation and DFlash target/draft KV transfer ([SGLang-Omni #4388](https://github.com/sgl-project/sglang-omni/pull/4388), [#4466](https://github.com/sgl-project/sglang-omni/pull/4466)).

<details>
<summary>Other open PRs and RFCs</summary>

- **Megatron-LM:** native FSDP v2 DTensor checkpoint projections ([#9374](https://github.com/NVIDIA/Megatron-LM/pull/9374)) and TE CUDA Graph / FP8-NVFP4 GDN offload follow-ups ([#8308](https://github.com/NVIDIA/Megatron-LM/pull/8308), [#8543](https://github.com/NVIDIA/Megatron-LM/pull/8543)).
- **NVIDIA recsys-examples:** receiver-side DynamicEmb row resolution ([RFC #552](https://github.com/NVIDIA/recsys-examples/issues/552), [#560](https://github.com/NVIDIA/recsys-examples/pull/560), [#588](https://github.com/NVIDIA/recsys-examples/pull/588)) and cache refusal recovery ([#563](https://github.com/NVIDIA/recsys-examples/pull/563), [#587](https://github.com/NVIDIA/recsys-examples/pull/587)).
- **UniRL & alibaba/ROLL:** Wan2.1 on-policy distillation recipe ([UniRL #651](https://github.com/Tencent-Hunyuan/UniRL/pull/651)) and optional step-aware RL-Insight tracker ([ROLL #529](https://github.com/alibaba/ROLL/pull/529)).
- **llm-d, Mooncake & Relax:** shared latency feature schema ([llm-d RFC #4218](https://github.com/llm-d/llm-d-router/issues/4218)), EPD disaggregation ([Mooncake #2836](https://github.com/kvcache-ai/Mooncake/pull/2836)), and off-loop agentic session export ([Relax #519](https://github.com/redai-studio/Relax/pull/519)).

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
