# Running MedGemma 2 on 8 GB VRAM: Technical Audit and Production Blueprint for Hybrid MoE Offloading, LiteRT-LM, and Google Antigravity

Yes—combining a quantized edge runtime (Google LiteRT-LM or llama.cpp) for MedGemma 2 E4B with layer-selective Mixture-of-Experts (MoE) CPU/RAM offloading for MedGemma 2 26B MoE (A4B) makes both December 2026 checkpoints practical on an 8 GB consumer GPU, orchestrated cleanly through Google Antigravity IDE and its Python SDK1. Auditing your proposed architecture against official Gemma 4 / MedGemma 2 model configurations, community 8 GB GPU benchmarks, Colibri's codebase, and Antigravity SDK issue trackers reveals four critical engineering corrections that materially improve stability, throughput, and safety:

- Skip Colibri and NVMe streaming for MedGemma 2 26B—use llama.cpp (-ncmoe) instead: Colibri (JustVugg/colibri) does not support Gemma 4 or MedGemma 2 in its 13 hardcoded C engines, has no --vram-budget CLI flag (it uses --vram and CUDA_EXPERT_GB), and disables multi-token prediction (MTP) in coli serve mode5. Moreover, streaming a 17 GB GGUF from NVMe caps decode at roughly 4–8 tok/s on bandwidth grounds, whereas pinning non-expert layers in 8 GB VRAM and offloading 19–23 expert layers to system RAM in llama.cpp requires zero custom C code and has empirically delivered 20–34 tok/s on 8 GB GPUs with 16–32 GB of host RAM3.
- Pin google-antigravity >= 0.1.19 and correct SDK/MCP configuration syntax: In google-antigravity v0.1.18, both LocalOpenAIAgentConfig.create_strategy and LiteRTAgentConfig.create_strategy contained a critical bug (Issue #217) that silently dropped policies, tools, budget_config, and session_continuation_mode while still passing startup safety checks12. In addition, enabled_tools belongs inside CapabilitiesConfig rather than as a top-level argument, LiteRTAgentConfig already auto-applies lightweight presets on instantiation, and Antigravity's global MCP config file moved to ~/.gemini/config/mcp_config.json2.
- Recalibrate your 8 GB KV-cache assumptions and modality-loading design: Because MedGemma 2 E4B shares KV caches across 18 of its 42 layers and interleaves five local sliding-window layers per global layer, its Q8_0 KV cache consumes only 78.6 MiB at 8K context and 146.6 MiB at 16K context—leaving enough VRAM to hold E4B (4-bit), its ~1 GB multimodal projector, and a 16K–32K window simultaneously without spilling to PCIe11. Conversely, upstream llama-server cannot yet hot-load or unload mmproj mid-session without restarting, whereas LiteRT-LM loads vision and audio encoders on demand natively17.
- Harden the hybrid "cloud planner + local subagent" privacy boundary: In Antigravity's SubagentConfig architecture, a local subagent's response returns directly to the root orchestrator's context window19. If the root planner runs in the cloud, raw patient identifiers or unredacted notes returned by a local MedGemma 2 worker still leave the machine unless you enforce strict de-identification schemas or run an air-gapped two-tier local pipeline.
## MedGemma 2 Architectural Realities and the Dual-Model Case

Released by Google Research in early December 2026 (public announcement December 1; technical launch and model card December 3, 2026), MedGemma 2 is post-trained on de-identified and licensed clinical text, FHIR and SQL electronic health records (EHRs), medical imaging (2D radiographs, histopathology, dermatology, 3D CT/MRI volumes, surgical video), ECGs, genomic data, and medical tool-use trajectories20. Crucially for local inference engineering, Google's model card confirms that MedGemma 2 does not modify the underlying Gemma 4 architecture23. Every memory calculation, quantization layout, attention kernel, and offloading curve verified on gemma-4-E4B-it and gemma-4-26B-A4B-it therefore maps directly onto MedGemma 2 E4B and MedGemma 2 26B MoE16.

| Architectural Property | MedGemma 2 E4B (Dense + PLE) | MedGemma 2 26B MoE (A4B) | Engineering Implication on 8 GB VRAM |
| --- | --- | --- | --- |
| Total / Active Parameters | ~8B total / 4.5B effective active (incl. 2.82B PLE + 0.67B vocab embd)11 | 25.2B total / 3.8B active per token23 | E4B fits wholly in 8 GB VRAM at 4-bit; 26B activates fewer params/token, keeping RAM offload fast3. |
| Decoder Layers & Routing | 42 dense layers16 | 30 MoE layers: 8 active / 128 routed + 1 shared expert (intermediate_size 2,112 vs. moe_intermediate_size 704, 3× wider)23 | In 26B, ~89% of weights live in routed experts (~408–481 MiB/layer) that can be offloaded cleanly3. |
| Attention Interleaving | 35 sliding (sw=512) + 7 global (5:1); head_dim=256 / global=51216 | 25 sliding (sw=1024) + 5 global (5:1); head_dim=256 / global=51223 | Sliding layers cap KV storage at 512 or 1,024 tokens regardless of total context length11. |
| KV-Cache Optimizations | num_kv_shared_layers=18 (only 24 layers store KV); attention_k_eq_v=false16 | num_kv_shared_layers=0; attention_k_eq_v=true (unified K=V on global layers)24 | Keeps Q8_0 KV cache under 285 MiB through 32K context for both models11. |
| KV Heads (Local / Global) | 2 local / 2 global (null defaults to 2)16 | 8 local / 2 global24 | Global attention adds only 4–5 layers of 2 KV heads, keeping 32K–128K context compact11. |
| Context Window | 128K validated (32K max on .litertlm build)4 | 256K architecture max; 128K validated21 | LiteRT-LM caps E4B at 32K; llama.cpp supports full 128K–256K3. |
| Input Modalities | Text, Vision (~150M enc.), Audio (~300M enc., 16 kHz, ≤30s prerecorded)21 | Text, Vision (~550M enc., 27 layers); No Audio23 | Only E4B can handle medical dictation; 26B vision mmproj is larger (~1.1 GB in BF16)11. |
| BF16 / 4-Bit Footprint | ~18 GB BF16 / ~4–5 GB .litertlm / ~5.13 GB UD-Q4_K_XL (Gemma 4 E4B GGUF size)21 | ~58 GB BF16 / 17.0 GB Unsloth MedGemma 2 UD-Q4_K_XL (14.4 GB on Gemma 4 QAT Q4_0)3 | Both 26B 4-bit builds fit inside 8 GB VRAM + 16–32 GB RAM without touching NVMe SSD3. |

Running both models on an 8 GB workstation rather than standardizing on E4B alone is justified by a sharp split in Google's official evaluation benchmarks between single-turn record comprehension and multi-step clinical agency.

That capability split establishes a clear routing policy for an 8 GB workstation23. Route single-turn EHR question answering (97.4% text and 95.6% FHIR for E4B—virtually tied with 26B), clinical note summarization (DischargeMe discharge summary composite 7.35 vs. 7.58), anatomy bounding-box detection (Chest ImaGenome IoU 53.7 vs. 54.2), and all medical audio dictation (7.3%–17.6% WER across chest X-ray, radiology, family medicine, and internal medicine dictation) to MedGemma 2 E4B running natively in VRAM21. Remember that E4B audio accepts prerecorded 16 kHz clips up to 30 seconds rather than continuous live microphone streaming21. Escalate to MedGemma 2 26B MoE (split across VRAM and host RAM) when workflows require multi-step agentic tool orchestration (MedAgentBench jumps from 53.3% to 86.3%), Python-assisted clinical calculators (MedCalc-Bench Verified rises from 59.1% to 72.8%), or specialized dermatology and histopathology classification (US-DermMCQA 77.2% vs. 68.5%; PathMCQA 68.0% vs. 63.3%)23.

Two clinical engineering caveats apply to both checkpoints. First, every score above originates from Google's own December 2026 evaluation harness; no independent third-party clinical benchmarks exist yet21. Second, absolute F1 on SQL-based EHR tool retrieval (AgentEHR) remains modest for both E4B (27.7 common / 23.3 rare) and 26B MoE (30.7 common / 26.5 rare)21. Google emphasizes that MedGemma 2 is a developer foundation rather than a medical device, so any clinical application requires deterministic schema validation, clinician oversight, and local evaluation on institutional data21.

## Inference Engine Audit: Colibri, llama.cpp, LiteRT-LM, and Specialized Alternatives

Running both checkpoints smoothly inside 8 GB VRAM requires matching each model's weight geometry to a runtime designed for it, rather than forcing one engine to handle both dense edge execution and sparse MoE offloading.

### Colibri (JustVugg/colibri): Verified Capabilities vs. Reality Check for MedGemma 2

Colibri is a capable pure-C hierarchical MoE inference engine implementing three-tier weight placement (GPU VRAM via CUDA, Vulkan, or Metal for hot experts, dense layers, and float16 KV caches; system RAM for warm experts; NVMe SSD for cold-expert streaming), direct GGUF and int4-gs64 container support, an OpenAI- and Anthropic-compatible HTTP gateway (coli serve on http://127.0.0.1:8000/v1 and http://127.0.0.1:8000), and a zero-dependency Python 3.10+ stdlib MCP server (coli mcp)6. However, four verified constraints make Colibri ill-suited as the primary MedGemma 2 runtime today.

First, Colibri compiles one hardcoded C source file per model family registered in c/setup_catalog.py6. Its 13 built-in engines target GLM-5.2/5.3, GLM-5.3-Flash, Inkling, Kimi K3/K3.1 Pro, DeepSeek V4/V4.1 Flash, MiMo-V2.6, Qwen3.8-Flash-Next, Qwen3.6, OLMoE, Qwen-Image-2.1, Laya, and GLiNER2.5-Decide—with no Gemma or MedGemma entries anywhere in c/setup_catalog.py6. Using Antigravity IDE to add MedGemma 2 26B support is not a minor weight-loader edit; it means authoring and validating a complete Gemma 4 C engine supporting heterogeneous head dimensions (256 sliding vs. 512 global), 5:1 local/global interleaving, unified K=V global attention, proportional RoPE (p=0.25, 1M vs. 10k frequencies), 30.0 final logit softcapping, 128-expert top-8 routing with a 3× shared expert, and Gemma 4's variable-resolution 2D-RoPE vision encoder23.

Second, your draft's --vram-budget CLI flag does not exist in Colibri's CLI reference6. Colibri controls GPU allocation via --vram <GB> (0 for auto), --ram <GB>, --gpu 0, --auto-tier, and environment variables such as CUDA_EXPERT_GB=auto, CUDA_DENSE=1, COLI_CUDA_ATTN=1, and PIN_GB=all7. Third, coli serve unconditionally sets SERVE_BATCH=1 (multiplexed mode), which sets g_draft=0 and disables native MTP speculative decoding over HTTP; only single-client coli chat retains MTP5. Operators deploying Colibri in Linux containers should also ensure they have the cgroup memory-limit fix (PR #3031 for Issue #3030) and the serve-mode SIGTERM expert-history save fix (commit a974952 for Issue #1629)37.

Fourth, Colibri's signature advantage—NVMe SSD expert streaming—is aimed at 150B–1T+ frontier MoEs (such as DeepSeek V4 or Kimi K3) that physically exceed host RAM6. Because Unsloth's MedGemma 2 26B UD-Q4_K_XL GGUF is only 17 GB (and Gemma 4 26B QAT Q4_0 is 14.4 GB), an 8 GB VRAM workstation with 16–32 GB of host RAM holds every weight across VRAM and RAM without ever needing NVMe streaming, which bottlenecks decode by roughly an order of magnitude3.

### llama.cpp (-ncmoe / -ot): The Immediate Production Engine for 26B MoE

For MedGemma 2 26B MoE on 8 GB VRAM, upstream llama.cpp (llama-server) works out of the box with zero custom C compilation3. Combining -ngl 99 with --n-cpu-moe <N> (shorthand -ncmoe <N>)—or per-tensor regex overrides such as -ot "blk\..*\.ffn_.*_exps\.=CPU"—keeps embeddings, norms, routers, attention layers, shared experts, and the KV cache pinned on the GPU while offloading the routed experts of the chosen layers to system RAM for CPU execution3.

Two independent community benchmarks on the architecturally identical Gemma 4 26B-A4B model demonstrate far higher speeds on 8 GB cards than the 5–15 tok/s estimate in your draft. In a Dev.to Google Developer Expert guide testing an entry-level NVIDIA RTX 3050 8 GB (Intel Core i7-5820K, 46 GiB quad-channel DDR4, llama.cpp build 7182ef71e, Gemma 4 26B-A4B QAT Q4_0 14.4 GB), keeping all 30 expert layers in RAM (-ncmoe 30) still decoded at 24.35 tok/s (264 tok/s prefill)3. Each expert layer moved onto the GPU added roughly 0.5 tok/s, peaking at 33.31 tok/s decode and 408 tok/s prefill in llama-bench at -ncmoe 17 (13 expert layers on GPU), and reaching 33.97 tok/s with -t 83. Trading four GPU expert layers for context (-ncmoe 21, -ctk q4_0 -ctv q4_0) held 131,072 tokens inside 7,836 MiB VRAM while decoding at 28.2 tok/s (empty) to 17.5 tok/s (65,536 tokens held) without a drafter, or 33.7 to 22.8 tok/s with a QAT MTP drafter3.

Corroborating those results on older hardware, a Reddit r/LocalLLaMA benchmark on a secondhand NVIDIA GTX 1080 8 GB (Intel Core i7-6700, 32 GB RAM, Q4_K_M, 128K context via TurboQuant/RotorQuant KV) achieved ~20 tok/s without MTP and ~24.5 tok/s with MTP at --n-cpu-moe 2010. That test uncovered a key llama.cpp tuning catch: llama.cpp defaults to keeping the 262K-vocabulary token_embd.weight on CPU, forcing Gemma 4's tied-head MTP assistant to execute a 262K × 1024 matrix multiply across PCIe on every draft step (~5% naive gain)10. Forcing --override-tensor-draft "token_embd.weight=CUDA0" unlocked the full ~22% speedup (~79% acceptance rate)10. Note, however, that Google has not released a dedicated medical MTP assistant checkpoint for MedGemma 2; pairing a general Gemma 4 assistant with clinical MedGemma 2 weights may yield lower draft acceptance on medical terminology and should be measured locally before enabling.

When deploying llama-server on 8 GB VRAM, guard against four documented operational issues:

- Gemma 4 audio maturity: Early Gemma 4 llama.cpp releases returned audio input is not supported, though subsequent mtmd patches began fixing Gemma 4 audio RMSNorm handling40. Until you verify medical audio transcription on your specific llama-server build, route MedGemma 2 E4B dictation through LiteRT-LM.
- Auto-sleep mmproj double-margin bug (Issue #26401): Resuming llama-server from idle sleep with --mmproj loaded doubles the projector memory margin in fit_params_target, triggering unintended CPU layer spillover and a roughly 3× decode slowdown42. Pass --fit off (or --fit-target 0) whenever sleep mode is enabled42.
- MoE op-offload prefill NaN corruption (Issue #32778): On certain Windows/CUDA builds using --n-cpu-moe, prompts exceeding the op-offload microbatch threshold can corrupt KV state into repeated ? tokens until restart; adding --no-op-offload resolves the bug cleanly43.
- No mid-session mmproj hot-unload or cross-restart slot restore: Upstream llama-server binds model weights, mmproj, and KV cache at initialization—requiring either a restart or multi-preset eviction (--models-preset --models-max 1) to toggle vision—and /slots disk restore has documented prefix-reuse failures across restarts (Issue #26676)18.
### Google LiteRT-LM (.litertlm) and Other Engines Compared

Google ships an official pre-converted mixed-precision .litertlm checkpoint for MedGemma 2 E4B (litert-community/medgemma-2-e4b-it-litert-lm) supporting text, vision, and audio1. Two design choices make LiteRT-LM unusually efficient on 8 GB machines: it memory-maps large embedding tables to minimize working RAM/VRAM, and it loads vision and audio encoders strictly on demand17. In Google's published MedGemma 2 E4B .litertlm benchmarks (1,024 prefill / 256 decode tokens at 4,096 context, 280-token vision signature), an MSI Vector 16 HX AI laptop with an NVIDIA RTX 5080 (Windows GPU) reached 89.2 tok/s decode, 2,024 tok/s prefill, and 0.14 s vision encode using 3,900 MB (text) to 4,195 MB (text+vision) combined memory, while a desktop NVIDIA RTX 4090 (Linux GPU) achieved 96.0 tok/s decode and 2,229 tok/s prefill (1,026–1,046 MB host CPU memory recorded via ru_maxrss)4. Its constraints are a 32K maximum context window (versus 128K in GGUF) and the absence of a MedGemma 2 26B .litertlm build4.

| Engine / Runtime | MedGemma 2 E4B (8 GB VRAM) | MedGemma 2 26B MoE (8 GB VRAM) | Multimodal (Vision / Audio) | Verified Status & Key Trade-Off |
| --- | --- | --- | --- | --- |
| llama.cpp (llama-server) | Production Ready (~58–134 tok/s bandwidth ceiling; no published 8 GB empirical E4B benchmark yet)11 | Production Ready (20–34 tok/s empirical on 8 GB GPUs via -ncmoe + RAM)3 | Vision via mmproj; Audio support still maturing40 | Best overall control; exact -ncmoe, -ctk/-ctv, -fa, and OpenAI API3. |
| Google LiteRT-LM | Production Ready (~4–5 GB estimate; 32K max context)4 | Not available (no 26B MedGemma .litertlm release)1 | Best-in-class (native on-demand Vision + Audio)1 | Ideal E4B engine for clinical dictation and zero-config Antigravity LiteRTAgentConfig46. |
| Colibri (JustVugg/colibri) | Not supported (MoE-focused; no Gemma 4 C engine)6 | Not supported (requires writing a full Gemma 4 C engine)6 | Limited (inkling2-mini / mimo-v2.6-pro only)8 | Strong MCP & 3-tier engine for Qwen3.6/3.8, GLM-5, DeepSeek V4, Kimi K3—not MedGemma 26. |
| ik_llama.cpp | Supported via GGUF | Supported (useful for older CPUs without AVX2)47 | Follows llama.cpp mtmd constraints | Useful fallback for legacy Xeon/pre-AVX2 hosts (drop --run-time-repack on non-AVX2)47. |
| KTransformers / Fiddler | Not targeted | Not yet ready (KTransformers Issue #1924 still open for Gemma 4)48 | N/A | No verified MedGemma 2 / Gemma 4 26B support in Fiddler or stable KTransformers48. |
| Strata (Niko1221) | Not targeted | Incompatible (requires ≥12 GB VRAM; Qwen3.6/3.8 only)39 | Qwen3.6 vision only39 | Independent test showed 2.3–2.5× decode speedup over llama.cpp on Qwen 125B MoE, but cannot run on 8 GB VRAM39. |
| Ollama | Ready (ollama.com/library/medgemma2:e4b; ~43 tok/s est. on RTX 3060 12 GB)49 | Auto-split only; less fine-grained than -ncmoe | Text + Vision + Audio (E4B)49 | Easiest setup, but roundup estimates ~5–15% (up to ~30%) wrapper overhead vs. tuned llama.cpp39. |
| vLLM | Requires 24 GB+ (BF16) or Hopper/Blackwell FP851 | Requires 80 GB GPU (BF16) or multi-GPU EP1 | Full multimodal (vllm >= 0.19.1 / 0.25.0)51 | Hospital server engine; unsuitable for 8 GB VRAM CPU/RAM MoE offloading39. |

## Exact 8 GB VRAM Memory Budgets, KV-Cache Math, and Throughput Roofline

An 8 GB consumer GPU typically leaves 7.0–7.3 GiB (~7,168–7,475 MiB) of usable VRAM after OS display compositor and driver allocations11. Exceeding this ceiling causes silent PCIe paging on Windows (WDDM) or CUDA out-of-memory failures on Linux. Computing exact allocations from the official gemma-4-E4B-it and gemma-4-26B-A4B-it config.json files shows why weights and compute scratch—rather than KV cache—dominate the 8 GB budget11.

### Exact KV-Cache Footprints Derived from Gemma 4 Architecture

In llama.cpp, sliding-window attention (SWA) ring buffers cap each local layer at its sliding window (512 tokens for E4B, 1,024 for 26B), so only global full-attention layers grow linearly with context length11. Accounting for GGML quantization block-scale overhead (FP16 = 2.0 bytes/element; Q8_0 = 34 bytes per 32 elements = 1.0625 bytes/element; Q4_0 = 18 bytes per 32 elements = 0.5625 bytes/element), the exact KV cache sizes are remarkably small11. MedGemma 2 E4B shares KV caches across 18 of its 42 layers (num_kv_shared_layers=18), leaving only 20 sliding layers (sw=512, 2 KV heads, head_dim=256, separate K and V) and 4 global layers (2 KV heads, global_head_dim=512, separate K and V)11. At 16,384 tokens in Q8_0, local layers consume just 10.6 MiB and global layers 136.0 MiB—146.6 MiB total (and only 282.6 MiB at 32K context)11. MedGemma 2 26B MoE allocates all 30 layers (25 sliding at sw=1024, 8 KV heads, head_dim=256, plus 5 global at 2 KV heads, global_head_dim=512), but sets attention_k_eq_v=true to unify K and V on global layers11. At 16,384 tokens in Q8_0, its unified KV cache consumes 191.2 MiB (276.2 MiB if a runtime stores K and V separately); even at 131,072 tokens, unified Q8_0 KV is only 786.2 MiB (416.2 MiB in Q4_0)11.

### Exact Layer-Offload Planning Matrix for MedGemma 2 26B MoE (7,200 MiB Usable VRAM)

Because each routed expert layer of MedGemma 2 26B MoE consumes ~481.2 MiB in Unsloth's published 17.0 GB UD-Q4_K_XL build (or ~408.4 MiB in the 14.4 GB Q4_0 layout measured on Gemma 4 26B-A4B QAT), your launcher can compute -ncmoe deterministically from free VRAM and target context length3. Passing --no-mmproj-offload runs the ~1.1 GB vision encoder on CPU rather than VRAM, preserving the faster text-only GPU layer count at the cost of slower one-time image encoding53.

| Quantization & File Size | Context Length (Q8_0 KV) | Text-Only Split (-ncmoe) | Host RAM Needed (Experts) | +1.1 GB Vision mmproj on GPU (-ncmoe) |
| --- | --- | --- | --- | --- |
| MedGemma 2 26B UD-Q4_K_XL (17.0 GB)9 | 8,192 – 32,768 tokens | 9 GPU / 21 CPU (-ncmoe 21)11 | ~9.9 GiB RAM | 6–7 GPU / 23–24 CPU (-ncmoe 23 at 16K)11 |
| MedGemma 2 26B UD-Q4_K_XL (17.0 GB)9 | 131,072 tokens (128K) | 7 GPU / 23 CPU (-ncmoe 23)11 | ~10.8 GiB RAM | 5 GPU / 25 CPU (-ncmoe 25)11 |
| 26B Q4_0 Reference (14.4 GB, Gemma 4 QAT)3 | 8,192 – 32,768 tokens | 11 GPU / 19 CPU (-ncmoe 19)11 | ~7.6 GiB RAM | 8–9 GPU / 21–22 CPU (-ncmoe 22 at 16K)11 |
| 26B Q4_0 Reference (14.4 GB, Gemma 4 QAT)3 | 131,072 tokens (128K) | 9 GPU / 21 CPU (-ncmoe 21)3 | ~8.4 GiB RAM | 6 GPU / 24 CPU (-ncmoe 24)11 |

### Memory-Bandwidth Roofline: Why Host RAM Outperforms NVMe Streaming

For single-user decode, token throughput is bounded by memory bandwidth divided by active bytes read per token3. Because MedGemma 2 26B routes only 8 of 128 experts (1/16th) per token, all 30 expert layers combined require reading just 0.946 GB/token in UD-Q4_K_XL (0.803 GB/token in Q4_0)—and keeping 9 layers on GPU reduces CPU RAM reads to 0.66 GB/token (0.56 GB/token in Q4_0)11. By contrast, a dense 31B model with 20 of 60 layers in system RAM must read every offloaded parameter on every token, collapsing to 2.5 tok/s on the same RTX 3050 testbed3.

Two practical tuning rules follow directly from this roofline. First, size CPU threads (-t) to saturate host memory channels rather than oversubscribing hyperthreads: on the 6-core/12-thread RTX 3050 rig (-ncmoe 17), decode scaled from 28.49 tok/s (4 threads) to 33.97 tok/s at -t 8, plateauing at 12 threads once quad-channel DDR4 saturated3. For prompt prefill, an independent InsiderLLM comparison on Qwen3.8-Flash-Next MoE found that raising batch sizes (-b 4096 -ub 4096) boosted llama.cpp prompt processing 2.5–2.9× over defaults; on 8 GB VRAM, starting at -b 2048 -ub 1024 captures much of that prefill gain while keeping FlashAttention scratch buffers safely inside budget39.

Second, for MedGemma 2 E4B, GPU VRAM bandwidth governs decode because its 4.5B effective active parameters read ~2.6–2.9 GB/token in 4-bit (PLE tables are sparse token lookups consuming minimal bandwidth)11. While no published third-party llama.cpp benchmark specifically measuring MedGemma 2 E4B on an 8 GB GPU was found, 75%-efficiency GPU bandwidth ceilings indicate 58–67 tok/s on an RTX 3050 8 GB (224 GB/s), 70–82 tok/s on an RTX 4060 8 GB (272 GB/s), and 116–134 tok/s on an RTX 3060 Ti / 3070 8 GB (448 GB/s)11.

## Building and Hardening the Google Antigravity IDE and SDK Stack

Google Antigravity (IDE v2.7.0+, App v2.32.0+, CLI v1.5.8+, and google-antigravity Python SDK) natively supports local execution through LiteRTAgentConfig (managed .litertlm loopback server) and LocalOpenAIAgentConfig (external OpenAI-compatible servers such as llama-server, Ollama, or coli serve)2. Implementing your four proposed workflows safely requires addressing specific SDK bugs, updated IDE paths, and privacy boundaries.

### 1. Registering Local MCP Servers in Antigravity IDE

If you run Colibri alongside llama.cpp (for example, to manage non-Gemma MoEs such as Qwen3.6/3.8 or GLM-5 via coli mcp) or build a custom Python MCP server that polls nvidia-smi and controls llama-server, configure it in Antigravity IDE via Agent Panel → ⋯ → MCP Servers → Manage MCP Servers → View raw config (or /mcp in Antigravity CLI)13. Three November 2026 Antigravity MCP details prevent silent setup failures: global MCP configuration moved from legacy ~/.gemini/antigravity/mcp_config.json to ~/.gemini/config/mcp_config.json (workspace files live in .agents/mcp_config.json)13; stdio entries must use absolute paths (python3 on Linux/macOS/WSL, py -3 on Windows)30; and HTTP MCP entries require the serverUrl key (httpUrl from Gemini CLI is unsupported), with Antigravity loading MCP tools lazily by default to save prompt tokens unless "eager": true is specified57. Once connected, coli mcp exposes recommend_models, install, start, stop, status (reporting last-answer tok/s), and logs30.

JSON

{  "mcpServers": {    "colibri": {      "command": "python3",      "args": ["/abs/path/to/colibri/c/coli", "mcp"],      "env": {        "COLI_SETUP_HOME": "/abs/path/to/.local/share/colibri"      }    },    "vram-llama-manager": {      "serverUrl": "http://127.0.0.1:8765/mcp"    }  }}

On Windows, replace "command": "python3" with "command": "py" and "args": ["-3", "C:\\abs\\path\\to\\colibri\\c\\coli", "mcp"]30.

### 2. Mandatory SDK Gate: Pin google-antigravity >= 0.1.19

Before running local clinical agents, check your installed SDK version against three documented local-config issues in google-antigravity/antigravity-sdk-python. Most urgently, Issue #217 (present in google-antigravity 0.1.18, fixed in 0.1.19 on September 26, 2026) caused both LocalOpenAIAgentConfig.create_strategy and LiteRTAgentConfig.create_strategy to omit policies, tools, budget_config, and session_continuation_mode when constructing LocalConnectionStrategy12. Passing a non-empty policies list satisfied the startup safety assertion while silently leaving write and shell tools unguarded12. Upgrade strictly to google-antigravity >= 0.1.19 (if temporarily pinned to 0.1.18, enforce deny rules via hooks=[policy.enforce([...])] as a verified workaround)12.

In addition, Issue #127 tracks a limitation in forwarding custom API keys or auth headers from LocalOpenAIAgentConfig to OpenAI-compatible servers, so bind llama-server strictly to loopback (--host 127.0.0.1) rather than 0.0.0.012. Finally, Issue #66 notes that parent policies do not propagate to subagent write tools, meaning every subagent must explicitly restrict its toolset via SubagentCapabilities12.

### 3. Corrected 8 GB Auto-Tuner and On-Demand Modality Strategy

Because upstream llama-server cannot yet hot-unload mmproj mid-session without restarting18, your Python launcher wrapper should separate the two checkpoints cleanly rather than attempting live projector swapping. For the MedGemma 2 E4B daily driver, prefer LiteRTAgentConfig(model_path="/path/to/medgemma-2-e4b-it.litertlm") whenever you need medical dictation audio or automatic on-demand vision/audio loading within a 32K context ceiling4. When you need longer context (32K–64K) or full llama.cpp control, serve medgemma-2-E4B-it-UD-Q4_K_XL.gguf via llama-server with -ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 -c 16384 --fit off and keep the ~1 GB mmproj permanently resident—total VRAM stays around 6.44 GiB (6.57 GiB at 32K), safely below a 7.2 GiB usable ceiling11.

For the MedGemma 2 26B MoE heavy reasoning fallback, query free VRAM via nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits, subtract a 400 MiB safety reserve, subtract non-expert weights (1,777 MiB for UD-Q4_K_XL), KV cache (191 MiB at 16K Q8_0), and compute scratch (750 MiB), and divide the remaining budget by 481.2 MiB per layer to compute gpu_layers = floor(remaining / 481.2) and pass -ncmoe (30 - gpu_layers)11. Include --no-mmproj-offload if attaching vision (running the 550M vision encoder on CPU so you do not forfeit 2–3 GPU expert layers), --no-op-offload to prevent prefill NaNs, --fit off, and --jinja, using MedGemma 2's recommended sampling parameters (temperature=1.0, top_p=0.95, top_k=64)23. If you want seamless automatic switching between E4B and 26B on a single port without dual-loading VRAM, configure llama-server --models-max 1 --models-preset models.ini so one checkpoint evicts cleanly before the other loads44.

### 4. Memory-Disciplined Context Compaction, Tool Trimming, and Thinking Hygiene

Even though E4B's KV cache will not OOM 8 GB VRAM at 16K tokens, bloated tool histories degrade prefill latency, attention focus, and FlashAttention scratch memory. The API-verified google-antigravity >= 0.1.19 configuration below corrects the parameter placement from your draft—placing enabled_tools inside CapabilitiesConfig, relying on LiteRTAgentConfig's automatic lightweight preset, and wiring explicit CompactionConfig and deny policies2:

Python

from google.antigravity import (    Agent,    BuiltinTools,    CapabilitiesConfig,    CompactionConfig,    LiteRTAgentConfig,    LocalOpenAIAgentConfig,)from google.antigravity.hooks import policy# Daily driver: Managed LiteRT-LM for MedGemma 2 E4B (native audio + vision, <=32K ctx)# LiteRTAgentConfig auto-applies lightweight presets upon instantiation.e4b_litert_cfg = LiteRTAgentConfig(    model_path="/models/medgemma-2-e4b-it.litertlm",    capabilities=CapabilitiesConfig(        enabled_tools=[BuiltinTools.VIEW_FILE, BuiltinTools.SEARCH_DIR],        enable_subagents=False,    ),    compaction_config=CompactionConfig(token_threshold=4096),    policies=[policy.deny("run_command"), policy.deny("create_file")],)# Heavy clinical reasoning: llama-server for MedGemma 2 26B MoE (-ncmoe 21 on 127.0.0.1)moe26b_cfg = LocalOpenAIAgentConfig(    model="medgemma-2-26b-a4b-it",    base_url="http://127.0.0.1:8081/v1",    capabilities=CapabilitiesConfig(        enabled_tools=[BuiltinTools.VIEW_FILE],        enable_subagents=False,    ),    compaction_config=CompactionConfig(token_threshold=4096),    policies=[policy.deny("run_command"), policy.deny("edit_file")],).lightweight()

Three operational hygiene rules keep this harness fast and predictable. First, starting in SDK v0.1.18, BuiltinTools.SCHEDULE is enabled by default across standard tool groups2; passing an explicit enabled_tools=[...] allowlist inside CapabilitiesConfig strips unused builtin tool schemas from the prompt completely (note that enabled_tools and disabled_tools are mutually exclusive, while custom Python functions still pass via top-level tools=[...])14. Second, Gemma 4 / MedGemma 2's thinking mode emits reasoning inside <|channel>thought blocks; both Google and Unsloth warn never to feed prior thought blocks back into multi-turn history—retain only the visible final answer between turns, or disable thinking on routine structured extraction (--chat-template-kwargs '{"enable_thinking":false}' in llama-server)51. Third, always place multimodal attachments (images, video frames, or audio) before text instructions in the prompt payload, and select the smallest Gemma 4 vision token budget that fits the task (70, 140, 280 [default], 560, or 1120 soft tokens—using 280 for general chest X-ray classification and 560–1120 only for fine pathology detail or dense document OCR)52.

### 5. Closing the Privacy Leak in Hybrid "Cloud Planner + Local Worker" Pipelines

Pairing a cloud root planner with a local MedGemma 2 subagent via SubagentConfig carries an easy-to-miss data-leakage flaw: every subagent's final output is returned directly into the root agent's cloud prompt context19. If the local MedGemma 2 subagent emits patient names, dates of birth, medical record numbers, or verbatim clinical excerpts, protected health information (PHI) still leaves your workstation.

For genuine privacy on an 8 GB machine, adopt one of two hardened architectures. Pattern 1 (recommended for real PHI) is a 100% air-gapped local two-tier pipeline: run MedGemma 2 E4B natively in VRAM for dictation transcription, FHIR QA, and triage, and escalate complex multi-step tool or calculation chains to MedGemma 2 26B MoE via llama-server --models-max 1 preset switching so zero bytes leave 127.0.0.123. Pattern 2 (for cloud-assisted non-PHI or strictly redacted orchestration) omits .lightweight() on the cloud root agent (since .lightweight() disables subagents46), scopes the local MedGemma 2 subagent to read-only SubagentCapabilities(enabled_tools=[BuiltinTools.VIEW_FILE]), enforces a strict Pydantic response_schema containing only de-identified structured fields (such as age brackets, coded diagnoses, and redacted lab values), and attaches a post-tool or subagent lifecycle hook that performs deterministic regex/NER PHI scrubbing before any subagent text reaches the cloud planner14.

## Verified Starting Blueprint for an 8 GB VRAM Workstation

For a workstation with an 8 GB GPU and 16–32 GB of system RAM, deploy the verified stack in five sequential steps:

- Install verified runtimes: Install google-antigravity >= 0.1.19 (never 0.1.18), a current upstream llama.cpp build (llama-server with CUDA or Vulkan), and LiteRT-LM if your workflow includes MedGemma 2 E4B medical audio dictation4.
- Pull the target 4-bit checkpoints: Download litert-community/medgemma-2-e4b-it-litert-lm (for on-device text, vision, and audio ≤32K context) or unsloth/medgemma-2-E4B-it-GGUF:UD-Q4_K_XL (for llama-server), alongside unsloth/medgemma-2-26B-A4B-it-GGUF:UD-Q4_K_XL (17 GB) for heavy clinical reasoning4.
- Launch your Daily Driver (MedGemma 2 E4B): Use LiteRTAgentConfig (auto-applied lightweight presets + on-demand vision/audio encoders) or run llama-server --host 127.0.0.1 --port 8080 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 16384 --fit off --jinja inside ~5.5–6.4 GiB VRAM11.
- Configure your Heavy Reasoning Fallback (MedGemma 2 26B MoE): Run llama-server --host 127.0.0.1 --port 8081 -m medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf -ngl 99 -ncmoe 21 -c 16384 -ctk q8_0 -ctv q8_0 -fa on -t 8 -b 2048 -ub 1024 --no-op-offload --fit off --jinja (adding --no-mmproj-offload when attaching vision) to sustain ~20–34 tok/s inside 8 GB VRAM plus ~10 GB host RAM3.
- Wire hardened Antigravity orchestration: Connect LocalOpenAIAgentConfig (.lightweight()) with CompactionConfig(token_threshold=4096), explicit CapabilitiesConfig(enabled_tools=[...]), explicit deny policies, and multi-turn <|channel>thought stripping—validating every clinical calculation, FHIR extraction, and SQL retrieval tool against synthetic local records before using real clinical data2.
#### Works cited

- Introducing MedGemma 2: Our most capable open model for health AI developers, https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/
- Google Antigravity Python SDK — v0.1.18 Release Notes #216, https://github.com/google-antigravity/antigravity-sdk-python/discussions/216
- Can a 26B MoE Run on an 8 GB GPU? Gemma 4 26B A4B on an, https://dev.to/gde/can-a-26b-moe-run-on-an-8-gb-gpu-gemma-4-26b-a4b-on-an-rtx-3050-2efn
- litert-community/medgemma-2-e4b-it-litert-lm - Hugging Face, https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
- [Feature]: `coli serve` with MTP · Issue #358 · JustVugg/colibri - GitHub, https://github.com/JustVugg/colibri/issues/358
- https://github.com/JustVugg/colibri?ref=evilhero.me
- colibri/docs/SETTINGS.md at main · JustVugg/colibri - GitHub, https://github.com/JustVugg/colibri/blob/main/docs/SETTINGS.md
- https://github.com/JustVugg/colibri/blob/main/c/setup_catalog.py
- unsloth/medgemma-2-26B-A4B-it-GGUF at main - Hugging Face, https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF/blob/main/medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf
- 30B MoE models on an old GTX 1080 (8 GB VRAM, 128k context), https://www.reddit.com/r/LocalLLaMA/comments/1tcc7h5/24_toks_from_30b_moe_models_on_an_old_gtx_1080_8/
- unknown_url
- https://github.com/google-antigravity/antigravity-sdk-python/issues/217
- Custom MCP setting Not visible in settings - Google Antigravity, https://discuss.ai.google.dev/t/custom-mcp-setting-not-visible-in-settings/200461
- https://github.com/google-antigravity/antigravity-sdk-python/blob/main/google/antigravity/connections/local/local_openai_connection_config.py
- antigravity-sdk-python/google/antigravity/types.py at main - GitHub, https://github.com/google-antigravity/antigravity-sdk-python/blob/main/google/antigravity/types.py
- https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json
- litert-community/gemma-4-E4B-it-litert-lm - Hugging Face, https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm
- Towards Reconfigurable llama-server Runtimes (requesting feedback), https://github.com/ggml-org/llama.cpp/discussions/25674
- antigravity-sdk-python/examples/getting_started/subagents.py at main, https://github.com/google-antigravity/antigravity-sdk-python/blob/main/examples/getting_started/subagents.py
- Google Releases Gemma 4-Based Open Models CellGemma and MedGemma 2 for Cancer Research and Clinical Care, https://en.wowtale.net/2026/12/04/236284/
- MedGemma 2 benchmarks, specs and how to run it - Kingy AI, https://kingy.ai/blog/medgemma-2/
- MedGemma 2: Google's Open Medical Model on Gemma 4 Queries, https://neurohive.io/en/news/medgemma-2-google-open-medical-model-gemma-4/
- google/medgemma-2-E4B-it - Hugging Face, https://huggingface.co/google/medgemma-2-E4B-it
- https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json
- MedGemma 2 | Health AI Developer Foundations, https://developers.google.com/health-ai-developer-foundations/medgemma/model-card
- Google DeepMind's Gemma 4: MoE, Efficiency Tricks, and, https://pyimagesearch.com/2026/06/22/google-deepminds-gemma-4-moe-efficiency-tricks-and-benchmarks/
- [BUG] Serving google/gemma-4-E4B-it crashes ... - GitHub, https://github.com/modular/modular/issues/6665
- gemma-4-E4B-it-UD-Q4_K_XL.gguf - Hugging Face, https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-UD-Q4_K_XL.gguf
- Google's MedGemma 2 Runs Medical AI Without the Cloud, as Healthcare Models Top 10 Million Downloads, https://finance.biggo.com/news/7c729e78-39fa-4fa6-bf18-b2eb3291ffe4
- colibri/docs/MCP_SERVER.md at main - GitHub, https://github.com/JustVugg/colibri/blob/main/docs/MCP_SERVER.md
- JustVugg/colibri at www.awesomepython.org - GitHub, https://github.com/justvugg/colibri?ref=www.awesomepython.org
- Gemma4 - Hugging Face, https://huggingface.co/docs/transformers/model_doc/gemma4
- colibri/docs/ENVIRONMENT.md at main - GitHub, https://github.com/JustVugg/colibri/blob/main/docs/ENVIRONMENT.md
- qwen38 CUDA chain (GGUF UD-IQ2_XS + MTP): after ~40 ... - GitHub, https://github.com/JustVugg/colibri/issues/2764
- [Bug]: 1.2.0 gibberish responses with Cuda A100 #685 - GitHub, https://github.com/JustVugg/colibri/issues/685
- [Bug]: Linux, sibling engines: `--auto-tier` silently drops the ... - GitHub, https://github.com/JustVugg/colibri/issues/1581
- [Bug]: setup in a container with a memory limit: the model is chosen, https://github.com/JustVugg/colibri/issues/3030
- coli serve: expert history (.coli_usage) is not flushed when the server, https://github.com/JustVugg/colibri/issues/1629
- llama.cpp vs vLLM vs Ollama vs Strata: Which Model Server Wins?, https://medium.com/@prabhuss73/llama-cpp-vs-vllm-vs-ollama-vs-strata-which-model-server-wins-95f4676347c5
- How to input audio to Gemma 4 E4B? · ggml-org llama.cpp - GitHub, https://github.com/ggml-org/llama.cpp/discussions/21334
- mtmd: fix gemma 4 audio rms norm eps · ggml-org/llama.cpp, https://github.com/ggml-org/llama.cpp/actions/runs/26573127697
- Misc. bug: mmproj memory margin is added twice on resume from, https://github.com/ggml-org/llama.cpp/issues/26401
- inkling2: prompts longer than ~96 tokens produce all-'?' output from, https://github.com/ggml-org/llama.cpp/issues/32778
- Lazy Loading MMPROJ file #20855 - ggml-org llama.cpp - GitHub, https://github.com/ggml-org/llama.cpp/discussions/20855
- llama-server slot KV state restore is a no-op (restore reads file, slot, https://github.com/ggml-org/llama.cpp/issues/26676
- local_models.py - google-antigravity - GitHub, https://github.com/google-antigravity/antigravity-sdk-python/blob/main/examples/getting_started/local_models.py
- Running Gemma 4 26B at 5 tokens/sec on a 13-year-old... - daily.dev, https://daily.dev/posts/running-gemma-4-26b-at-5-tokens-sec-on-a-13-year-old-xeon-with-no-gpu-dzgnb55bd
- 是否有计划支持gemma4 26B模型#1924 - GitHub, https://github.com/kvcache-ai/ktransformers/issues/1924
- medgemma2:e4b - Ollama, https://ollama.com/library/medgemma2:e4b
- Can Gemma 4 E4B Run on RTX 3060 12GB? YES, ~43 tok/s, https://willitrunai.com/can-run/gemma-4-e4b-on-rtx-3060-12gb
- Google/gemma-4-E4B-it - vLLM Recipes, https://recipes.vllm.ai/Google/gemma-4-E4B-it
- Gemma 4 - How to Run Locally | Unsloth Documentation, https://unsloth.ai/docs/models/gemma-4
- Gemma 4 26B agent definitions (battle-tested on local llama.cpp) #22, https://github.com/HazAT/pi-interactive-subagents/issues/22
- Offload mmproj to RAM and swap with LLM layers to VRAM ... - GitHub, https://github.com/ggml-org/llama.cpp/discussions/20246
- Gemma 4 - Google - Kaggle, https://www.kaggle.com/models/google/gemma-4/
- Use Antigravity with Unreal MCP | Android game development, https://developer.android.com/games/engines/unreal/unreal-mcp-antigravity
- MCP for Antigravity – Phenomenal AI, https://www.phenomenalai.in/connect/antigravity
- Give the Google Antigravity agent eyes - mcp - DEV Community, https://dev.to/dennis-ddev/give-the-google-antigravity-agent-eyes-screenshots-and-page-reading-over-mcp-dob
- Gemma 4 QAT | Unsloth Documentation, https://unsloth.ai/docs/models/gemma-4/qat
- transformers/docs/source/en/model_doc/gemma4.md at main - GitHub, https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/gemma4.md
- unsloth/gemma-4-E4B-it-GGUF - Hugging Face, https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF
- Google Antigravity Python SDK — v0.1.6 Release Notes #113 - GitHub, https://github.com/google-antigravity/antigravity-sdk-python/discussions/113
- antigravity-sdk-python/skills/google-antigravity-sdk/examples, https://github.com/google-antigravity/antigravity-sdk-python/blob/main/skills/google-antigravity-sdk/examples/getting_started/subagents.md
- unsloth/medgemma-2-E4B-it-GGUF - Hugging Face, https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF