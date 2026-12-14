# The DGX Spark Custom Engine Flow (`1×` & `2× CX7` Field Manual)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

**Contributors:** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Neon** *(AI Co-Engineer)* · **Gemini Carbon** *(AI Code Reviewer & Co-Architect)*  
**Companion Repositories:** **[`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)** · **[`dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**

> **What this document is (and isn't):**  
> This is **not** a rigid checklist or a static agent skill. Every frontier model has different organs, and half the breakthroughs in `Surgical V1 → V2.31` came from **pivoting** when the silicon disagreed with a paper or an X/Reddit post.  
> Treat this as a **compass + physics ledger**: a flexible engineering flow you can tweak, fork, or restart from scratch on any new model—while keeping every hard-won `GB10 (sm_121a)` and `ConnectX-7` nuance in one place so we never reinvent the wheel twice.

---

## 1. The Mindset (5 Rules That Never Change)

1. **Build the ruler before touching the engine.**  
   If measurement noise is `±15%`, tuning is superstition. Lock GPU clocks (`1,989 MHz`), record hardware telemetry (`MemAvailable`, `Swap`, power, link stats), and establish a deterministic `T=0` baseline (`SHA-256` parity + `R1` logprob anchor) before changing flags or code.
2. **Hardware physics beats cloud defaults every time.**  
   Upstream `vLLM` / `SGLang` assume `H100/B200` data-center nodes (`3.3–8 TB/s` HBM, separate CPU/GPU RAM, `NVLink`, 100+ concurrent users). On `1–2× DGX Spark` (`273 GB/s` per node, shared `128 GB` LPDDR5x room, `200GbE CX7` cable, `1–8` local users/agents), cloud defaults actively hurt you.
3. **Quality & stopwatch completion beat naked `tok/s`.**  
   Never trade away strict JSON formatting, tool-calling discipline, or factual accuracy for a screenshot number. Always measure **end-to-end wall-clock completion + accuracy** on your real jobs (bilingual daily work + strict autonomous subagent loops). A smarter engine that rambles `-19%` less inside `<think>` finishes faster on a stopwatch even at slightly lower `tok/s`.
4. **Separate Builder and Adversarial Auditor.**  
   Safety fallbacks (`try/except -> generic Triton/TCP`) keep servers alive *and* hide massive performance bugs (`V2.31`'s hardcoded `kTopK=8` silent fallback). Whenever a knob, shape, or topology changes, an adversarial pass audits startup dispatch tables, live logs, and kernel guards assuming something silently degraded.
5. **Prototype fast, then run the "Poteto Diet" & lock bugs.**  
   Explore freely, throw away failed branches without ego, then cut dead code by `50%+`, turn every bug you stepped on into a permanent regression test, and prove low-level index/alignment/swizzle math with `Z3`.

---

## 2. Know the Machine: `1× Spark` vs. `2× Spark + CX7` Physics

| Physical Resource | `1× DGX Spark` (Solo / Twin A/B Lab) | `2× DGX Spark` Pooled (Direct `CX7` Cable) | What It Means for Engine Design |
|---|---:|---:|---|
| **Usable Unified RAM** | `121.6 GiB` | **`243.2 GiB`** | Keep **`≥18–20 GiB/node`** free OS/RDMA headroom (`0.0 MiB` swap iron law). Safe weight budget: **`~75–85 GiB` (`1×`)** or **`~155–175 GiB` (`2×`)** leaving `30–45 GiB` for long-context KV cache. |
| **Memory Bandwidth** | `273 GB/s` | **`546 GB/s` (`TP=2`)** | At `1–8` users, decode is **~90% weight-bandwidth bound**. Sharding weights across 2 Sparks with `TP=2` cuts weight bytes read per chip in half. |
| **ARM CPU Topology** | `10× X925` (`3.9 GHz`) + `10× A725` (`2.8 GHz`) | `20× X925` + `20× A725` across 2 nodes | Linux EAS parks bursty `EngineCore`, tokenizer, and `NCCL` threads on slow `A725` cores (`0-4,10-14`). **Always pin to `5-9,15-19` (`Cortex-X925`) on every node.** |
| **GPU Dialect** | Blackwell `sm_121a` | `2× sm_121a` | Native 5th-gen Tensor Cores (`FP8`, `MXFP8`, **`NVFP4`**) + PTX fast sub-byte unpack (`FP8/NVFP4 → BF16` in registers with `0` spills). |
| **Interconnect** | Local SoC coherency | **Dual-Rail `200GbE` CX7 (`196.3 Gb/s` / `24.5 GB/s` RoCEv2, `3.36 µs` @ 4 KB)** | Fast enough for **`TP=2` small-tensor all-reduce** (`4–32 KB/layer`) *only if* **both** RoCE HCAs + CUDA Graphs are active. If NCCL uses 1 rail or falls back to TCP sockets, speed drops in half or stalls. |

### Specific `2× Spark + CX7` Nuances (Measured on `asus ↔ msi`)
- **CRITICAL — Bind BOTH Dual-Root CX7 RoCE HCAs (`108.9 Gb/s` vs. `196.3 Gb/s`):**  
  GB10 connects to its 200GbE ConnectX-7 NIC through **two split PCIe Gen5 x4 root complexes**, exposing two active RoCE devices (`rocep1s0f1` on `10.1.1.x` and `roceP2p1s0f1` on `10.1.2.x`, both `MTU 9000`). Our live silicon RDMA test between `asus` and `msi` proved:
  - **Single HCA (`rocep1s0f1` alone):** Caps at **`108.88 Gb/s` (`13.61 GB/s`)** due to a single x4 PCIe root complex!
  - **Both HCAs simultaneously (`rocep1s0f1 + roceP2p1s0f1`):** Hits **`196.26 Gb/s` (`24.53 GB/s`, 98.1% of 200GbE line rate)**, with **`3.36 µs` typical (`2.86 µs` min)** latency at `4 KB` (`M=1` hidden state) and **`6.57 µs` typical** at `32 KB` (`M=8` speculative verify batch).
  - **Rule:** Always pass **`NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`** (and verify `MTU 9000` + `GID index 3` RoCEv2). Leaving NCCL on a single interface throws away half your cable!
- **Verify RoCEv2 RDMA before booting vLLM:** GB10 uses unified LPDDR5x (no discrete PCIe BAR1 VRAM like a desktop RTX card), so datacenter `nvidia-peermem` assumptions differ. Always run `ib_write_bw` / `ib_write_lat` and `nccl-tests` (`all_reduce_perf -b 4K -e 64M -f 2 -g 1`) across the CX7 link first and confirm `NCCL INFO NET/IB : Using [0]rocep1s0f1 ... [1]roceP2p1s0f1` (RoCEv2, **never** `NET/Socket`).
- **Why `TP=2` beats `PP=2` and usually beats `EP=2` on 2 Sparks:**
  - **`PP=2` (Pipeline Parallel):** Only 1 Spark works at a time on a single stream—active bandwidth stays stuck at **`273 GB/s`** instead of **`546 GB/s`**. Use `PP=2` only over slow Ethernet, never over a healthy CX7 cable.
  - **`TP=2` (Tensor Parallel across both Dense + MoE):** Splits every active expert and attention projection 50/50 across both Sparks. Every token deterministically uses **100% of both `273 GB/s` hallways (`546 GB/s`)** with zero expert-routing imbalance, and captures cleanly inside `torch.cuda.CUDAGraph`.
  - **`EP=2` (Expert Parallel):** Useful only when an MoE's split `moe_intermediate_size / 2` becomes too skinny for TensorCore tiles (e.g., `< 256`). Watch out for uneven expert hits per node at `c=1`.

---

## 3. Checkpoint & Quantization Strategy (`FP8` vs. `NVFP4` on `sm_121a`)

Because we build custom engines rather than running lossy `GGUF Q3/Q4` CPU/llama.cpp quants, here is the honest first-principles quality & speed ladder on Blackwell (`sm_121a`):

### The Precision Ladder
1. **`BF16` (`16-bit`)** — Ground-truth reference; mandatory for sensitive "spine" organs (`norms`, `router gates`, `lm_head`, and often `shared_expert` / attention `o_proj`). Too heavy for giant routed expert banks.
2. **`FP8` (`E4M3` block-128 / channel-scaled, `~8 bits/weight`)** — Near-lossless on MoE routed experts (`KL < 0.01 nats` when spine stays `BF16`).
   - **Rule of Thumb on `2× Sparks`:** If the model is **`70B–150B` total parameters** (`~75–155 GB` in `FP8`), **run native `FP8` (with `BF16` spine)**. You have `243 GiB` across two Sparks—don't drop to 4-bit when pure 8-bit fits comfortably!
3. **`NVIDIA NVFP4` (ModelOpt calibrated `E2M1` + `FP8 E4M3` per-16 micro-block scales + `FP32` global scale, `~4.5 bits/weight`)** — **Hands-down the highest-quality 4-bit format on the street**, and natively accelerated in GB10 `sm_121a` silicon.
   - Far superior to `AWQ` / `GPTQ INT4` or `GGUF Q4_K_M` because `NVFP4` scales every **16 weights** in hardware `E4M3` float (vs. 32–128 integer groups) and NVIDIA's `ModelOpt` calibration (and QAT on official `nvidia/*-NVFP4` checkpoints) preserves outlier dynamics.
   - **Rule of Thumb on `2× Sparks`:** `NVFP4` is the **ultimate unlock for `200B–400B` frontier models** (e.g., `235B–397B` MoEs or massive hybrid models) that weigh `240–400 GB` in `FP8` (impossible on 2 Sparks) but shrink to **`~120–185 GB` in `NVFP4`**—fitting cleanly across 2 Sparks with **`60–100 GiB` left over for long-context KV cache and `0` swap**!

### Why Official `vLLM` `NVFP4` Is Lame on Sparks — and Our 3 Surgical Unlocks
Stock `vLLM` treats `NVFP4` like a generic `B200` cloud batch job, leaving huge quality and speed on the floor:

1. **Unlock A — `W4A16` Skinny Decode (`M ≤ 20`) vs. Stock `W4A4`:**
   - Stock vLLM's `NVFP4` kernels (`CutlassFp4` / `FlashInfer`) quantize **live activations down to 4-bit (`W4A4`)** at every layer, even during `1–4` user decode!
   - At small `M` (`1..20`, including speculative verify), quantizing activations on the fly **wastes latency AND injects 4-bit activation noise (`KL` drift)**.
   - **Our Surgical Move:** Just like `O1` `W8A16` beat `W8A8` in V2.31, write/dispatch a native **`sm_121a` `W4A16` kernel** for `M ≤ 20` (unpacking `NVFP4` weights + `E4M3` block-16 scales directly into `BF16` registers against clean `BF16` activations, `0` activation quant loss!) and reserve `W4A8` / `W4A4` TensorCore kernels strictly for massive prefill (`M ≥ 1024/2048`).
2. **Unlock B — Surgical `BF16` Spine Shield (or Zero-Copy Shard Splice):**
   - Many public `NVFP4` checkpoints blindly quantize dense projections or attention outputs, causing strict-JSON / tool-call leaks (just like `T2-1` in V2.0).
   - **Our Surgical Move:** Inspect the `NVFP4` checkpoint's `hf_quant_config.json` / shard dtypes first. If `lm_head`, router gates, shared experts, or sensitive attention projections were quantized and `R1` (`kl_probe.py`) flags drift against a reference, **surgically splice clean `BF16` spine tensors from the official `BF16`/`FP8` repo** using hardlinked shard overlays (`splice/`)—keeping 90%+ of weight bytes (routed MoE experts) in fast `NVFP4` while giving the model a lossless `BF16` spine!
3. **Unlock C — Runtime `top_k` Expansion on `NVFP4 + TP=2`:**
   - `NVFP4` halves bytes per expert (`0.56×` vs `FP8`) *and* `TP=2` doubles memory bandwidth (`546 GB/s`)—meaning loading an expert costs **`~3.5×` less wall time** than 1-Spark `FP8`!
   - That extra bandwidth headroom makes **V2.3-style runtime `top_k` expansion** (waking up `+25%` to `+50%` more experts per token at test time) absurdly cheap—letting a `235B–400B NVFP4` model recover (or beat!) stock accuracy and compress `<think>` chains.

---

## 4. The Flexible 8-Phase Flow (Pivot Anywhere)

You do **not** have to run every phase linearly. Enter at Phase 0 on a new model, skip organs the model doesn't have, and loop back whenever a measurement surprises you.

```
[0. Anatomy & Budget] ──► [1. Ruler & Stock Baseline] ──► [2. Zero-Code De-Clouding]
                                                                  │
   ┌──────────────────────────────────────────────────────────────┘
   ▼
[3. Speculative Gearbox & Drafter] ──► [4. Unified-RAM & O_DIRECT] ──► [5. sm_121a & CX7 Kernels + Top-K]
                                                                               │
   ┌───────────────────────────────────────────────────────────────────────────┘
   ▼
[6. KL Microscope & Real-Work Gate] ──► [7. Poteto Diet + Carbon Fallback Audit + Z3 + c=4 Soak]
```

### Phase 0 — Anatomy Recon & Napkin Physics (30 Minutes, Zero Code)
Before downloading 200 GB or booting containers, inspect `config.json` + `model.safetensors.index.json` and answer five questions:
1. **What are the organs?**
   - *Backbone:* Pure Dense, Routed MoE (`num_experts`, `top_k`, `moe_intermediate_size`, `shared_expert`?), or Hybrid?
   - *Memory / Cache:* Standard GQA, DeepSeek `MLA` (compressed latent KV), or Hybrid `Mamba / GDN / Linear-Attn + Sparse/Full Attention`?
   - *Side Organs:* Multimodal vision/audio tower? Giant sparse lookup shards (`PLE` / `Engram` dictionary files)?
   - *Checkpoint Dtypes:* Which exact tensors are `NVFP4`, `FP8`, or `BF16`?
2. **Does it fit `1×` or `2×` Sparks with `≥20 GiB/node` free OS RAM + target context KV?**
3. **What is the theoretical decode ceiling?**
   $$\text{Theoretical Solo Step Floor} \approx \frac{\text{Active Weight Bytes Read per Step}}{\text{Effective Bandwidth } (\sim 230\text{ GB/s per Spark})} + N_{\text{layers}} \times t_{\text{all\_reduce}}$$
   Knowing this number upfront tells you immediately whether stock vLLM is running at `25%` of hardware physics (massive room to unleash!) or `85%` (diminishing returns).
4. **What speculative drafters exist on Hugging Face?** (`DFlash2`, `EAGLE-3`, built-in `MTP` weights, or a `0.5B–1.5B` sibling model?)
5. **What are the model's API quirks?** (Chat template, `<think>` parser, valid `reasoning_effort` values, tool-call parser).

### Phase 1 — Calibrate the Ruler & Stock Baseline
- **For `2× CX7` runs:** Run `ib_write_bw` + `nccl-tests` (`all_reduce_perf`) first and save the link receipt. Lock GPU clocks (`1,989 MHz`) on both `asus` and `msi`.
- Boot the cleanest **official stock `vLLM`** (or `SGLang` / `TensorRT-LLM` comparison point) that can load the checkpoint.
- Run `spark-bench` speed/telemetry + `3/3` greedy `T=0` `SHA-256` fingerprints + save `R1` reference logprobs (`kl_probe.py`) and an initial `R2` real-work baseline score.
- *Pivot check:* Compare stock latency against your Phase-0 napkin floor. Profile *where* the gap is (`nsys` / CUDA graph capture logs / CPU thread `psr` / `NCCL` wait time / Linux page cache).

### Phase 2 — Zero-Code De-Clouding Sweep
Turn official knobs systematically (one controlled change per run) before patching code:
- **Pin every process & worker to Cortex-X925:** `--cpuset-cpus="5-9,15-19"` on *both* Sparks (critical for `Ray`/`multiproc` workers and `NCCL` RDMA proxy threads).
- **Eliminate Unified-RAM double-parking:** Disable any `cpu_offload` flags; cap `--gpu-memory-utilization` (`0.75–0.82`) so OS `MemAvailable` stays comfortable with `0` swap.
- **Widen prefill chunks:** `--max-num-batched-tokens 16384` (or `8192` on huge-activation models) so 8K–128K prompts aren't spoon-fed.
- **Small-batch GEMM/MoE backend:** Test `Marlin` / `W8A16` / `W4A16` backends vs default `Cutlass`/`Triton` `W8A8`/`W4A4`.
- **Check prefix-cache block size math:** Verify `block_size` doesn't silently round to an awkward multiple (like `2,112`) that causes cache misses on 4K/8K boundaries.
- **Tune `2× CX7` NCCL env vars:** Verify RoCE GID index, `NCCL_IB_HCA`, `NCCL_PROTO=LL,LL128,Simple` for tiny decode packets (`4–32 KB`), and confirm `TP=2` runs inside **full/piecewise CUDA Graphs** without eager-mode sync breaks.

### Phase 3 — Speculative Decoding Gearbox & Lossless Drafter Diet
Because even `546 GB/s` is precious on a `100B–400B` model, checking `5–8` tokens in one weight sweep is the single biggest throughput multiplier:
- **Pick & graft the strongest drafter:** External multi-layer feature-tapping drafter (`DFlash2` / `EAGLE-3`) > tuned `MTP` (`MTP=2` often beats `MTP=3` if token #3 acceptance is `<25%`!).
- **Add the `Dynamic-K` concurrency gearbox:** High lookahead (`k=5..7`) at `c=1..2`, step down (`k=3..4`) at `c=3..4`, and `k=2..3` (or `0`) at `c=8+` so verification `M` stays inside the skinny bandwidth-optimal regime.
- **Lossless Drafter Body Diet (`V2.2` Law):** Quantize the *drafter's* linear weights (`nvfp4_weight_only` MLP + `fp8` attention) so drafting takes `<1 ms/round`—100% mathematically lossless to target output.
- **Iron Law (`V1 Step D`):** **Never quantize the drafter's own KV cache (`BF16` always).** Main brain gets `FP8` KV cache; tiny drafter keeps `BF16` KV cache so deep-position (`pos 4..7`) acceptance doesn't collapse.

### Phase 4 — Unified-RAM, Boot & SSD Architecture
- **`512B`-Aligned `O_DIRECT` Weight Loader (on BOTH Sparks):** Bypass Linux Page Cache during shard loading so `120–180 GB` of weights load in `~15–25s` at NVMe speed without leaving a duplicate page-cache shadow that triggers swap under load.
- **Sparse Lookup `O_DIRECT` AIO (If Present):** Any multi-GB Layer-0/1 lookup dictionary (`PLE` / `Engram`) stays off RAM and streams aligned slices from NVMe asynchronously.
- **Hybrid State Packing (If Present):** If the model mixes `Mamba / GDN / Linear-Attn` with attention, pack multiple aligned state checkpoints per `1,024`-token page (`patch 0009` pattern) so 128K–1M prefix caching stays `<200 ms` warm TTFT without eating RAM.
- **Persistent Startup Compiler Cache:** Persist `CuTeDSL` / `Triton` / `torch.compile` artifacts to disk on both nodes so restarts take `~60–90s` instead of `5–10 minutes`.

### Phase 5 — `sm_121a` Native Kernel Surgery, `CX7` Fusion & Runtime `top_k`
*Rule: Always benchmark candidate kernels in an isolated **64 MiB L2-flush CUDA-Graph microbenchmark** across `M = 1, 4, 8, 16, 20, 32` before integrating into vLLM.*
- **Skinny Decode/Verify Kernel (`M ≤ MAX_M`):**
  - For `FP8` MoEs: parameterized `O1` `sm_121a` `W8A16` covering `top_k` dynamically (`1..16+`) and `M` up to `c=4` speculative batch (`MAX_M=20..32`).
  - For `NVFP4` MoEs/Dense: native `sm_121a` `W4A16` (`NVFP4 + per-16 E4M3 scale → BF16` in registers, `0` spills) so `M=1..20` skips `A4` activation quantization completely!
- **Prefill Kernel (`M ≥ 1024/2048`):** Native `sm_121a` `FP8` or `NVFP4` TensorCore block-scaled GEMM/MoE with Z3-verified SMEM XOR swizzling (`0` bank conflicts).
- **2-Spark `CX7` Communication Surgery:** Audit per-layer `TP=2` `all_reduce` count. Eliminate redundant syncs (ensure `qkv` / `gate_up` split-K or MoE router + shared-expert + routed-expert combine fuses into **one** `all_reduce` per sub-layer, not two or three).
- **Runtime `top_k` Intelligence/Bandwidth Sweep (MoE Only):** Test `k_train` vs. `k + 25%` / `k + 50%` (with and without router norm scaling—never assume a paper's hook helps until A/B tested!). Measure 24-task coding/math/tool battery accuracy, `<think>` token length, DFlash/EAGLE acceptance delta, and real wall-clock time.

### Phase 6 — The Quality-First Microscope (`R1` + `R2` Gate)
Before declaring any configuration "Golden":
1. **`R1` Token-Level KL Probe (`bench/kl_probe.py`):** Measure forward KL divergence against the purest reference (`BF16`-spine baseline). If any spine compression or `NVFP4` layer causes KL spikes, isolate each tensor group (`Knob A/B/C` ablation) and restore offending spine tensors to `BF16`.
2. **`R2` Real-Work Audit (Daily Bilingual + Strict Local Subagent + Long-Context + Multimodal):**
   - Check strict JSON / `IFEval` constraint adherence (zero `# Reasoning` or markdown leaks!).
   - Check 20K–1M long-document fact updates and zero SSD swap (`0.00 MiB`).

### Phase 7 — Poteto Cleanup, "Carbon" Fallback Audit, `Z3` Proofs & `c=4` Soak
1. **Poteto Diet:** Strip rejected experiments and dead wrappers; keep every surviving optimization controllable via clean env vars in `launch.sh` so future A/B tests take one line.
2. **Adversarial "Carbon" Audit:**
   - Grep all C++/CUDA/Python hooks for hardcoded shapes (`hidden_size`, `top_k`, `MAX_M`, `tp_size=1` assumptions).
   - Inspect live startup backend tables + container logs on **both** Sparks under `c=1..8` load to verify **zero** silent fallbacks to generic Triton, eager PyTorch, or TCP sockets.
   - Verify `cuobjdump -sass` (`0` register spills) and `compute-sanitizer` (`0` OOB/race errors).
3. **`Z3` Formal Proofs:** Prove tile upper bounds, SMEM swizzle bank-conflict freedom, `O_DIRECT` alignment, PTX dequant bit-equivalence, and scheduler async lookahead bounds.
4. **Multi-Hour `c=4` Autonomous Soak (`run_agentic_soak.py`):** Run 4 concurrent real tool-using agent loops for hours with continuous SSH sidecar telemetry (`MemAvailable`, `Swap=0`, GPU temp/clocks, CX7 link errors, KV%, spec acceptance, and log fallback watchdog) + 1-command `systemd` rollback unit backed up beforehand.

---

## 5. The Wheel-Saver Ledger (12 Traps We Never Step On Twice)

| # | Trap We Hit (or Will See on `2× CX7`) | Symptom | Permanent Fix |
|---|---|---|---|
| **1** | **Linux EAS `A725` Core Parking** | `EngineCore`, `vllm-rs`, or `NCCL` proxy threads sit on cores `0-4,10-14` (`2.81 GHz`), inflating inter-graph & RDMA latency | Always launch Docker/workers with `--cpuset-cpus="5-9,15-19"` on every Spark |
| **2** | **Unified-RAM "CPU Offload" & Linux Page Cache** | `13–40+ GiB` of RAM vanishes into duplicate copies inside the same `128 GB` room; OS swaps under 1M load | Set `cpu_offload=false` everywhere + load `safetensors` via `512B`-aligned `O_DIRECT` |
| **3** | **Compressing the Drafter's KV Cache** | Turning draft `kv_cache_dtype` to `fp8` drops speed *backwards* as pos `4..7` acceptance tanks | **Main model KV = `FP8`; Drafter KV = `BF16` always** (only quantize drafter *weights*) |
| **4** | **Quantizing Dense Spine / `lm_head` (`T2-1`)** | High `tok/s`, but KL jumps and strict JSON calls leak `# Reasoning` headers or miss facts | Keep `lm_head`, router gates, norms & sensitive dense/attn spine in `BF16` (splice `BF16` shards onto `NVFP4` if needed) |
| **5** | **Stock `W4A4` / `W8A8` at Skinny Decode (`M ≤ 20`)** | Dynamic activation quantization wastes time at `1–4` users and adds `A4`/`A8` precision noise | Dispatch `sm_121a` **`W4A16` / `W8A16`** (`BF16` activations) for `M ≤ 20..32`; use `W4A8`/`W4A4`/`FP8-TC` only for prefill |
| **6** | **Silent `try/except` Kernel Fallbacks (`V2.31`)** | Changing `top_k` (`8 → 12`) or `TP=2` shard dims triggers a caught C++ `TORCH_CHECK`, silently running slow Triton forever | Log & fail loudly in dev; run live container-log watchdog for `fallback`/`RuntimeError` after every config change |
| **7** | **`MAX_M=1` Missing Speculative Verify** | Custom decode kernel only runs on non-speculative `1`-token steps, missing `M=8` (`c=1`), `M=16` (`c=2`), `M=20` (`c=4`) verify! | Size & cold-L2 benchmark skinny kernels across `M = 1..32` covering full `Dynamic-K` verify batches |
| **8** | **Awkward Hybrid Cache Page Rounding (`2,112`)** | `MTP=1` or misaligned hybrid block sizes round pages above prompt chunk boundaries → `0%` prefix-cache hits | Enforce power-of-two (`1,024`) page packing with `mamba_block_size % hash_block_size == 0` (`Z3` proved) |
| **9** | **Over-Expanding `top_k` Past Hallway Bandwidth** | Doubling `k=8 → 16` + norm hook hurts DFlash acceptance and adds `+38%` wall time on narrow bandwidth | Sweep intermediate steps (`+25%` / `+50%` plain first, no hook overhead) and judge by **stopwatch + accuracy** |
| **10** | **`NCCL` Using Only 1 CX7 Rail or TCP Fallback** | Single GB10 PCIe x4 root caps 1 RoCE HCA at `108.9 Gb/s`; missing `/dev/infiniband` drops `TP=2` to TCP (`15 tok/s`) | Always set `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` (`196.3 Gb/s` dual-rail, `MTU 9000`) and verify `NET/IB` in Phase 1 |
| **11** | **Client `reasoning_effort` Mismatch (`HTTP 400`)** | Agents (`Kimi`, `Pi`, `DSH`) send default `"medium"` to a model accepting only `none/low/high/xhigh` | Probe accepted `reasoning_effort` enum in Phase 1 preflight and map client profiles before rollout |
| **12** | **`systemd` Backslash Unescaping in JSON Flags** | `\\.` inside `--speculative-config` regex gets eaten by `systemd`, silently breaking draft layer quant matching | Use regex character classes `[.]` instead of `\\.` inside `systemd` unit arguments and assert match count at boot |

---

## 6. How to Kick Off the Very Next Model ("Day-0 Prompt")

Whenever you pick our next target checkpoint (for example, a `2× Spark CX7` `NVFP4` or `FP8` frontier model), we don't need ceremony—just point at the Hugging Face repo and say:

> *"Let's run Phase 0 from `docs/dgx-spark-custom-engine-workflow.md` on `<HF-model-id>` across `asus + msi` (`2× CX7`): inspect its shard anatomy and quant config, verify our CX7 RoCE link floor, calculate the `243 GiB` / `546 GB/s` theoretical ceiling, and tell me the highest-leverage attacks before we download or boot anything."*
