# Google Colab T4 playbooks (experimental)

Each playbook starts one model on a T4 runtime and serves it through an OpenAI-compatible API.

## Muse Glimmer on a Colab T4 (experimental)

Open the [Colab serving playbook](../examples/WayraLLM_Colab_1Click_Playbook.ipynb)
with a T4 GPU runtime, or run `python scripts/colab_1click.py` from this
checkout on that runtime. The launcher builds the native engine and serves
Muse Glimmer 1.5 30B Q4_K through `airllm.server`, with a Bearer-protected
Cloudflare Quick Tunnel. Set `WAYRA_API_KEY` privately to supply your own key,
or use the one generated for this session. Do not share the notebook output
containing the key. Use `--local-only` to skip the public tunnel.

The default is a 16,640-token context allocation with the drafter off; this
is not a 128k serving or performance claim. No remote shell or debug bridge
is started. Interrupt the launcher to stop inference and the tunnel.

## Qwen4-35B-A3B on a Colab T4 under a 3.9 GiB Monitored VRAM Budget (experimental)

Open the [Qwen4 Colab serving playbook](../examples/WayraLLM_Qwen4_35B_A3B_Colab_1Click_Playbook.ipynb)
with a T4 GPU runtime, or run `python scripts/colab_1click.py --preset qwen4-35b-a3b`.
The launcher verifies both `UD-IQ2_XXS` GGUF shards against pinned SHA-256
digests and tensor EOF boundaries (including local `--model`/`--ple` files by
default), compiles `libwayra_qwen4.so` against the host's highest-scoring `ggml`
CPU SIMD plugin, keeps the dense trunk plus a 1,450 MiB online-adapting
hot-expert bank and in-tree MTP draft block within a monitored `<= 3,900 MiB`
device VRAM budget (checked before download and sampled during model load
and serving; the launcher stops on the first over-budget or failed reading) while memory-mapping
cold experts and the 10.73 GiB PLE shard on the host, and serves authenticated
`/v1/chat/completions` (text-only, greedy, up to 2,048 tokens). Remote clients
using the Cloudflare Quick Tunnel should request `stream: true` so 15 s SSE
`: keep-alive` prefill heartbeats keep >100 s cold-disk first requests open.

On a Free Colab T4 VM (1 physical Skylake-X Xeon core / 2 threads @ 2.0 GHz,
12.67 GiB host RAM, 0 B swap), warm 192-token streaming decode averages
**5.6 tok/s** (5.5 s mean TTFT, 3.62–3.68 GiB / 3,709–3,769 MiB measured peak
VRAM, and ~2.15–2.44 GiB lower page-cache-inclusive `mmap` process RSS with
1.6x–1.8x faster TTFT than `llama-server b13040 -cmoe --moe-cache-mib 1300`).
On 1,024-token narrative prose, `llama-server --moe-cache-mib 1300`'s per-step
GPU LRU expert cache is faster (**7.6 vs 5.7 tok/s** at +2.15 GiB higher
page-cache-inclusive process RSS).

## Ternary Bonsai 2.5 27B on a Colab T4 under a 3.9 GiB Monitored VRAM Budget (experimental)

Open the [Ternary Bonsai 2.5 27B Colab serving playbook](../examples/WayraLLM_Ternary_Bonsai_2_5_27B_Colab_1Click_Playbook.ipynb)
with a T4 GPU runtime, or run `python scripts/colab_1click.py --preset ternary-bonsai-2.5-27b`.
The launcher verifies the official PrismML `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`
(`5.80 GiB` / `6,232,818,944` B, native 1.76-bpw ternary `PTQ1_0` with Walsh-Hadamard
folding and built-in MTP block 64, Apache 2.0) against pinned SHA-256 digests,
chat template hash, and exact tensor EOF boundaries. Each launch verifies and unpacks
PrismML's pinned `prism-b12397-30256a2` CUDA 12.8 release in a fresh private runtime
directory, ignores old executable caches (including marker-only caches), builds
WayraLLM's Level 3 native `libwayra_bonsai.so` engine (zero `llama_context`/`llama_decode`;
vocab-only tokenizer; double-buffered async PCIe GPU layer-streaming from read-only pageable
`mmap` via a strictly bounded `<= 8 MiB` (`2 × 4 MiB`) `cudaHostAlloc` page-locked staging
ring for layers `0..32`, with all 64 layers' norms/GDN/KV, GPU-resident `state_prev` compact
replay rollback, layers `33..63`, output head, and MTP block 64 resident on WayraLLM-owned
GGML GPU graphs; plus a standalone pure-CPU AVX2/AVX-512 `u8_fastbias` `PTQ1_0` + `Q4_0` MTP
block 64 engine with adaptive physical/SMT `WorkerPool`), and serves authenticated
`/v1/chat/completions` (text-only, greedy, `n_ctx=2048`, `--cpu-layers 33`, `n_draft=5`
default on GPU, `0..9` max; use `stream: true` over the Cloudflare Quick Tunnel).

The mapped 5.80 GiB model bank stays in pageable `mmap` (zero model-bank pinning; bounded
`<= 8 MiB` page-locked CUDA staging ring on CUDA only, with `/proc/<pid>/status` reporting
`VmPin=0 kB`, `VmLck=0 kB`). Legacy `WAYRA_PIN_HOST_LAYERS=1` requests are rejected; unset
it before launching. Exact prompt prefix reuse is enabled by default (`--no-reuse-cache`
disables it). The engine enforces a hard pre-flight and post-allocation GPU VRAM limit
(`--max-vram-mib 3900` default) and the launcher also samples device VRAM during load and
serving (targets 250 ms samples, 1 s query timeout) and stops on the first over-budget or
failed reading; sampling cannot catch every spike. Note that `scripts/colab_1click.py`
requires an NVIDIA CUDA runtime (`nvidia-smi` + `libggml-cuda.so`) even if `--cpu-layers 64`
is passed; for CPU-only hosts without a GPU, build `air_llm/airllm/csrc/build_bonsai.sh --cpu-only`
and run `python -m airllm.server --bonsai-model <gguf> --bonsai-cpu-layers 64` directly
(defaults to `use_mtp=True`, `n_draft=2`, and `--threads 0` auto physical/SMT topology).

**Level 3 measurements (`libwayra_bonsai.so`, exploratory 48–64 token probes; output checks are against the same native engine undrafted, distinct from full multi-horizon qualification):**
- **Free Colab T4 (15,360 MiB card, monitored `<= 3,900 MiB` / `~3.81 GiB` sampled VRAM, `n_ctx=2048`, `--cpu-layers 33`, `VmPin=0 kB`, `VmLck=0 kB`):**
  - Paired 33-layer sweep (`2 MiB`/slot, `3,833 MiB` sweep peak): draft depth `5` (default) hit **`8.03`** (`code_fib`, `55.3 tok/s` prefill), **`6.16`** (`prose_ml`, `46.3 tok/s` prefill), and **`8.47 tok/s`** (`long_ctx_code`, `50.8 tok/s` prefill), all matching undrafted native output. Draft depth `7` (opt-in) hit `9.95` / `10.72 tok/s` on code (matched) and `5.51 tok/s` on prose (diverged, cause unproven—so depth `5` remains the default).
  - Timing-only 33-layer sweep (`4 MiB`/slot = `8 MiB` total bounded staging, `3,831 MiB` sweep peak, no output checks): `8.49 tok/s` (`code_fib`, depth `5`, `35.0 tok/s` prefill); `10.02` (`code_fib`) and `11.13 tok/s` (`long_ctx_code`) at depth `7`.
  - Cold-start `colab_1click.py --local-only` loopback smoke verified `/v1/models` (`401`/`200`) and non-stream + SSE `/v1/chat/completions` (`200 OK`, `3,827 MiB` sampled peak).
- **Pure CPU (6-core Ryzen 5 3600, `0 B` VRAM, `cpu_layers=64`, standalone `airllm.server` / `WayraBonsai` with trusted verified GGUF, `VmPin=0 kB`, `VmLck=0 kB`, `6.00–6.03 GiB` tested process RSS):**
  - Native undrafted control (depth `0`): `3.97 / 3.99 / 3.94 tok/s` decode, `8.6 / 8.3 / 8.7 tok/s` prefill.
  - Native CPU MTP block 64 (depth `2` default): **`5.82 / 5.78 / 5.79 tok/s`** decode (`8.6 / 7.6 / 8.7 tok/s` prefill); all 13 drafted probes across depths `1–5` matched their undrafted native references (`0.000e+00` bit-exact `4a–4d` rollback).

**Archived v3 `libwayra_llama.so` observations (prior prototype, superseded by Level 3 `libwayra_bonsai.so`):** The measured
configuration used Zero-Split Matrix-Only Host Streaming (`-ngl 28`, `n_ubatch=64`, `Q8_0` KV,
on-GPU MTP `n_draft=3` + zero-VRAM copy-spans) under a monitored `<= 3,900 MiB` (`3.81 GiB`)
device VRAM budget on a Free Colab T4 VM (1 physical Skylake-X Xeon core / 2 threads @ 2.0 GHz,
`12.67 GiB` host RAM, `0 B` swap):
- **Cumulative stack comparison (`-ngl 28`, `128`-tok fixture, exact `128/128` IDs across all 4 arms):**
  `0.529 tok/s` (`OP_OFFLOAD=32` plain) → `0.943 tok/s` (`OP_OFFLOAD=1`) → `1.338 tok/s` (Zero-Split) → **`3.495 tok/s`** (`6.61×` for the full stack; the last stage adds both MTP3 and copy spans, `3,817 MiB` sampled peak VRAM, `0 KiB` `VmPin`/`VmLck`).
- **Matched-prompt 3-pair stack comparison (`129` tok, `3/3` exact output text SHA-256 matches):**
  **`3.63 tok/s`** mean vs `0.53 tok/s` unoptimized plain control (**`6.86×`** ratio-of-means, TTFT `1.77 s → 0.92 s`, `3,817 MiB` sampled peak VRAM, `0` major page faults).
- **Serving observations (`3,817–3,819 MiB` sampled peak VRAM, `0 KiB` `VmPin`/`VmLck`, `0 B` swap):**
  **`3.69 tok/s`** mean across 6 held-out 192-token requests (`0.90 s` mean TTFT, `0` major page faults) and **`3.15 tok/s`** mean across 3 balanced 1,024-token requests (`424` uninterrupted cached target steps directly recorded). Exact `64/64` greedy token-ID match was verified on the tested CPU FP16-KV oracle fixture (`median_rel_logit_err=0.004485`, `top1=1.0`). In separate unmatched-framing serving configurations under `<= 3,900 MiB`, `GGML_OP_OFFLOAD_MIN_BATCH=1`-tuned PrismML `llama-server` (`-ngl 26`, `3,707–3,713 MiB`, `+38` Jinja prompt tokens, different outputs) measured `1.57 tok/s` (192-tok) and `1.36 tok/s` (1,024-tok).

The final-logit/token parity observation on one fixture is not the Protocol §3 all-layer
residual check, which is still incomplete.
