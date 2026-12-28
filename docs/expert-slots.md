# Expert slots for PhiMoE and OLMoE (experimental)

Mixture-of-experts models use only a few experts per token. These options keep recently used experts in
fixed GPU slots instead of reading them from disk each time.

## Fixed GPU expert slots for PhiMoE

For uncompressed PhiMoE checkpoints with separate, numbered expert modules, opt in with
`expert_cache_backend="slot"` and `expert_cache_gb=<GiB>` in `AutoModel.from_pretrained(...)`.
This experimental backend requires Transformers 5 and a CUDA or ROCm device. It keeps dense
weights on the GPU and copies routed experts from a host RAM bank into fixed slots, rather than
reading experts from disk during generation. The default path is unchanged. This option is **not**
for Kimi K3, Flash-Next, or other checkpoints that store their experts as packed 3D tensors.

The slot budget limits the GPU cache, **not** the host bank or total VRAM. The host bank holds all
experts in FP16/BF16, with two pinned staging slots and a 2 GiB host RAM reserve. AirLLM checks
available RAM (and visible Linux cgroup v2 limits) before allocating the bank and reports an error
if it won't fit. Phi-3.5-MoE-instruct needs a **75 GiB host bank**, or about **77.3 GiB of available
RAM** including staging and reserve. GPU memory must also fit dense weights, scratch slots,
and generation overhead. Reducing `expert_cache_gb` does not shrink the host bank.

To compare the two paths on a machine with enough RAM, VRAM, and storage, run:

```bash
python air_llm/examples/benchmark_expert_cache.py --expert-cache-backend none --output-json /tmp/phimoe-stream.json
python air_llm/examples/benchmark_expert_cache.py --expert-cache-backend slot --expert-cache-gb 0.75 --output-json /tmp/phimoe-slots.json
```

The benchmark pins the Phi-3.5-MoE-instruct checkpoint and records generated token IDs, timing,
and peak memory. This checkpoint and its layer splits can together take roughly 156 GiB of disk.
Before downloading the weights, obtain `config.json` and `model.safetensors.index.json` from the
same checkpoint revision and run the metadata-only startup estimate:

```bash
python air_llm/examples/preflight_phimoe_slots.py /path/to/metadata \
    --cache-mib 768 --vram-total-mib 4080 --vram-free-mib 4080 --disk-path .
```

This example deliberately uses all VRAM as an optimistic bound: the published Phi-3.5-MoE
checkpoint needs about 4,629 MiB at this slot budget, so it cannot run that configuration on the
4 GB RX 6400. Use measured free VRAM for a real preflight. Passing the estimate is not a guarantee
of fit during generation.

## Packed NF4 expert slots for OLMoE

```python
import torch
from airllm import AutoModel

model = AutoModel.from_pretrained(
    "allenai/OLMoE-1B-7B-0924",
    device="cuda:0",  # also the PyTorch device spelling on ROCm
    dtype=torch.float16,
    expert_cache_backend="slot",
    expert_cache_gb=1.75,
    expert_cache_format="nf4",
)
```

Requires Transformers 5 and bitsandbytes with a native GPU 4-bit GEMV kernel (tested with
bitsandbytes 0.50.2 and ROCm on RX 6400). WayraLLM packs the numbered checkpoint experts at
startup. The host bank, transfer buffers, and device cache stay packed, and single-token
decode multiplies those packed weights directly. Multi-token prefill expands only the routed
projections as needed. Dense weights stay at the requested dtype. On OLMoE-1B-7B, the expert
bank drops from 12 to 3.375 GiB; the uncompressed checkpoint and split files are unchanged.

This opt-in is lossy and separate from `compression='4bit'` (whole-layer shard storage).
Do not combine them. Use `expert_cache_format="native"` for unquantized slots. FP16 is a tested
choice for this OLMoE checkpoint and ROCm device, not a safe default for every BF16 model.

RX 6400, FP16 activations, 1.75 GiB cache budget, median of four runs per format:

| Prompt + generated tokens | Native slot decode | NF4 slot decode | End-to-end generation, native → NF4 |
|---|---:|---:|---:|
| 12 + 32 | 5.06 tok/s | 17.24 tok/s | 6.87 → 2.19 s |
| 585 + 16 | 4.23 tok/s | 13.02 tok/s | 6.18 → 3.28 s |

Decode excludes the first token; end-to-end generation includes it but excludes startup. The
cache held 149 native or 530 packed experts. Peak allocated GPU memory stayed below 2.84 GiB in
both modes. At the same **149 slots**, an NF4 budget of 502.875 MiB gave **12.23 tok/s** on the
12 + 32 workload at **1,459 MiB** peak allocation (median of two runs), versus 5.06 tok/s and
2,760 MiB for native slots. Greedy tokens matched on the two benchmark prompts; a separate
story prompt diverged. These are smoke checks, not a general quality result.

To compare the formats, run with `--expert-cache-format native` and `nf4`:

```bash
python air_llm/examples/benchmark_expert_cache.py \
    --model allenai/OLMoE-1B-7B-0924 --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 \
    --shard-dir /tmp/olmoe-shards --dtype float16 --no-host-warmup \
    --expert-cache-backend slot --expert-cache-gb 1.75 --expert-cache-format nf4 \
    --prompt '1, 2, 3, 4, 5, 6,' --max-new-tokens 32
```

PhiMoE also accepts `expert_cache_format="nf4"` for its numbered `w1`/`w2`/`w3` experts.
The same option is not a free speedup: with **real layer-0 weights** (`Phi-3.5-MoE`, 16 experts,
FP16, RX 6400), NF4 cuts the host bank from 24.0 to 6.75 GiB and a decode-step miss from 47.3
to 13.8 ms, but the relative error against a float32 reference grows from 0.03% (FP16) to 3.9%.
That weight error is close to the 4-bit Gaussian rate-distortion floor (~9.8%), so the codec is
near its limit. A calibration-only GPTQ pass cut held-out per-block error 23% in isolation, but
on a full 16-layer OLMoE model it made perplexity worse than plain NF4 (11.22 vs 11.13, BF16
10.86 on 4096 wikitext tokens), so it is not shipped.

The quality cost is small and tunable. Block size can be set per projection via
`expert_cache_blocksizes` (one integer, or a `(gate, up, down)` tuple) or
`--expert-cache-blocksizes` to the benchmark. Full 16-layer OLMoE perplexity on 4096 wikitext
tokens (BF16: 10.857):

| NF4 blocks (gate/up/down) | PPL | vs BF16 | Expert size | Decode miss |
|---|---:|---:|---:|---:|
| 64/64/64 | 11.127 | +2.49% | 42.19 MiB | 12.82 ms |
| 64/64/32 | 11.060 | +1.87% | 43.75 MiB | 13.19 ms |
| 32/32/32 | 11.045 | +1.74% | 46.88 MiB | 14.17 ms |

On OLMoE, shrinking the `down_proj` block to 32 recovers about 25% of the quality gap for +3.7%
bytes (paired t=-3.13 over 8 chunks), so `(64, 64, 32)` is the default. That advantage does **not**
reproduce on Phi-3.5-MoE: a full 32-layer streaming run over 8192 wikitext tokens gives BF16 7.322,
NF4 64/64/64 7.368 (+0.63%), 64/64/32 7.411 (+1.22%), 32/32/32 7.403 (+1.11%), and no pair
separates at paired t > 2. Treat block-size tuning as OLMoE-specific; on PhiMoE it is within noise.
Sizes and miss times are one PhiMoE expert on the RX 6400.
