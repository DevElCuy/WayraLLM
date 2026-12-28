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
device VRAM budget (checked before download, after model load, and across 5 s
supervisor polls with a 3-strike sustained-overage stop) while memory-mapping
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
