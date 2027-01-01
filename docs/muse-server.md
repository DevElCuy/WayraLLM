# Muse Glimmer 1.5 30B: local chat server (experimental)

How to run the server, what each option does, and its limits. For speeds see the
[benchmarks](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-Muse-Glimmer-30B), for output quality the [Accuracy page](https://github.com/DevElCuy/WayraLLM/wiki/Accuracy).

## Start the server

Run from the source tree on Linux with the Python dependencies installed,
Jinja2, and a compatible llama.cpp HIP build (including `libllama` and GGML
plugins in `build-hip/bin`). Rebuild the native library for this version.
Use trusted GGUFs: the server renders the target's embedded chat template.

```bash
cd air_llm
export LLAMA_CPP=/path/to/llama.cpp
export LD_LIBRARY_PATH="$LLAMA_CPP/build-hip/bin:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash airllm/csrc/build_muse.sh
python -m airllm.server \
  --muse-model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-drafter /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-cpu-layers 48
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":256,"stream":true}'
```

## Options and behaviour

- Choose **one** backend per process (`--muse-model` or `--qwen4-trunk`).
  `/v1/models` lists the loaded model. Set `WAYRA_API_KEY` for Bearer auth.
  Omit `--muse-drafter` or set `--n-draft 0` for ordinary greedy decoding.
  Both skip loading the drafter in the server. A `WayraMuse` Python session
  can still load it once and vary `n_draft` between requests.
- The server drafts adaptively by default: each step it drafts 15 tokens, then
  verifies 3, 7 or 15 of them, whichever the drafter's confidence makes
  cheapest per expected token (`--n-draft` is the maximum, default 15). It also
  copies: when the output repeats a long stretch of the prompt, up to 64 tokens
  of the repeat are checked in one GPU pass. On an RX 6400 with 48 CPU layers, a
  512-token whole-file code edit decoded 2.8x faster (6.0 to 17.0 tokens/s,
  same text). Prose and rewrites gain little. Use `--muse-draft-policy fixed`
  (default `--n-draft 3`) and `--no-muse-copy-spans` for the previous behaviour.
  In Python, pass `draft_policy="adaptive", copy_spans=True` to `generate()`
  (its defaults stay fixed and off); `MuseChatBackend` uses the server defaults.
  Greedy text can still differ where the top two tokens nearly tie, since the
  CPU kernel for 8+ rows and the GPU pass round differently.
- The server keeps its cache between requests. A request prefills only the
  tokens after the longest prefix it shares with the previous one (that
  request's prompt and answer). In a chat, the earlier messages are reused and
  the previous answer is prefilled again, since only its visible text comes
  back. On the RX 6400, a follow-up to a 784-token code question reused 785 of
  888 tokens and its prefill took 3.6 s instead of 25.0 s. Reuse needs
  identical tokens. The date and effort setting sit at the top of the prompt,
  so a new day, another effort or another conversation starts almost fresh.
  With `--n-ctx` above 2048 this also works in long chats: the last 8,192
  positions that left the sliding-window cache are kept in ordinary memory
  (59 KiB each with the drafter). Cutting back further than that starts fresh.
  Prefill batches differ from a fresh request, so near-tie tokens can differ.
  The cache takes memory as the conversation grows: about 1.5 GiB for a full
  `--n-ctx 131072`. Leave that much free, or a long chat will start to swap.
  `--no-muse-reuse-cache` always starts fresh; use it if clients who share a
  server should not be able to tell from response times what others sent. In
  Python, pass `reuse_cache=True` to `generate()`.
- At start the CPU layers are converted to a smaller block format, without loss: 1 GiB
  less memory and about 9% faster writing, for 6 to 7 seconds more at start. They are
  then ordinary memory: the system can swap it out if it runs short, and two Muse
  processes do not share it. The file is used as it is when less than 2 GiB would stay
  available, or with `WAYRA_SMALL_BLOCKS=0`.
- The Muse server does not load PyTorch and uses the system's ROCm library. A Python
  program that imports torch before the engine gets the copy inside torch instead,
  which can keep one CPU core busy while idle.
- The server works on one conversation at a time. `--muse-saved-chats DIR` (off
  by default) saves the cache of every prompt it has read, so a conversation can
  be picked up again after another one, after a restart or after a crash. See
  [Saved chats](#saved-chats-storage-and-deployment).
- Text only, one generation at a time, no tools. `stream: false` returns JSON.
  Only `to=user` text is returned. The generation budget includes hidden tokens
  and framing, so a short limit can produce an empty response with `length`.
  Use `--muse-effort low` (default) or `medium`, `high`, `xhigh`.
  `--muse-direct` instead supplies the final-answer header; this changes the prompt.
  The server discards malformed recipient headers. Streaming clients should
  ignore SSE comments and treat an `error` event as failure, even after HTTP 200.
  `stream` must be a JSON boolean; token limits must be positive integers.
  Requests over 1 MiB receive HTTP 413. Each backend admits up to two POSTs
  (one generation at a time); extra requests receive HTTP 503 `model_busy`.
  Socket inactivity is limited to 30 seconds; this is not a generation timeout.
  Shutdown waits for active native calls. Use a process supervisor if you need
  a hard deadline.
- The server reads prompts in batches of 224 tokens and copies the next weights
  to the GPU while it computes the current ones. On the RX 6400 that reads a
  2,240-token prompt in 40 s. Batches of 224 use about 50 MiB more VRAM than
  128 and can change rounding, so near-tie tokens can differ. If memory is
  tight, use `--muse-prefill-batch 128` or increase `--muse-cpu-layers` (up to
  52); on a 4 GB card, use 50 with `--n-ctx 131072`. In
  Python the default is still 128; use
  `WayraMuse(..., cpu_layers=48, prefill_batch=224)`. When calling `decode`
  directly, chunk by `engine.prefill_batch` (legacy `MAX_BATCH` remains 128).
- The default fixed split keeps 48 of the 52 layers on the CPU. Pass
  `--muse-cpu-layers 0` (or `cpu_layers=0` in Python) to opt in to experimental
  automatic placement. In 13 layers every new token looks back over the whole
  chat; a copy of that history goes to the GPU first, in 8 bits, and the rest of
  the memory holds whole layers. As a chat grows, layers move to the CPU, and they
  come back for a short chat. Ordinary memory keeps the exact history. It tries to
  leave 256 MiB free for other programs (`WAYRA_SPARE_VRAM_MIB`); that is a target,
  not a guarantee. Tested on an AMD RX 6400; on an NVIDIA L4 only speed has been
  measured so far.
- **For fast chats beyond 32,000 tokens, build llama.cpp with
  `airllm/csrc/ggml_attention_fp32_sums.patch`.** Without it, attention on the GPU is
  added up in 16 bits. In a 129,000-token test chat that repeated the same code over
  and over, that made Muse's predictions worse; in one of 128,000 tokens without
  repeats there was no measurable loss. With automatic placement and
  `--n-ctx` above 32,768, the server tests the sums at start. If the sums are not
  precise it says so, and beyond 32,000 tokens it stops assigning CPU-layer global
  attention to the GPU's 8-bit history copy. The fixed split is unchanged. On an RX
  6400 with the patch, six replies in a 129,000-token chat were written at 4.1
  instead of 3.2 tokens/s when the candidate was constrained to the baseline tokens
  (forced replay, wait included). In free generation the candidate wrote 3.96
  tokens/s and matched 2 of 6 baseline replies exactly; one run per arm.
- By default Muse runs one CPU thread per real core. It asks the system which
  CPUs share a core, respects `taskset` and container CPU limits, and keeps
  each thread on its own core while it computes. Set the number with `--threads`;
  set `WAYRA_PIN_THREADS=0` to let the system place the threads, for example
  if other heavy programs run on the same CPU.
- A cancelled request keeps what it computed for the next request. A native
  graph failure instead requires reopening the engine or restarting the
  server: cached plans and partially written KV state may no longer be safe to
  reuse. The failed model disappears from `/v1/models` and new requests return
  HTTP 503 `model_unavailable`. Close or exhaust `generate_stream()` before
  starting another generation on the same engine.


## Saved chats: storage and deployment

`--muse-saved-chats DIR` writes to a folder in the background while the server
answers. Treat that folder like the data folder of a database.

| Option | Default | Meaning |
| --- | --- | --- |
| `--muse-saved-chats DIR` | off | The folder. It is created if missing. |
| `--muse-saved-chats-disk-gb` | 10 | Size limit. The least recently used blocks are deleted first. |
| `--muse-saved-chats-days` | 30 | Blocks not used for this long are deleted, checked hourly while the server runs; 0 keeps them. It goes by the system clock and is no guaranteed erasure. |
| `--muse-saved-chats-ram-gb` | 0.25 | Memory for blocks waiting to be written, freed once they are on disk. Anything above 0.25 keeps recent blocks in memory, which spares only the reading from disk. |
| `--muse-saved-chats-block` | 256 | Tokens per block, a multiple of 64 up to 2048. Smaller blocks share more between similar chats but make more files. |

- **Containers:** mount a persistent volume at the folder, for example
  `-v wayra-chats:/data/chats` with `--muse-saved-chats /data/chats`. Without one
  the chats disappear with the container.
- **Permissions:** the folder must belong to the user running the server and be
  closed to others (`chmod 700`), or the server refuses to start. The files
  contain the conversations and are not encrypted. Use an encrypted disk if that
  matters, and include the folder when you delete a user's data.
- **One server per folder.** A second one is refused. Use a local disk: the lock
  and the ordering of writes are not reliable on every network file system.
- **Space:** a conversation takes roughly 60 MB per 1,000 tokens at first and
  about 1.6 GB at 128k. The server stops saving when less than about 5 GB of the
  disk is free, logs a warning and keeps answering. Other programs can still
  fill the disk.
- **Crashes:** each block is a separate file, synced and then renamed, so a crash
  leaves no half-written blocks. Lost is what was still being written, normally
  the last seconds; while a long prompt is being read, up to the last 4,096
  tokens. Damaged files are detected by checksum and ignored.
- **Stopping:** Ctrl+C or SIGTERM finishes the pending writes: 1 to 2 seconds when
  idle. A running answer first has to reach the end of its current step, and a
  client that stopped reading can hold it for 30 seconds. Give a container a
  minute, for example `docker stop -t 60`; if it is killed earlier, only the
  pending writes are lost.
- **Several clients:** response times can tell a client that someone else sent the
  same text before, now also days later. Give clients who must not learn that
  their own server and folder.
- **Turning it off:** expiry runs only in a server that uses the folder. If you
  stop using the option, delete the folder yourself.
- **Backups are not needed.** Losing the folder costs only the time to read the
  prompts again. It is safe to delete it while the server is stopped.
- **Updates:** the files fit only the model and drafter files they were made with,
  and one block size. Others are ignored, count towards the limit and go first.

Compression is lossless and saves about 16%. A conversation continued on a later
day keeps the date it started with, since the date is part of the prompt, as
long as its first prompt is still saved.
