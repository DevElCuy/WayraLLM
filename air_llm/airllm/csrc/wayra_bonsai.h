#pragma once

// Public C ABI for WayraLLM's Level 3 Native Ternary Bonsai 2.5 27B Engine (`libwayra_bonsai.so`).
//
// Conforms strictly to WAYRALLM_MODEL_PROTOCOL.md §1 Level 3 ("Own engine on GGML"):
//  - Never creates a llama.cpp context or calls llama_decode.
//  - Runs trunk layers [0 .. cpu_layers-1] directly on CPU from read-only pageable mmap (AVX2 PTQ1_0 + WHT).
//  - Runs trunk layers [cpu_layers .. 63], output head, and optional MTP block 64 on WayraLLM-owned GGML GPU graphs.
//  - Links libllama ONLY for vocab-only GGUF tokenization (`vocab_only = true`, zero weights, zero VRAM).
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Interface version bumped whenever the C ABI changes.
int32_t wbn_interface(void);

// Thread-local human-readable error message from the last failed C ABI call.
const char * wbn_error(void);

// Open a native Ternary Bonsai 2.5 27B session.
//   model_path:   path to verified Ternary-Bonsai-2.5-27B-PTQ1_0(-mtp).gguf
//   plugins_dir:  directory containing libggml-cuda.so / libggml-hip.so / libggml-vulkan.so (NULL or "" for CPU-only)
//   n_ctx:        context length in tokens (1 .. 131072)
//   threads:      CPU worker threads (0 = auto, one per physical core)
//   cpu_layers:   number of trunk layers to run on CPU (0 .. 64; 64 = pure CPU trunk)
//   kv_f32:       0 = FP16 KV cache (default), 1 = FP32 exact KV cache (oracle verification mode)
//   use_mtp:      0 = disable MTP block 64, 1 = enable MTP block 64 on GPU if present in GGUF
//   max_vram_mib: hard GPU VRAM budget in MiB (e.g. 3900 for 4 GiB cards; 0 = unbounded / default 3900)
// Returns opaque session handle or NULL on error (inspect wbn_error()).
void * wbn_open(const char * model_path,
                const char * plugins_dir,
                int32_t n_ctx,
                int32_t threads,
                int32_t cpu_layers,
                int32_t kv_f32,
                int32_t use_mtp,
                int32_t max_vram_mib);

void wbn_close(void * handle);

// Reset KV caches, GDN recurrent/conv states, rollback rings, and MTP state to position 0.
// Returns 0 on success, non-zero on error.
int32_t wbn_reset(void * handle);

// Returns 1 if the session is closed or poisoned after a fatal compute/rollback failure.
int32_t wbn_needs_reopen(void * handle);

// Session metadata getters.
int32_t wbn_n_vocab(void * handle);
int32_t wbn_n_ctx(void * handle);
int32_t wbn_n_past(void * handle);
int32_t wbn_cpu_layers(void * handle);
int32_t wbn_has_mtp(void * handle);
int32_t wbn_max_rollback(void * handle);
int64_t wbn_vram_bytes(void * handle);
// Human-readable GPU backend device description (or "cpu" when running CPU-only).
// Pointer remains valid until wbn_close().
const char * wbn_device_name(void * handle);

// Decode `n_tokens` contiguous tokens starting at current `n_past`.
//   rows_out:   number of trailing rows to project through output_norm + output.weight (0 .. min(n_tokens, 8)).
//               When rows_out == 0, advances KV/GDN state without computing output logits.
//   out_ids:    optional [rows_out] greedy argmax token IDs (required when rows_out > 0).
//   out_logits: optional [rows_out * 248320] full FP32 logits (may be NULL).
// Returns 0 on success, non-zero on error.
int32_t wbn_decode(void * handle,
                   const int32_t * tokens,
                   int32_t n_tokens,
                   int32_t rows_out,
                   int32_t * out_ids,
                   float * out_logits);

// Decode `n_tokens` and also capture all 64 trunk layer post-FFN residual vectors at the final token.
//   out_ids:            [1] greedy argmax token ID for the final token.
//   out_logits:         optional [248320] FP32 logits for the final token (may be NULL).
//   out_residuals:      optional [64 * 5120] FP32 residual outputs (layer 0 .. 63) for the final token.
// Returns 0 on success, non-zero on error.
int32_t wbn_decode_with_residuals(void * handle,
                                  const int32_t * tokens,
                                  int32_t n_tokens,
                                  int32_t * out_ids,
                                  float * out_logits,
                                  float * out_residuals);

// Exact bit-identical rollback of `n_drop` tokens from the latest batch (0 .. max_rollback).
// Restores both CPU and GPU GDN conv/state snapshots and decrements attention/MTP KV positions.
// Returns 0 on success, non-zero on error.
int32_t wbn_rollback(void * handle, int32_t n_drop);

// Propose up to `k` chained greedy draft tokens (1 .. 7) using MTP block 64 on GPU,
// anchored at `anchor_token` (the latest accepted token predicted at n_past - 1).
// Returns number of drafted tokens (>= 0), or -1 on error.
int32_t wbn_draft_mtp(void * handle,
                      int32_t anchor_token,
                      int32_t k,
                      int32_t * out_tokens);

// Copy 8 cumulative performance counters into `out_stats[8]`:
//   [0] cpu_s, [1] gpu_s, [2] mtp_s, [3] passes, [4] tokens, [5] drafted, [6] accepted, [7] rollbacks
void wbn_stats(void * handle, double * out_stats);

// Record speculative acceptance accounting from Python driver (optional telemetry).
void wbn_note_speculative(void * handle, int32_t drafted, int32_t accepted);

// ---------------- Vocab-only GGUF tokenizer API (zero weights, zero VRAM) ----------------
void * wbn_vocab_open(const char * model_path);
void   wbn_vocab_close(void * vocab_handle);

// Returns token count (>= 0), negative required capacity (-needed), or INT32_MIN on overflow.
int32_t wbn_vocab_tokenize(void * vocab_handle,
                           const char * text,
                           int32_t text_len,
                           int32_t add_special,
                           int32_t parse_special,
                           int32_t * out_tokens,
                           int32_t max_tokens);

// Returns byte count (>= 0), negative required capacity (-needed), or INT32_MIN on overflow.
int32_t wbn_vocab_token_to_piece(void * vocab_handle,
                                 int32_t token_id,
                                 int32_t special,
                                 char * out_buf,
                                 int32_t buf_cap);

// Copies EOG token IDs into out_ids (if non-NULL and cap >= count). Returns total count (or -1 on error).
int32_t wbn_vocab_eog_ids(void * vocab_handle, int32_t * out_ids, int32_t cap);

// Returns NUL-terminated chat template string from GGUF metadata (or "" if absent).
// Pointer stays valid until wbn_vocab_close().
const char * wbn_vocab_chat_template(void * vocab_handle);

int32_t wbn_vocab_bos_id(void * vocab_handle);
int32_t wbn_vocab_add_bos(void * vocab_handle);

#ifdef __cplusplus
}
#endif
