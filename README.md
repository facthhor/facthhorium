# g0lden

g0lden (named Facthhorium until v0.6.2) runs Inkling 2 Mini on AMD GPUs with Loom, Qwen4-35B-A3B with a patched Super ROC, and Muse Glimmer 1.5 30B with a patched llama.cpp. It was tested on the Radeon 8060S (gfx1151).

v0.10.1 (unreleased): Muse Glimmer 1.5 takes about 1 GB less memory at 524,288 tokens of context, with the same output and speed, and a short message no longer waits for the long prompt of another chat (18 s before, 1 to 3 s now). See [verification/v0.10.1.md](verification/v0.10.1.md).

v0.10.0 (unreleased): Muse Glimmer 1.5 serves several chats at once from one 524,288-token pool. Three short chats decode at 104 tok/s together (73 with the same three slots on v0.9.0), a 50K chat beside two short ones at 83 (45), and one chat alone is as fast as before. See [Several chats on Glimmer](#several-chats-on-glimmer) and [verification/v0.10.0.md](verification/v0.10.0.md).

v0.9.0 (unreleased): Muse Glimmer 1.5 is faster in long agent sessions. With 50K to 100K tokens of context a decode round takes 5 to 12% less time and a short tool result is read in about 25% less. The engine no longer keeps a CPU core busy while it generates (107% to 13% of a core). See [verification/v0.9.0.md](verification/v0.9.0.md).

v0.8.0 (unreleased): faster Muse Glimmer 1.5. At 45 W and temperature 1.0, eight prompts average 58.9 tok/s (v0.7.1: 49.6); with 30K tokens of context, decode goes from about 30 to 34 tok/s and prefill from about 350 to 390 tok/s. See [verification/v0.8.0.md](verification/v0.8.0.md). [DENSE-MODELS.md](DENSE-MODELS.md) collects every optimization, what it gained, what failed, and how to port them to the next dense model.

v0.7.1 (unreleased): Muse Glimmer 1.5 support (`serve-muse.sh`, `muse/`; see [Muse Glimmer 1.5 on llama.cpp](#muse-glimmer-15-on-llamacpp)). Meta's official INT4 weights run as W4A8 on the GPU's int8 matrix cores, with the DFlash2 drafter, vision and a 524,288-token context in about 22.9 GB, and the global-layer KV cache in the INT4 format the model was trained with.

v0.7.1 (unreleased): rati0's h0t, pause and model_yield work on Qwen4 again. The launcher turns Super ROC's disk tier on by default (12 GiB under `~/.local/share/g0lden/cache`, 0.5 GiB of RAM); it never needed a raised locked-memory limit, the 32 MiB RAM budget was what made captures fail. A slot save is answered with a small marker file in rati0's slot folder and the disk tier holds the state: after an unload or a restart the next turn restores the nearest checkpoint (94,633 tokens: 2.4 s instead of 54 s). The patch adds llama-server's `/tokenize` and `/apply-template` and lets `/completion` take token ids, `n_predict` 0 and `stream`, which is what h0t bakes a head with; a 23,182-token head came back in 0.96 s after an unload. Details in `verification/v0.7.1.md`.

This is v0.7.0, the first release since v0.5.4 (it includes the v0.6.x previews and v0.6.2). Qwen4-35B-A3B support (`FACTHHORIUM_MODEL=qwen4`) runs on a patched Super ROC 0.25.0 in a ROCm container with GSQ-RCO IQ3_XXS or IQ3_S weights, a Q8 or FP4 KV cache that parallel chats share (rati0 runs three chats on one 512,000-token FP4 pool), vision and MTP drafting, and it passed the checks in `verification/` with requests up to 484,370 tokens. The Qwen4 items under [Remaining](#remaining) are open (a conversation is kept across a model_yield only when the locked-memory limit allows the disk tier; MTP depths other than 2 untested). Inkling 2 Mini is the mature path and the default. The notes below go back to v0.4.0, newest first.

v0.7.0: Qwen4 is faster. The engine is Super ROC 0.25.0 (was 0.22.7) with the patch rebased, and the patch adds three kernel changes: a decode step's dense projections decode each weight block once for all the rows it verifies (`FACTHHORIUM_DENSE_MULTI`, bit-exact), the MTP head's prompt pass runs its eight-row pieces in one launch (bit-exact), and the launcher puts GSQ's Q5_K and IQ4_XS dense projections on Super ROC's F16 matrix-core route for prompts (`SUPERROC_FN_KQ_DENSE=1`; wikitext paired +0.0002 +/- 0.0021 nats, within noise). Through llama-swap with three chats sharing the 512,000-token FP4 pool: greedy decode 81.8 tokens/s after a 29K prompt (v0.6.2: 74.7), 81.7 after 117K (71.8), 74.6 after 351K (70.4) and 80.5 after 484K (69.0); time to first token 81.0 s for 117K tokens (87.9) and 289.7 s for 351K (309.0). Needles, vision and tool calls pass as before. It also fixes a memory leak of the shared KV pool since v0.5.3: on this GPU, rows a chat gives back (an idle chat evicted for a longer one) stayed allocated until the engine stopped, so the pool could hold one high-water mark per chat instead of one budget. The full 512K gate, which v0.6.2 failed on memory at the 484K request after evicting two chats, now passes it with 4 GiB of RAM free (details in `verification/v0.7.0.md`).

v0.6.2 (no separate release; part of v0.7.0): the engine is now called g0lden and ships inside rati0 (as its `g0lden` submodule). `serve-g0lden.sh` is the new launcher name; `serve-facthhorium.sh`, the `FACTHHORIUM_` settings and the `pi/facthhorium-images.ts` file keep working, and a `G0LDEN_` setting is read as the `FACTHHORIUM_` one it names. The Qwen4 launcher can now keep conversations on disk across an unload with Super ROC's disk tier (`--cache-disk`, at most 2,048 tokens read again after a restart), but only when the user's locked-memory limit covers the snapshots' pinned RAM (`FACTHHORIUM_CACHE_RAM_GIB`, default 4). The default 8 MiB limit does not, so the launcher logs that the tier is off and why (see [Remaining](#remaining)). Also: an engine memory trace (`FACTHHORIUM_MEM_TRACE`), snapshots that respect real host RAM, and llama-server, Loom and Super ROC logs rotated at 10 MB.

v0.6.1-preview: Long Qwen4 agent chats read their whole conversation again less often, and a chat that must read again mostly reads the n-gram table from memory instead of the SSD. Three changes in the patch (details and runs in `verification/v0.6.1-preview.md`):

- The model sometimes samples a split of its own text that the tokenizer does not make (`<` `Carried` where re-tokenizing gives `<Car` `ried`). The client sends the reply back as text, so the next prompt left the chat's live state inside the reply, and since Qwen4 is recurrent the whole conversation was read again (96 s at 122,823 tokens; about four times in 2.5 days of agent work). With `FACTHHORIUM_REALIGN_REPLY` (on in the launcher) the server swaps the generated tokens back in when they spell the same bytes, and the turn continues its state. In a test with 16 seeded code replies, every reply that came back byte-identical but tokenized differently continued its state; replies containing U+FFFD (bytes that are not valid UTF-8, so the text differs from the tokens) cannot.
- A chat whose request still misses its own state now takes that state's slot, which frees its pool rows at once. Before, it took the empty slot and the pool evicted another idle chat, whose next turn then read its whole prompt again (77 s for 65,245 tokens in the log). In a three-session test, the idle chat's follow-up went from 13.8 s (19,742 tokens read again) to 0.30 s.
- The n-gram table is read one 4 KiB disk page per row through a row cache. Super ROC's cache is direct-mapped and holds 1,048,576 rows, while a 125K-token chat gathers about 1.2M distinct rows, so reading such a chat again still fetched 630,559 rows from the SSD. The launcher now sets a 200 MiB cache in 8-way LRU sets (`FACTHHORIUM_NGRAM_CACHE_MIB`, `FACTHHORIUM_NGRAM_CACHE_WAYS`, 2.7M rows): 22,309 rows from disk for the same re-read, and 5.1 GB instead of 8.1 GB read over a replay of two real agent sessions. It costs about 145 MB of RAM. Prompt reading speed is unchanged (1,251 against 1,249 tokens/s), and the SSD stayed at 37 °C on average either way.

Decode and prefill are unchanged by these three (interleaved rounds, identical sampled replies token for token).

The launcher also turns on Super ROC's MTP draft cutoff (`LFN_MTP_P_MIN=0.7`): the second draft token is proposed only when the MTP head is at least 70% sure of it. It changes only which drafts are proposed, so sampled output keeps its distribution. One chat decoding with pi's thinking sampling went +2.0% and +3.3% faster on short prompts (two interleaved rounds) and was unchanged after a 94K-token prompt (76.9 against 76.8 tokens/s). Two chats decoding at once ignore it.

v0.6.0-preview: Qwen4 is faster. The engine is Super ROC 0.22.7 (was 0.22.2) with the same patch rebased, and it drafts with Qwen's December 7 MTP head. Prompts are read 4,096 tokens per step (was 2,048), and Super ROC's exact Qwen4 recipe (`SUPERROC_RECIPE=family`) is on. Sampled requests now pick their draft length for the chats decoding at the moment, not for every configured session (`FACTHHORIUM_MTP_SAMPLED_LIVE`, the patch's switch). With pi's thinking sampling and three sessions configured, one chat decodes at 70.2 tokens/s on short prompts (v0.5.4: 66.3) and 75.3 after a 97K-token prompt (70.9). These changes leave the model's numbers bit-identical to v0.5.4: wikitext perplexity and argmax hits 5.42 and 5,032 hits on 2K chunks, 7.21 token by token. Prompts are also read faster: a 32K prompt went from 1,216 to about 1,470 tokens/s. The larger prefill chunk takes 0.56 GiB more GPU memory, so the default context is now 307,200 (was 327,680): with the pool full it uses 0.31 GiB more than v0.5.4.

GSQ's routed experts now read prompts on the GPU's F16 matrix cores (`FACTHHORIUM_IQ_F16`, the patch's new switch). Before, they ran through Q8_1 tiles, which round each activation to 8 bits. Super ROC's F16 kernel handled only Q4_K and Q6_K; the patch adds the six i-quant types GSQ uses and Q5_K. Measured in alternating rounds against the Q8_1 tiles (which ran below their earlier 1,470 tokens/s in these rounds), this reads prompts 9% faster at 32K (1,413 against 1,297 tokens/s, five rounds each) and 13% faster at 98K (1,346 against 1,187), with steadier speed. Decode steps run the same kernels as before. Only draft checks of more than 8 rows take the route, which happens when three chats verify drafts at once. The numbers are no longer bit-identical, because the text that follows a prompt reads the cache the route computed: wikitext perplexity is 6.79 against 6.77 on 32 chunks of 2K, and 7.20 against 7.21 token by token. The patch also adds an exact F32 computation of the experts as a reference. Against it, neither route is off by more than noise, and per token the F16 route is the closer one (verification has the per-token comparison). The UD-IQ4_XS trunk keeps the Q8_1 tiles, untested on the new route. Inkling 2 Mini is unchanged. Details in `verification/v0.6.0-preview.md`.

v0.5.4-preview: When Qwen4's shared KV pool runs short, the server now evicts the idle chat that is cheapest to read again, the smallest that alone frees enough, instead of the one idle longest. A long chat that waits while shorter ones run, such as an agent's orchestrator waiting on its subagents, is the one idle longest, so the old rule evicted it first. In a test with three sessions, the old rule made a 28,259-token chat read its prompt again (23.3 s to the first token), and the new rule evicted a finished 9,249-token chat instead (the long chat went on after 0.16 s). Three and four sessions sharing the pool are now measured: each session beyond two costs about 0.15-0.3 GiB of system memory, and one or two chats decode as fast as with two sessions configured. Inkling 2 Mini is unchanged. See [Parallel chats](#parallel-chats-and-the-shared-kv-pool).

v0.5.3-preview: Qwen4 (`FACTHHORIUM_MODEL=qwen4`) can serve two chats at once from one shared KV pool, like llama.cpp's `--kv-unified`: with `FACTHHORIUM_SESSIONS=2` the sessions share the whole `FACTHHORIUM_CONTEXT` (327,680 tokens by default), so one chat can use all of it while the other is small, instead of each session getting a fixed half. The pool's memory is mapped as chats grow and given back when a session is reset, so after load 3.9 GiB more system memory is free than with v0.5.2's two fixed sessions of 163,840, and with the pool full it uses no more. Decode and prefill speed are unchanged. When the chats together need more than the pool, an idle chat is evicted, and its next turn reads its prompt again; if both are running, the request that needs more fails with "KV pool is full". `FACTHHORIUM_KV_SHARED=off` keeps v0.5.2's fixed sessions. Inkling 2 Mini is unchanged. See [Parallel chats](#parallel-chats-and-the-shared-kv-pool).

v0.5.2-preview: Qwen4 (`FACTHHORIUM_MODEL=qwen4`) now runs ISTA-DASLab's [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) weights by default: 2.4 GiB less GPU memory than Unsloth's UD-IQ4_XS at the same context, about the same decode speed after new i-quant expert kernels (70-81 tokens/s on short replies), and 0.6-1.8% higher wikitext perplexity. The memory goes to context: the default is now 327,680 tokens (was 225,280), which leaves about 4 GiB of system memory on a 32 GB machine, and retrieval found all 4 facts at 318,054 tokens. The model's own window is a native 1,048,576 tokens (no RoPE scaling), and `FACTHHORIUM_CONTEXT` now accepts up to that. `FACTHHORIUM_WEIGHTS=ud-iq4xs` keeps the v0.5.1 weights. Inkling 2 Mini is unchanged. See [Qwen4 on Super ROC](#qwen4-on-super-roc).

v0.5.1-preview: It adds a second model on a second engine: `FACTHHORIUM_MODEL=qwen4` serves Qwen4-35B-A3B (Unsloth's UD-IQ4_XS) with its own kernels, a patched [Super ROC](https://github.com/kingjones30/superroc) in a ROCm 7.2.4 container, behind the same relay; Inkling 2 Mini and its Loom programs are unchanged. With a Q8 KV cache added to Super ROC it holds a 225,280-token context with vision and MTP drafting on a 32 GB machine, decodes at 73-87 tokens/s on short replies and prefills about 1,170 tokens/s at 117K-179K tokens (see [Qwen4 on Super ROC](#qwen4-on-super-roc)). For Inkling, v0.5.1 skips dead verify rows in the UD-IQ4_XS coda experts too, sets Loom's memory budget from `FACTHHORIUM_MEMORY`, logs why a turn missed the prefix cache, and keeps a slot "save" in place for rati0's model_yield (park and restore instead of unload).

v0.5.0-preview: Its default presets, `km-q8` (UD-Q4_K_M) and `xs-q8` (UD-IQ4_XS), decode with the [DFlash2](#dflash2) drafter instead of DSpark: faster than DSpark on average at every context length tested, from short prompts (+28%) to 260,761 tokens (+49% to +69%). LoRA adapters now work with every preset, including UD-IQ4_XS. The v0.4 DSpark presets remain (`km-q8-dspark`, `xs-q8-dspark`, `xl-q8` and the FP16 presets). You choose the preset, the context, vision on or off, the draft depth (DSpark presets), the default output limit and an optional LoRA adapter from the server's environment (see [Settings](#settings)). The default runs UD-Q4_K_M with a Q8 cache, DFlash2 and a 262,144-token context. What is still missing before a final release is listed under [Remaining](#remaining).

v0.5 also adds the UD-IQ4_XS weights (1.17 GiB less GPU memory than UD-Q4_K_M) and a relay fix: when Loom refuses a request because the context it would keep leaves too little room for `max_tokens` ("insufficient completion capacity", seen at ~181K tokens in a long agent session), the relay retries with a smaller `max_tokens` and otherwise reports a context overflow, so the client compacts instead of failing.

v0.4.1 adds llama.cpp LoRA adapters for the attention projections, such as [harness-hub's pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF) (see [LoRA adapters](#lora-adapters)), and tool calls whose JSON is malformed no longer fail the turn. Requests that name no reasoning effort now get 0.9 (`high`), the default of Thinking Machines' chat template, instead of 0.99 (`max`), Facthhorium's default since v0.2.1; `xhigh` and `max` still mean 0.99. Everything else is v0.4.0.

- At temperature 1, top-k 0 and top-p 1, the sampler draws from all 200,058 tokens. It sums probability mass across 32 GPU workgroups.
- Single-token decode spreads the output-head work across 96 GPU lanes and the attention maximum reduction across 32 lanes.
- The tool parser skips the argument body until a call is complete. Stray bytes after a complete call's JSON no longer fail the turn. A call whose JSON is malformed (an unclosed `}`, an unescaped quote) no longer fails the turn either: the strict JSON parser only sees bodies a validator has accepted, and any other body becomes a call with the generated text as its arguments, which the client can repair or answer with a tool error. The HTTP relay sends a keepalive every 15 seconds of silence and reports interrupted streams without replaying partial tool calls.
- Loom reserves a request's whole `max_tokens` before it starts. Pi sends 65,536 with every request, so long conversations were refused while far from full. When a request is refused only for that reason, the relay now retries it once with `max_tokens` cut to the context that is left, if at least 8,192 tokens remain. Otherwise the refusal ("compact history") goes through and the client compacts.
- The vision path accepts images using the Inkling FP16 projector.
- With a Q8 cache, the eight global attention layers store K and V as int8 values with one FP16 scale per 32 values: 17 KiB per token instead of 32 KiB. The sliding-window rings and the drafter cache stay FP16.
- The UD-Q4_K_M presets run the four coda layers whose gate-up experts are Q5_K with Q5_K kernels: v0.2.1's decode kernel and Q5_K versions of upstream's prefill kernels. They need 1.06 GiB less memory than UD-Q4_K_XL and decode as fast.
- The UD-IQ4_XS presets (`xs-q8`, `xs-q8-dspark`, `xs-f16`; see MODIFICATIONS.md) run the coda layers' IQ4_XS, Q4_K, Q5_K, Q5_0 and IQ4_NL experts and the Q6_K output head natively and convert 19 Q6_K/Q5_K attention tensors to Q8_0 when they load. With DSpark, `xs-q8-dspark` held 17.70 GiB of GPU memory after warmup against 18.87 GiB for `km-q8-dspark` (2026-12-01), passed 4/4 vision checks, the tool call, 3/3 math and 1/1 code problems and all 4 retrieval facts at 36,694 tokens, and decoded 7% slower in the same session.
- DSpark presets: the drafter proposes 3 tokens per step. The target verifies them with the same full-vocabulary sampler. At depth 3, greedy output can drift from depth 0 within a few hundred characters because verification computes in batches. Both settings repeat exactly for the same request.

## Computer use

Each chat request can contain up to 16 images across its message history. Each image can be up to 8 MiB compressed, with a maximum width or height of 4,096 pixels. The HTTP request limit is 32 MiB.

For long rati0 computer-use sessions, load the included Pi extension (`pi -e ./pi/facthhorium-images.ts`). When a request would exceed 16 images or 24 MiB of image data (the HTTP limit is 32 MiB), it replaces the oldest historical observation images with text markers in the outgoing request, in runs of 12 MiB, counting each image as at least 1.5 MiB: for ordinary screenshots that is 8 at a time, so 9 to 16 images remain. Between those batch trims the earlier request stays byte-identical, so Loom's prefix cache keeps serving it instead of reprocessing the whole conversation on every action. It preserves the saved session, user attachments and the current batch of tool results. If those images alone exceed the limit, split them across requests.

## Setup

On Linux, install `libseccomp.so.2`, then install the runtime with `pipx install "hrx-loom[hf]==0.2.0"` using the [pinned hrx-system source](https://github.com/ROCm/hrx-system/tree/e9cc3017765171611afe609cb92744602cf7cace). This package provides `loom-serve`; put it on your `PATH`. From the repository root, fetch the tokenizer and model files.

```sh
curl -fL 'https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom/resolve/9b1eedd839ec3d648031f81256fd5fcdd4cf6c10/tokenizer.json' -o tokenizer.json
```

Fetch the target weights for your preset (UD-Q4_K_M for the `km-*` presets, UD-Q4_K_XL for `xl-*`, UD-IQ4_XS for `xs-*`), the projector and the DSpark drafter from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) into `parameter/`, and for `km-q8` and `xs-q8` the DFlash2 drafter from [ufrik/Inkling-2-Mini-Dflash2-GGUF](https://huggingface.co/ufrik/Inkling-2-Mini-Dflash2-GGUF):

```sh
mkdir -p parameter
# km-q8 and km-f16
curl -fL 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/ea0c79b2ecd73669e774c8519b79bfabfddbc027/Inkling-2-Mini-UD-Q4_K_M.gguf' -o parameter/Inkling-2-Mini-UD-Q4_K_M.gguf
# xl-q8 and xl-f16
curl -fL 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/ea0c79b2ecd73669e774c8519b79bfabfddbc027/Inkling-2-Mini-UD-Q4_K_XL.gguf' -o parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf
# xs-q8 and xs-f16: the Old_Support copy (the tensor layout Facthhorium reads)
curl -fL 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Old_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file' -o parameter/Inkling-2-Mini-UD-IQ4_XS.gguf
curl -fL 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/ea0c79b2ecd73669e774c8519b79bfabfddbc027/dspark-Inkling-2-Mini-Q8_0.gguf' -o parameter/dspark-Inkling-2-Mini-Q8_0.gguf
curl -fL 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-F16.gguf' -o parameter/mmproj-F16.gguf
# km-q8 and xs-q8: the DFlash2 drafter (1.0 GB, SHA-256 2407193231dea04b7d874e1a2101d34ce97e07a40843e355939d123b4318c186)
curl -fL 'https://huggingface.co/ufrik/Inkling-2-Mini-Dflash2-GGUF/resolve/ff37ba0f6cb12f53caf4fb88ad8289e9c2e1f303/Inkling-2-Mini-DFlash2-Draft-BF16.gguf' -o parameter/Inkling-2-Mini-DFlash2-Draft-BF16.gguf
```

Start the server on a loopback port (the caller, such as llama-swap, supplies the port):

```sh
./serve-facthhorium.sh 8080
```

## Settings

Set these in the server's environment, for example `FACTHHORIUM_PRESET=xl-f16 FACTHHORIUM_CONTEXT=65536 ./serve-facthhorium.sh 8080`. The server checks them when it starts and stops with a message if a value is out of range. They apply until the next start.

| Variable | Values | Default |
|---|---|---|
| `FACTHHORIUM_MODEL` | `inkling` or `qwen4` (see [Qwen4 on Super ROC](#qwen4-on-super-roc) for its settings) | `inkling` |
| `FACTHHORIUM_PRESET` | `km-q8`, `xs-q8` (DFlash2); `km-q8-dspark`, `xs-q8-dspark`, `xl-q8`, `km-f16`, `xl-f16`, `xs-f16` (DSpark); `km`, `xl` and `xs` mean `km-q8`, `xl-q8` and `xs-q8` | `km-q8` |
| `FACTHHORIUM_CONTEXT` | context cap in tokens, larger than the output limit and up to 1,048,576 | the preset's cap below |
| `FACTHHORIUM_VISION` | `on` or `off` | `on` |
| `FACTHHORIUM_DRAFT_DEPTH` | DSpark presets: 0 to 3, 0 runs the target alone; DFlash2 presets: 7 only | 3 (DSpark), 7 (DFlash2) |
| `FACTHHORIUM_MAX_TOKENS` | output limit for requests that don't set `max_tokens` | 4,096 |
| `FACTHHORIUM_LORA` | a llama.cpp LoRA adapter GGUF, relative to the server or absolute; every preset | none |
| `FACTHHORIUM_LORA_SCALE` | adapter scale above 0 and at most 4, as llama.cpp's `--lora-scaled` | 1 |
| `FACTHHORIUM_MEMORY` | Loom's memory budget with `serve.sh` (`RATI0_LOOM_LIGHT=1`), e.g. `24gib` or `24576mib`; Loom grows to it whatever the context, so on a 32 GB machine it sets what the desktop keeps | `26gib` |
| `FACTHHORIUM_LOG_DIR` | where logs go | `logs/` beside the server |

Each preset's default cap is the largest context tested on a 32 GB machine with a 512 MiB VRAM carve-out, with room left for the image projector:

| Preset | Weights | KV cache | Context cap | Longest request tested | Peak GTT | System memory available |
|---|---|---|---:|---:|---:|---:|
| `km-q8` (DFlash2) | UD-Q4_K_M | Q8 | 262,144 | 260,761 tokens | 24.1 GiB | 3.6 GiB |
| `xs-q8` (DFlash2) | UD-IQ4_XS | Q8 | 262,144 | 260,761 tokens (prefill chunk 2048, see below) | 23.9 GiB | 2.2 GiB |
| `km-q8-dspark` | UD-Q4_K_M | Q8 | 262,144 | 261,907 tokens | 24.4 GiB | 3.3 GiB |
| `xs-q8-dspark` | UD-IQ4_XS | Q8 | 262,144 | 260,761 tokens (prefill chunk 2048) | 24.2 GiB | 1.8 GiB |
| `xl-q8` | UD-Q4_K_XL | Q8 | 229,376 | 229,107 tokens | 25.0 GiB | 2.8 GiB |
| `km-f16` | UD-Q4_K_M | FP16 | 163,840 | 163,607 tokens | 25.1 GiB | 2.4 GiB |
| `xl-f16` | UD-Q4_K_XL | FP16 | 131,072 | 122,593 tokens (v0.3.0) | 24.7 GiB | — |
| `xs-f16` | UD-IQ4_XS | FP16 | 163,840 (untested) | — | — | — |

The v0.5 rows were measured with desktop applications open: system memory available is the lowest value during the request, peak GTT includes the desktop's own GPU memory, and the two 260K UD-IQ4_XS runs (2026-12-01) used a 2,048-token prefill chunk (`prefill_capacity` in the card) to stay above the test harness's 1.75 GiB safety limit; the presets ship with 4,096, which needs about 0.5 GiB more during the prefill of a very long request.

GPU memory (GTT) grows by about 21 KiB per token of context with Q8 and 35 KiB with FP16, including the drafter's own cache. The image projector loads only when a request contains an image and adds about 0.6 GiB. A larger context than the preset's cap starts with a warning; on a machine with less memory, lower it. Requests whose input plus `max_tokens` exceed the cap are refused with a "compact history" error, after the relay's retry described above. The model itself accepts up to 1,048,576 tokens.

`FACTHHORIUM_VISION=off` serves text only: Loom never loads the projector and refuses requests with images. Text output is the same as with vision on.

Q8 and FP16 give the same answers on short prompts most of the time but not token for token: Q8 rounds every stored K and V value, and against FP16 it picks the same next token at 99.1% of positions (teacher-forced). Q8 needs 15 KiB less per token, which buys about 98,000 more tokens of context on 32 GB: 262,144 against 163,840 with the UD-Q4_K_M weights.

Relay diagnostics and timing records go to `llama-server.log` in the log directory; Loom stderr goes to `facthhorium-loom-serve.log`. For rati0's speed card, set `FACTHHORIUM_LOG_DIR="$HOME/.local/share/ai-workspace/logs"` in the launcher environment. The run header there names the weights, the context and the settings.

## Qwen4 on Super ROC

`FACTHHORIUM_MODEL=qwen4` serves Qwen4-35B-A3B instead of Inkling 2 Mini, on a separate engine with its own kernels: [Super ROC](https://github.com/kingjones30/superroc) 0.25.0 (MIT) with `superroc/facthhorium-qwen4.patch`, run in a ROCm 7.2.4 container (podman) behind the same relay. The patch lets Super ROC read two llama.cpp GGUFs, adds a Q8 KV cache (int8 values with one FP16 scale per 32, 544 bytes per 512-value row instead of 1,024; 12.35 KiB per token of context) and lets parallel sessions share one KV pool (see [Parallel chats](#parallel-chats-and-the-shared-kv-pool)). `FACTHHORIUM_WEIGHTS` picks the trunk:

- `gsq-iq3xxs` (default): ISTA-DASLab's [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0), 3.25 bits per weight. A gradient-based search picked a type per tensor: IQ1_M to IQ3_S for the routed experts, IQ4_XS to Q8_0 for the dense tensors. The patch decodes all of these, repacks the one IQ1_M layer to Q6_K exactly when it loads, and keeps the BF16 token embedding exact. 307,200 tokens of context fit with vision, MTP drafting and 4,096-token prefill steps and leave about 3.3-3.5 GiB of system memory with the pool full and a light desktop; with heavier applications open it fell to 1.2 GiB, so lower `FACTHHORIUM_CONTEXT` there (v0.5.4: 327,680 tokens and 2,048-token steps, about 3.85 GiB).
- `ud-iq4xs`: Unsloth's UD-IQ4_XS (IQ4_XS experts, Q6_K and Q5_K tensors), the v0.5.1 weights: 225,280 tokens leave about 2 GiB.

Drafts come from ggml-org's Q8_0 MTP head, Qwen's December 7 update since v0.6 (about 1% faster than the earlier head with pi's thinking sampling, within the noise of one series); the UD-IQ4_XS file's own MTP block drafted 4-11% slower than the earlier head.

Setup (Linux, podman with access to `/dev/kfd` and `/dev/dri`). Build the engine and its runtime image, which installs `runtime/superroc`, then fetch the model's two shards (the model and its per-layer n-gram table), the MTP head and the BF16 projector (Super ROC reads only the BF16 one). Every trunk reads the same n-gram table, ISTA-DASLab's **BF16** copy of the checkpoint tensor (41 GB, lossless; since 2026-12-15), saved under each trunk's shard-2 name (symlinks are fine). It replaced Unsloth's 11.5 GB IQ4_NL copy: the table is sensitive to quantization in ways wikitext perplexity barely shows (knowledge lookups move first), and BF16 costs only disk. Super ROC reads one 4 KiB disk page per table row whatever the format, so prompt reading and decoding run at the same speed (IQ3_S + FP4, ABBA: prefill 1,340-1,343 against 1,336-1,337 tokens/s at 131K, decode 68.5-69.1 against 68.7-68.9 tokens/s); the 200 MiB row cache holds 803K BF16 rows instead of 2.7M, so reading a long chat again fetches more rows from the SSD. The table is looked up from disk per token and takes no GPU memory.

```sh
./superroc/build.sh
curl -fL 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/97be0ad8caca2bdc547333da095d8551bc8019c2/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' -o parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
curl -fL 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf' -o parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
curl -fL 'https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/mtp-Qwen4-35B-A3B-Q8_0.gguf' -o parameter/mtp-Qwen4-35B-A3B-Q8_0-1207.gguf
curl -fL 'https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF/resolve/3806b2c58a2c692a3a9aa0f5ad8bb52ccea06f84/mmproj-Qwen4-35B-A3B-BF16.gguf' -o parameter/mmproj-Qwen4-35B-A3B-BF16.gguf
FACTHHORIUM_MODEL=qwen4 ./serve.sh 8080
```

For `FACTHHORIUM_WEIGHTS=gsq-iq3s`, fetch ISTA's IQ3_S shard 1 and link the table under its name:

```sh
curl -fL 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf' -o parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
ln -s Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf
```

For `FACTHHORIUM_WEIGHTS=ud-iq4xs`, fetch Unsloth's shard 1 as well and keep the table under its own name:

```sh
curl -fL 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' -o parameter/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
ln -s Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf parameter/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

SHA-256: GSQ shard 1 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` (15.5 GB), GSQ IQ3_S shard 1 `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` (16.6 GB), UD-IQ4_XS shard 1 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` (20.5 GB), the BF16 n-gram table `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` (41.0 GB; the IQ4_NL table used until 2026-12-15 was `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`), MTP head `26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2` (2.0 GB; v0.5's head, revision d41263c, was `665a2bdff3350c3fece326cb27c93d181ef1a24eeaf7490cc07b9127714ab0e4`), projector `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab` (0.9 GB). The files in `parameter/` may be symlinks: each is mounted into the container by its real path.

| Variable | Values | Default |
|---|---|---|
| `FACTHHORIUM_WEIGHTS` | `gsq-iq3xxs`, `gsq-iq3s` (GSQ-RCO IQ3_S, 16.6 GB: ISTA's KLD 0.085 vs IQ3_XXS's 0.113; FP4 KV only) or `ud-iq4xs` | `gsq-iq3xxs` |
| `FACTHHORIUM_KV` | `q8`, `fp4` (GSQ only: NVFP4 values with an FP16 scale per 16, the format Qwen4 was trained for, 41% smaller than Q8) or `f16` | `q8` |
| `FACTHHORIUM_CONTEXT` | 2,048 to 1,048,576 (the model's native window) | `q8`: 307,200 (GSQ, about 3.3-3.5 GiB of system memory left on 32 GB with the pool full) or 225,280 (UD-IQ4_XS, about 2 GiB); `fp4`: 512,000 on `gsq-iq3xxs` (rati0's default; about 1.9 GiB of system memory left with the pool full on a desktop using 5-6 GiB), 360,448 on `gsq-iq3s` (the memory of `gsq-iq3xxs` + `q8` at 307,200); `f16`: 65,536 |
| `FACTHHORIUM_VISION` | `on` or `off`; off never loads the projector | `on` |
| `FACTHHORIUM_DRAFT_DEPTH` | MTP draft tokens per step, 0 to 3; 0 turns MTP off; 2 is the tested depth | 2 |
| `FACTHHORIUM_MAX_TOKENS` | output limit for requests that don't set `max_tokens`; Super ROC also cuts every reply to the context left | 32,768, or half a smaller context |
| `FACTHHORIUM_REASONING` | default reasoning effort: `low`, `high` or `xhigh` (requests can still turn thinking off) | `high` |
| `FACTHHORIUM_PREFILL_CHUNK` | prompt tokens per prefill step: 512, 1,024, 2,048 or 4,096; 2,048 needs 0.56 GiB less GPU memory, and reads a 32K prompt about 17% slower | 4,096 |
| `FACTHHORIUM_SUPERROC_BIN` | the engine binary | `runtime/superroc` |
| `FACTHHORIUM_SUPERROC_IMAGE` | the runtime image | `localhost/facthhorium-superroc:rocm7.2.4` |
| `FACTHHORIUM_SUPERROC_CONTAINER` | the container name; a container left by a killed run is removed at start | `facthhorium-qwen4` |
| `FACTHHORIUM_SESSIONS` | chats Super ROC runs at once, 1 to 4 | 1 |
| `FACTHHORIUM_KV_SHARED` | `on`: the sessions share one KV pool of `FACTHHORIUM_CONTEXT` tokens; `off`: each session holds its own `FACTHHORIUM_CONTEXT` | `on` with 2 or more sessions |

`FACTHHORIUM_PRESET` and `FACTHHORIUM_LORA` are Inkling settings and are refused with `qwen4`. The served model id is `qwen4-35b-a3b` (`RATI0_LOOM_MODEL_ID` overrides it); any requested model name is accepted. Super ROC's output goes to `facthhorium-superroc.log`, the relay's lines and speed records to `llama-server.log`, as for Inkling.

GSQ against UD-IQ4_XS, measured on 2026-12-06 in one session with the same engine build (Q8 KV, 225,280 context, MTP depth 2, vision on, greedy 700-token replies), and GSQ at the new default through rati0's launcher (details in `verification/v0.5.2-preview.md`):

| | UD-IQ4_XS | GSQ-RCO IQ3_XXS |
|---|---:|---:|
| GPU memory (GTT) after load, 225,280 context | 25,083 MiB | 22,637 MiB |
| Decode, code / prose / math / list | 76.1 / 71.1 / 78.4 / 66.7 tokens/s | 71.9 / 70.0 / 79.3 / 68.8 tokens/s |
| Decode after a 7,192-token prompt | 71.8 tokens/s | 67.7 tokens/s |
| Wikitext perplexity, 2K / 8K chunks / token by token | 5.349 / 5.711 / 7.165 | 5.422 / 5.796 / 7.206 |
| Default context, system memory available after load | 225,280: 2.0-2.2 GiB | 327,680: 3.8-4.3 GiB |
| Retrieval (4 facts) | 4/4 to 178,998 tokens | 4/4 to 318,054 tokens (prefill 1,010 tokens/s, then 65.7 tokens/s decode) |

The 8K and token-by-token GSQ perplexities were measured with the embedding stored as Q8_0 (the shipped BF16 embedding scored 0.45% lower on 2K chunks). In the same session GSQ also passed 4/4 vision checks and the tool call. ISTA-DASLab reports 99.6% of the BF16 model's task average for this build (AIME25, GPQA-Diamond, LiveCodeBench v6), and the same within noise as its larger IQ3_S build.

The v0.5.1-preview measurements of UD-IQ4_XS, on 2026-12-06 with desktop applications open at its defaults (Q8 KV, 225,280 context, MTP depth 2, vision on), greedy decoding. The llama.cpp column is the same file under llama.cpp 1579b0254 (Vulkan) with `q8_0` K/V, MTP depth 2 and the same context, measured in earlier sessions:

| | Facthhorium (Super ROC) | llama.cpp |
|---|---:|---:|
| Decode, short replies | 73-87 tokens/s | 64-79 tokens/s |
| Prefill, 116,612-token prompt | 1,179 tokens/s (99 s) | 353 tokens/s |
| Prefill, 178,998-token prompt | 1,164 tokens/s (154 s) | — |
| Decode after those prompts | 75-76 tokens/s | 56 tokens/s (117K) |
| System memory available after load | 2.0-2.2 GiB | 2.4 GiB |

All 4 retrieval facts were found at 28,912 tokens (twice), 116,612 and 178,998 tokens; 4/4 vision checks and the tool call passed. Against an FP16 cache, Q8 raised wikitext perplexity by 0.14-0.6% (2K and 8K prefill, token-by-token decode) with the same share of top-1 hits.

The relay talks HTTP/1.0 to Super ROC, which then streams the close-delimited SSE the relay times and frames, and sends Super ROC's context refusal ("prompt has N tokens but the context is C") on in llama.cpp's words, which Pi answers by compacting. Super ROC cannot write a conversation out or return its weights while keeping it, so slot actions (`/slots/N?action=save|park|restore`) answer 501 and a caller such as rati0's model_yield unloads the model; the next request reads the conversation again, about 85 s per 100,000 tokens. Stopping the server stops the container; if the server is killed, a small supervisor process stops it.

### Parallel chats and the shared KV pool

`FACTHHORIUM_SESSIONS=2` runs two chats at once. Without the pool, as in Super ROC upstream, each session allocates its whole context when the model loads, so two sessions of 163,840 tokens cost what one of 327,680 does, and neither chat can pass 163,840. With `FACTHHORIUM_KV_SHARED` (on by default with two or more sessions) the sessions share one pool of `FACTHHORIUM_CONTEXT` tokens, like llama.cpp's `--kv-unified`:

- Each chat may grow to the whole context; together they hold at most that many tokens.
- A session's K, V and pooled-key buffers are reserved address space, backed by GPU memory in 2 MiB pieces as its chat grows (HIP virtual memory). When a session is reset for another chat, its pieces go back to the pool. The pool never maps more than one full context, so it never uses more memory than two fixed sessions of half the context.
- When a chat needs more than the pool has left, the server evicts an idle chat, the one that is cheapest to read again: the smallest that alone frees enough, else the largest. So an orchestrator waiting on its subagents keeps its long context while a finished subagent's short one is enough. The evicted chat is not lost: its next turn reads its prompt again, about 85 s per 100,000 tokens. If the other chat is running and cannot be evicted, the request fails with `kv_pool_full` and a message saying so ("KV pool is full: ...; retry when one of them finishes").
- A request that cannot continue its own chat's state (the client changed or re-sent the last reply) takes that stale state's slot, so its rows are freed at once and no other chat is evicted for it (`kv_pool_reclaim_own` in the log, v0.6.1).
- Admission counts each session's share of the pool, and of the image rows, as for fixed sessions.

The kernels are unchanged: rows keep their positions in one contiguous range per buffer. 2 MiB pieces matter on gfx1151. With 512 KiB or 1 MiB pieces, random reads of 544-byte K/V rows ran 30% slower than from ordinary allocations; with 2 MiB pieces at 2 MiB alignment they ran as fast. Mapping a piece takes about 0.07 ms, so a 100,000-token prompt maps about 1.2 GiB in under 0.1 s of its 85 s.

Measured on 2026-12-07 (GSQ, Q8 KV, MTP depth 2, vision on; details in `verification/v0.5.3-preview.md`), v0.5.2's two fixed sessions of 163,840 against two sessions sharing a 327,680 pool, same session:

| | v0.5.2: 2 x 163,840 | v0.5.3: 2 share 327,680 |
|---|---:|---:|
| Longest chat | 163,840 tokens | 327,680 tokens |
| System memory available after load | 4.4-4.6 GiB | 8.3-8.4 GiB |
| Lowest during the runs | 4.0 GiB (small chats) | 4.1 GiB (a 284,307-token chat beside a 27,217-token one) |
| Prefill, 7,664 / 30,802-token prompt | 1,378 / 1,385 tokens/s | 1,391 / 1,371 tokens/s |
| Decode, greedy 700-token replies (code / prose / math / list / after a 7,192-token prompt; alternating rounds after the first) | 65.3 / 63.2 / 69.4 / 62.8 / 66.1-66.3 tokens/s | 65.4-65.6 / 63.0-63.1 / 69.5 / 62.8 / 66.1-66.2 tokens/s |
| Prefill, 7,192-token prompt | 1,176-1,186 tokens/s | 1,180-1,191 tokens/s |
| Decode, two chats at once (sum, alternating rounds) | 92.6-100.0 tokens/s | 92.3-96.6 tokens/s, within 1.2% of the rounds around it |

Three and four sessions share the pool the same way (`FACTHHORIUM_SESSIONS=3` or `4`, measured 2026-12-07 on the same 327,680 pool). Each session beyond two costs about 0.15-0.3 GiB of system memory, which is not part of the pool; with three, about 3.85 GiB would stay free with the pool full (two sessions left 4.1 GiB). With one or two chats running, three sessions decoded as fast as two (alternating rounds, within 1.4%). Chats decoding at the same time share about 90-97 tokens/s: 70-72 alone, 44-45 each for two, 31-33 for three, 21-25 for four. Prefill does not overlap: two prompts read together take as long as one after the other. In an orchestrator test with three sessions, an 89,673-token chat (4/4 facts) waited while two ~22,000-token chats ran together (38-42 tokens/s each), then went on with 24 tokens to read.

Retrieval found all 4 facts at 230,469 tokens and again after the chat grew to 284,212, with a second chat holding 18,566 tokens. On a 65,536-token pool, idle chats were evicted four times as others grew (a chat asked again after its eviction gave the same answer), two new 36K prompts sent together ended with one answered and one refused with `kv_pool_full`, and the server kept serving.

## Muse Glimmer 1.5 on llama.cpp

`serve-muse.sh PORT` serves Meta's Muse Glimmer 1.5 30B from Meta's GGUF release (`meta-models/Muse-Glimmer-1.5-30B-GGUF` on Hugging Face: the INT4 target as Q4_K, whose scales are exactly Meta's INT4 groups of 256, the DFlash2 drafter and the vision projector, in `G0LDEN_MUSE_MODELS`, by default `~/.local/share/ai-workspace/models/muse-glimmer-1.5`) on llama.cpp with `muse/llama.cpp-muse.patch`, in the Super ROC runtime container. `muse/build.sh` clones ggml-org/llama.cpp at the pinned commit (e922afc6e), applies the patch, builds it for gfx1151 and installs it into `~/.local/opt/llama.cpp-muse` (`MUSE_ENGINE`). The patch:

- runs the INT4 weights as W4A8: repacked at load into an int4 tile layout, with activations quantized per token to int8 and int8 WMMA (a register-prefetch kernel for up to 32 rows, which covers decode and the 16-token speculative verify, and an LDS GEMM for prompts). `G0LDEN_W4A8=0` turns it off.
- adds flash attention for the verify step on the 13 global layers (GQA 16, head dim 128) that reads f16 or q4_1 K/V directly. Stock llama.cpp converts a quantized cache to f16 on every call. `G0LDEN_FA=0` turns it off.
- keeps the 39 sliding-window layers' KV in f16 while `-ctk`/`-ctv` set the global layers, as the model card specifies (INT4 asymmetric groups of 32 for global KV, which is q4_1; FP16 for local KV). `G0LDEN_KV_SWA=same` uses `-ctk`/`-ctv` for both.
- runs products that share an input as one kernel (`G0LDEN_GROUP=0`), lets the norm, SwiGLU and attention-gate kernels write the int8 activations of the product behind them (`G0LDEN_FUSE=0`), quantizes the drafter's BF16 convolution projections to INT4 at load (`G0LDEN_CONV_W4=0`), and uses its flash attention for prompts too (`G0LDEN_FA_MAX`, 2048 query tokens). The values in brackets turn each one off.
- shortlists the drafter's output head when the drafter file has one: a rank-1024 INT4 copy of the head (about 115 MB) picks up to 320 of the 202,048 tokens per position and the real head scores only those, 2.5 ms less per round with the same drafts. [`muse/make-shortlist.py`](muse/make-shortlist.py) writes that file from Meta's GGUFs and recorded hidden states; the launcher uses `dflash-...-shortlist.gguf` when it is there and Meta's drafter otherwise (`G0LDEN_MUSE_DRAFTER`; `G0LDEN_SHORTLIST=0` scores the full head).
- samples the draft at 0.9x the temperature within a 0.95 nucleus. With `--spec-draft-sampling probabilistic` (the launcher's default, `G0LDEN_MUSE_DRAFT_SAMPLING=greedy` for the old way) drafts are verified by rejection sampling, which keeps the target's output distribution.
- blocks instead of spinning while it waits for an integrated GPU (`G0LDEN_WAIT=spin|yield|block|auto`).

The launcher's defaults (`G0LDEN_MUSE_*`): 524,288 tokens of context, q4_1 global KV, 15 draft tokens per round, 512-token micro-batches, a 1 GiB prompt RAM cache (none with several chats) and 4 context checkpoints (llama.cpp's defaults are 8 GiB and 32, each checkpoint about 100 MB of sliding-window KV, which pushed a 32 GB machine into swap). It copies each run's header and timing lines into `llama-server.log`, where rati0's speed card reads them.

Measured at 45 W:

| | |
|---|---|
| 16-token verify, 0 / 32K / 128K context | 214 / 187 / 150 tokens/s (stock llama.cpp with an f16 cache: 204 / 176 / 126) |
| Speculative decode, temperature 1, five prompts, three runs each | 49.9 tokens/s mean (37.6-81.0 by prompt) |
| Prompt reading | about 430 tokens/s on short prompts, about 280 averaged over a 100K prompt |
| Wikitext perplexity, f16 vs q4_1 global KV | 4.586-4.597 in every combination (within noise) |
| Memory with the model loaded | 22.9 GB at 524,288 tokens; 23.7 GB at 655,360; 26.1 GB at 1M |

### Several chats on Glimmer

`FACTHHORIUM_SESSIONS=3` (or `G0LDEN_MUSE_SESSIONS`, 1 to 4, default 1) lets that many chats run at once on one pool of `FACTHHORIUM_CONTEXT` tokens (524,288 by default), as for Qwen4:

- Each chat may grow to the whole pool. When it is full, the idle chat that is cheapest to read again leaves; when none is idle, the newest request waits and goes on later.
- Chats that generate together share one 16-token round of the model, so the total speed grows with the chats instead of staying the same. The output distribution of each chat does not change.
- While a chat generates, the prompts of the others are read in steps of 192 tokens, so it keeps going.
- When several prompts wait, the shortest is read first.
- A new chat with the same system prompt and tools as another one reads only its own message. A chat keeps its slot when others with the same start arrive.
- For clients written for one slot, saving slot 0 takes the chat that ran last and restoring into it takes an empty slot, or the shortest idle chat.

Numbers are in [verification/v0.10.0.md](verification/v0.10.0.md) and [verification/v0.10.1.md](verification/v0.10.1.md).

Slot save and restore carry the drafter state and the context checkpoints, so rati0's h0t, pause and model_yield work: after a save, an unload, a reload and a restore, the next turn read 14 tokens, also when it dropped a 2,500-token answer that had been cut off.

## LoRA adapters

Facthhorium merges a llama.cpp LoRA adapter into a copy of the preset's target weights when the server starts, so the Loom programs and decode speed do not change. Inkling 2 Mini adapters change the attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_output`), which UD-Q4_K_M and UD-Q4_K_XL store as Q8_0. UD-IQ4_XS stores 11 of the 96 adapted tensors as Q6_K or Q5_K, which its programs convert to Q8_0 when they load; with an adapter the merge writes them, and the 8 other converted tensors, as Q8_0 in the merged file (the adapted ones from the BF16 originals, the others exactly as the load-time conversion would), and the XS presets then read them with the UD-Q4_K_M weight policy (`program/prepare-xs-lora.loom`, `program/prepare-xs-df2-lora.loom`). That file is rewritten rather than shared with the target, so it takes another 15.8 GB. An adapter changes those weights by about 0.15%, less than one Q8_0 rounding step, so adding it to the Q8_0 values and rounding again would keep only about 4% of it. The merge therefore starts from the BF16 originals of those tensors and quantizes `W + scale * alpha / rank * B @ A` to Q8_0 once, with llama.cpp's rounding. On average it keeps all of the adapter's change; what remains is the ordinary Q8_0 rounding noise of the base weights.

Once, fetch the BF16 attention weights (96 tensors, 0.9 GB, from ggml-org/Inkling-2-Mini-GGUF at a pinned revision; the UD-Q4_K_M and UD-Q4_K_XL attention tensors are byte-identical to ggml-org's Q8_0 quantization of them, and the merge checks that for every tensor):

```sh
python3 tools/fetch_tensors.py
```

Then download an adapter and name it in the environment, for example the pi adapter (27 MB):

```sh
curl -fL 'https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF/resolve/610e917bb610be98cbfd0873ad1f28c56775cea5/Inkling-2-Mini-pi-adapted-lora-F16.gguf' -o parameter/Inkling-2-Mini-pi-adapted-lora-F16.gguf
FACTHHORIUM_LORA=parameter/Inkling-2-Mini-pi-adapted-lora-F16.gguf ./serve-facthhorium.sh 8080
```

The first start with a given adapter, scale and target writes `parameter/<target>+<adapter>-<key>.gguf` and `facthhorium-lora-<key>.json` (a copy of the card that points the target at it) in a few seconds; later starts reuse them. The merge needs numpy. On filesystems that share extents (btrfs, XFS) the merged GGUF shares the target's unchanged blocks and takes about 0.5 GB of new space; elsewhere it is a full copy. `tools/lora_merge.py` does the same merge by hand. Adapters that change tensors stored in another format (the Q4_K experts, for example) are refused.

The pi adapter was trained and evaluated at reasoning effort `high` (0.9), the default when a request names none; a client that asks for `xhigh` or `max` (0.99) runs it outside that setting. Its card reports fewer tool calls and output tokens per solved task under pi; those results come from vLLM with BF16 weights and were not re-measured here. Harness-hub's merged `Inkling-2-Mini-pi-adapted-Q8_0.gguf` went through a BF16 intermediate, which rounds away about 30% of the adapter's change in the attention weights (verified byte for byte on two tensors); this merge does not.

Verification so far: the merged tensors equal Q8_0(BF16 original + adapter change) byte for byte (all 96 for UD-Q4_K_M; for UD-IQ4_XS checked with gguf-py's reader, together with the 630 untouched tensors, which are byte-identical to the target); `km-q8` and `xs-q8` with the pi adapter load, answer and call tools correctly, and `km-q8-dspark` with the pi adapter has been in daily use with Pi since 2026-11-30. The adapter's effect on task quality was not measured here.

## DFlash2

The `km-q8` and `xs-q8` presets use [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (incoai), a 5-layer block-diffusion drafter that reads hidden states from four target layers and proposes 7 tokens per step from a 2,048-token window (GGUF conversion by ufrik). Its program files are generated from the DSpark programs by `tools/dflash2_build.py` (`tools/dflash2.py` for the drafter, `tools/dflash2_fast.py` for the settings below); `--check` regenerates them and compares.

- Confidence cut: the GPU keeps the running product of the chosen drafts' probabilities and stops the verify span where it falls below min(0.45 + 0.2 * position / 65,536, 0.8); verify rows past the cut skip the MoE experts. Without the 0.8 cap the threshold passed 1.0 at about 180,000 tokens and no draft was accepted (a 260,761-token request decoded at 12.0 tok/s against 16.4 with DSpark).
- From position 16,384 the verify and propose stages run compiled 4-row versions.
- Far-key attention: in the eight global layers' verify, pages more than 1,024 positions behind the span are read by one pass for all verify rows (`tools/far_attn2.py`), checked against a NumPy reference on the GPU with `tools/far_check.py`. It is 1.19 times faster than the first version at 32K and saves 2-6% per verify step from 16K up.
- Acceptance is exact: a draft is kept only when the target samples the same token, as with DSpark.

Same-session decode speed (2026-12-01, AC power, greedy, 256 tokens, DSpark adaptive vs DFlash2 without far-key attention; geometric means):

| Context | Prompts | DSpark | DFlash2 | Change |
|---|---|---:|---:|---:|
| short | 13 chat, math and code prompts | 60.6 | 77.4 | +28% |
| 8K | needle, explain, edit | 68.6 | 70.2 | +2% |
| 16K | needle, explain, edit | 56.4 | 57.7 | +2% |
| 32K | needle, explain, edit | 53.7 | 56.2 | +5% |
| 110K | needle, explain, edit | 35.8 | 36.2 | +1% |
| 260,761 tokens, UD-IQ4_XS, released settings | needle, explain, edit | 14.5 | 23.1 | +49% to +69% |

Per task DFlash2 is still slower on far-context copying at 8K (-11%) and 16K (-9%), on the 110K explanation (-11%) and on the 32K needle (-4%): its 2,048-token window cannot see text far back, which DSpark's full-attention layer can. The quality gate on the UD-Q4_K_M DFlash2 build (2026-12-01, before the threshold cap and the v0.4.1 changes were merged in; temperature 1, maximum effort): 14/14 math, 5/5 code, 4/4 vision, 1/1 tool call, all 52 retrieval facts at 9,261 to 142,855 tokens, identical greedy repeat. Details: verification/v0.5.0-preview.md.

## Remaining

Planned for v0.6 and for a public release:

- Qwen4's shared KV pool: a request refused because the running chats fill the pool could wait for one of them instead of failing; restoring a conversation from host memory into the pool (Super ROC's component cache, off at Facthhorium's 32 MiB cache budget) is untested.
- Qwen4: run without the container once the host's ROCm matches 7.2; MTP depths 1 and 3 with instant or greedy sampling (depth 3 was slower with thinking sampling), the F16 expert route on UD-IQ4_XS, FP16 above 65,536 tokens and requests above 318,054 tokens are untested; a native IQ1_M tile instead of the Q6_K repack (0.3 GB on GSQ IQ3_XXS); the GSQ IQ2_S, Q2_K_XL and IQ3_S builds are untested.

- Make the engine ready for public use, possibly under a new name: full customization from one place (presets, drafter choice and depth, context, prefill chunk, LoRA on/off and scale, vision, output limit) with clear defaults and validation, and setup that fetches what a preset needs.
- LoopCD (loop contrastive decoding with an exact reference): built offline, not yet tested on the GPU.
- The quality gate on `xs-q8` and on both DFlash2 presets with the pi adapter; `km-q8` at 260K with the released 4,096 prefill chunk.
- DFlash2 for the UD-Q4_K_XL and FP16 presets, and a DFlash2 draft depth setting.
- Far-context copying with DFlash2 (8K-16K edits): stricter prompt-lookup drafts or a far-context feature for the drafter.
- Far-key attention with the matrix cores: the current kernel is issue-bound (every key is dequantized six times); it would speed up DSpark and DFlash2 alike at long context.

## v0.4 notes

All results below were measured with the release program files.

The depth-3 fix that came with the v0.4 preview: speculative verification reads whole 16-position pages and masks the positions after the last query. Those slots have not been written by the current request. When the runtime reassigns released KV memory it does not clear it, and because a Q8 page (34,816 bytes) does not line up with the memory pages, the stale bytes can decode as Inf or NaN scales. A zero attention weight times Inf is NaN, which silently zeroed parts of the attention output and flipped close token choices. The span readers now set the value scale of every masked position to zero.

The drafter fix in v0.4.0: the DSpark drafter's full-attention layer had the same pattern on its own FP16 cache pages, which the runtime re-backs from the same pool. It loads its last, partly written page whole, and stale Q8 bytes there read as FP16 Inf or NaN. NaN drafts never change which tokens are accepted, but they change how the verifier batches its work, which flipped a near-tie on one prompt in 45, depending on which requests ran before it. Its unwritten values are now zeroed too.

Greedy output at draft depth 3 was compared with an FP16 build that rounds every stored K and V value to the same Q8 grid, so any difference comes from the Q8 code paths rather than from rounding. With the XL weights, all 45 short prompts (26 chat, 14 math, 5 code, 512 tokens each) produced identical output (44 of 45 before the drafter fix), and the two builds proposed exactly the same drafts on every prompt. Against an FP16 KV cache, Q8 picks the same next token at 99.1% of positions (teacher-forced), with either weight file.

The verbatim-copy test (one quoted line of Rust source, six lines to copy, ten greedy probes each at 50,084 and 95,746 input tokens, 1,500-token budget) returned 114 of 120 lines with `km-q8` and 108 of 120 with `xl-q8`. No probe answered with a wrong line: each miss (one probe with `km-q8`, two with `xl-q8`) quoted all six lines correctly in its reasoning, then ran out of the 1,500-token budget before answering. Q8 builds without the depth-3 fix returned 92 of 120, and FP16 v0.3.0 120 of 120.

The quality gate ran at temperature 1, top-k 0, top-p 1 and maximum effort. With `xl-q8`: 14/14 math problems, 5/5 code problems, 4/4 vision checks (including a 16-image request), 1/1 tool call, and all 52 retrieval facts at 9,261, 36,694, 73,000 and 142,855 input tokens; a repeated greedy request at 36,694 tokens produced identical output. With `km-q8`: 14/14 math, 4/5 code (one sampled answer used a wrong expansion step for the palindrome search), 4/4 vision, 1/1 tool call, all 52 retrieval facts at the same four sizes, and an identical greedy repeat. Near the caps, every tested preset found all 12 retrieval facts: `km-q8` at 255,461 input tokens, `xl-q8` at 221,890 and `km-f16` at 156,236. Output repeats across sessions: four days apart, each of the four presets gave the same output on all 45 short prompts.

Decode speed, 45 short prompts at draft depth 3, all four presets in one session (45 W sustained):

| Build | Median tok/s | Chat | Math | Code |
|---|---:|---:|---:|---:|
| v0.3.0 = v0.4 `xl-f16` | 61.9 | 57.6 | 70.4 | 71.2 |
| v0.4 `xl-q8` | 60.8 | 56.4 | 69.6 | 67.8 |
| v0.4 `km-f16` | 62.8 | 58.0 | 71.1 | 69.8 |
| v0.4 `km-q8` | 63.4 | 57.0 | 69.7 | 69.4 |

The 261,907-token `km-q8` request prefilled in 313 s and decoded at 14.0 tok/s. The capacity requests for `xl-q8` (229,107 tokens) and `km-f16` (163,607 tokens) prefilled in 273 s and 170 s. Tested only on gfx1151.

## v0.3 measurements

Measured on an ASUS ROG Flow Z13 (Ryzen AI Max+ 395, Radeon 8060S, 32 GB) at temperature 1, top-k 0 and top-p 1, with maximum reasoning effort, draft depth 3 and an FP16 KV cache. The retrieval prompts are Python source code with four facts placed at 8%, 38%, 68% and 94% depth. Each row covers three requests: one greedy and two sampled. Decode excludes prefill.

| Input tokens | Facts found | v0.3 decode tok/s | v0.2.1 decode tok/s | Prefill |
|---:|---:|---:|---:|---:|
| 9,261 | 12/12 | 60.1 | 36.9 | — |
| 36,694 | 16/16 | 50.7 | 30.4 | 24 s |
| 73,000 | 12/12 | 45.6 | 24.5 | 60 s |
| 122,593 | 12/12 | 31.7 | — | 114 s |

The v0.2.1 column uses the UD-Q4_K_M weights without a drafter. Its 142,855-token row ran at 18.0 tok/s, which is beyond v0.3's context cap. Speculative decoding helps most on predictable text such as code, file rewrites and long-context answers. It helps least on free prose. Short reasoning requests decoded at a median of 65 tok/s (math) and 61 tok/s (code).

At the same settings v0.3 solved 14 of 14 math problems with exact answers and 5 of 5 coding problems checked by unit tests. It passed 4 of 4 vision checks, including a 16-image request, and emitted the expected tool call. A repeated greedy request at 36,694 tokens produced identical output.

A verbatim-copy test checks long-range recall at draft depth 3. Each request quotes one line of Rust source that the model cannot have memorized, and asks for the six lines after it. Ten greedy requests at 50,084 input tokens and ten at 95,746 returned all 120 lines exactly.

Prefill runs in 4,096-token chunks, the upstream setting. Smaller chunks gave long prompts small run-to-run differences. GPU memory (GTT) peaked at 24.7 GiB with 122,593 input tokens. Each additional token adds about 35 KiB, which includes the drafter's own cache. The image projector loads only when a request contains an image, and it adds about 0.6 GiB. Requests whose input plus `max_tokens` exceed 131,072 tokens are rejected with a "compact history" error.

The first launch compiles the program for your GPU, which can take a few minutes. The relay waits up to 15 minutes for that warmup.

## v0.2 historical decode speed

Measured on the same Z13 at temperature 1, top-k 0 and top-p 1, with 96 generated tokens. Times exclude prefill. The short rows are medians of three requests. Each longer row is one request per version.

| Input tokens | v0.1 tok/s | v0.2 tok/s |
|---:|---:|---:|
| 71 | 45.5 | 45.4 |
| 4,103 | 40.1 | 39.8 |
| 16,391 | 36.0 | 36.1 |
| 32,775 | 29.0 | 31.9 |
| 65,543 | 21.2 | 25.6 |

For single-token decode, the eight global attention passes can split the KV scan across 256 workgroups per KV head. Sliding-window attention and batched decode keep 64 splits. Each model pass retains its own KV history.

## v0.2 historical long context and quality

A second run compared the two versions on retrieval from Python source code, with four facts placed at 8%, 38%, 68% and 94% depth. Each row is the median of three requests (one greedy, two sampled at temperature 1, top-k 0, top-p 1) with maximum reasoning effort.

| Input tokens | v0.1 tok/s | v0.2 tok/s | Facts found, both versions |
|---:|---:|---:|---:|
| 9,261 | 36.7 | 36.9 | 12/12 |
| 36,694 | 29.1 | 30.4 | 16/16 |
| 73,000 | 21.8 | 24.5 | 12/12 |
| 142,855 | 13.5 | 18.0 | 12/12 |

At the same sampling settings both versions solved 14 of 14 math problems with exact answers and 5 of 5 coding problems checked by unit tests. Below about 512 tokens of context they produce byte-identical output. Beyond that, v0.2 sums attention over more partial results, so rounding differs and long transcripts diverge. Both versions are deterministic. GPU memory peaked at 22.4 GiB with 142,855 input tokens. Each additional token of context adds 32 KiB of KV cache.

## External sources

The Loom programs derive from [loom-fun/unsloth-Inkling-2-Mini-loom](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom/tree/4e018e88a3aa). Runtime `hrx-loom` is an external dependency from [ROCm/hrx-system](https://github.com/ROCm/hrx-system/tree/e9cc3017765171611afe609cb92744602cf7cace). Program generation used [loom-fun/loom-skills](https://github.com/loom-fun/loom-skills/tree/618f89e134ea7bdc579f01f2d1825622df12912d). The Qwen4 engine is [kingjones30/superroc](https://github.com/kingjones30/superroc/tree/f3e9ad9a27db36764086beb165ecf63d82c62801) (MIT) with `superroc/facthhorium-qwen4.patch`; `superroc/build.sh` fetches it. See `licenses/` for notices.
