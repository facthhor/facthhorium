# Making a dense model fast on an integrated Radeon

This is what we learned speeding up Muse Glimmer 1.5 30B on a Radeon 8060S (Strix Halo, gfx1151), written so that the
next dense model does not start from zero. It covers what worked, what each step gained, what failed, how to measure, and
what is still open.

Numbers come from 2026-12-19 to 12-21 on one machine: 32 GB of LPDDR5X (256 GB/s on paper), ROCm 7.2.4, 45 W for CPU and
GPU together unless noted. Benchmarks run in different sessions differ by a few percent from heat alone, so compare numbers
inside a table, not across tables. Anything marked *estimate* or *untested* has not been measured.

Contents:

1. [The short version](#1-the-short-version)
2. [The performance model](#2-the-performance-model)
3. [What the hardware can do](#3-what-the-hardware-can-do)
4. [Results by step](#4-results-by-step)
5. [Weights: W4A8 products](#5-weights-w4a8-products)
6. [Attention and the KV cache](#6-attention-and-the-kv-cache)
7. [Fewer, larger kernels](#7-fewer-larger-kernels)
8. [Speculative decoding](#8-speculative-decoding)
9. [Several chats at once](#9-several-chats-at-once)
10. [Prefill](#10-prefill)
11. [Host, power and memory](#11-host-power-and-memory)
12. [Checking quality](#12-checking-quality)
13. [Measuring without fooling yourself](#13-measuring-without-fooling-yourself)
14. [What did not work](#14-what-did-not-work)
15. [Open ideas](#15-open-ideas)
16. [Porting to a new dense model](#16-porting-to-a-new-dense-model)
17. [Switches and code map](#17-switches-and-code-map)

## 1. The short version

A dense model reads all of its weights for every pass. On this machine that is the limit: a 15.7 GB model at about
217 GB/s gives 14.6 tokens per second, and no kernel can change that much. What changes it is getting more than one token
out of each read:

1. **Find a good drafter.** One pass that verifies 16 drafted tokens costs little more than a pass for one token, if the
   kernels are right. Glimmer accepts about 4.3 tokens per round, so the drafter is worth more than everything else combined.
2. **Make the 16-token pass cost the same as a 1-token pass.** Stock kernels took 116 ms (HIP) or 264 ms (Vulkan) for it.
   Ours take 66 to 67 ms, about the time of a plain one-token step (68 ms).
3. **Shrink the drafter** until it is a small part of the round (from about 15 ms to 11.5).
4. **Remove the leftovers**: many tiny kernels, format conversions, host work.
5. **Accept more tokens for free**: sample the draft instead of taking its top guess.

If you have one day for a new model, do 1 and 2. They took Glimmer from 14.6 to about 44 tok/s. The rest took it to
about 59.

## 2. The performance model

```
tok/s        = tokens per round / time per round
time per round = verify pass + drafter pass + cache injection + host work
verify pass  >= weight bytes / memory bandwidth          (the roof; cannot be beaten)
             >= 2 * weights * batch / matrix-unit speed  (the compute limit; rises with the batch)
```

A verify pass costs the larger of the two limits when loading and computing overlap perfectly, and their sum when they do
not overlap at all. Most of the kernel work in section 5 is about overlap.

Glimmer's round today, from the per-operation timer (the timer waits after every operation, so the total is slightly high):

| part of the verify pass (73 ms with the timer) | ms |
| --- | --- |
| FFN products (gate and up, down) | 49 |
| attention products (q, k, v, gate, output) | 11.5 |
| LM head | 3.1 |
| norms, including the int8 activations they now write | 3.0 |
| attention itself (short context) | 2.0 |
| everything else, partly timer overhead | about 4 |

The drafter pass adds 11.5 ms, injecting the accepted tokens into the drafter's cache about 0.9 ms and the host about 2.5 ms.

Use the model before writing code. For a new model, compute:

- **Roof**: weight bytes / 240 GB/s. Plain decode reaches about 85 to 90% of it.
- **Verify pass**: expect 1.05 to 1.1x a plain read for 16 tokens with the kernels here, plus 5 to 8 ms for the rest.
- **Tokens per round**: measure it first with any slow engine. It does not depend on the kernels.

Example: 15.7 GB / 240 GB/s = 65 ms. With about 83 ms per round and 4.3 tokens per round the model says 52 tok/s, and the
pooled measurement was 51.6.

## 3. What the hardware can do

Measured on the 8060S:

| | |
| --- | --- |
| sustained read, large kernels | 240 to 251 GB/s |
| int8 matrix units (iu8 WMMA) | 43.5 TOPS |
| fp16 matrix units (f16 WMMA) | 40.2 TFLOPS |
| starting one kernel | 1.8 to 2.8 us |

What follows from that:

- A 16-token pass at full read speed needs about 35% of the int8 peak. It fits behind the read.
- A 32-token pass needs about 71%. In practice it cost 1.6 to 1.8 times a 16-token pass. **Verify widths of 16 are nearly free
  here, 32 are not.** Machines with more compute per byte of bandwidth can go wider.
- fp16 and int8 have about the same peak. int8 wins because INT4 weights expand to int8 with a mask and a shift, while fp16
  needs a conversion and a multiply per weight.
- Hundreds of small kernels per pass add up to milliseconds.

## 4. Results by step

16-token pass of the target model, short context. The first three rows were measured at a steady 45 W, the others in short bursts
with a higher limit, so part of the step from 74 to 70.6 ms is power:

| step | ms |
| --- | --- |
| llama.cpp, Vulkan (switches to a slow path above 8 columns) | 264 |
| llama.cpp, HIP | 116 to 118 |
| W4A8 products in a tiled layout | 74 to 75.5 |
| start of v0.8 (after attention and KV work) | 70.6 |
| products with the same input in one launch | 68.35 |
| norms and gates write the next product's int8 input | 66.4 (installed build: 67.3) |

Drafter pass:

| step | ms |
| --- | --- |
| start of v0.8 | 15.6 |
| BF16 convolution projections as INT4 | 13.5 |
| shortlisted LM head | 13.9 before, 11.5 after (later session) |

End to end, temperature 1.0. The first rows use 5 prompts, the last ones 8, so the two groups are not directly comparable:

| state | tok/s, mean of prompts |
| --- | --- |
| plain decode, no drafter | 14.6 |
| Vulkan, 7 draft tokens (15 was slower there) | 21.9 |
| W4A8 kernels, 15 draft tokens (5 prompts, one run) | 44.4 |
| + g0 attention, INT4 global KV (5 prompts, three runs) | 49.9 |
| v0.7.1 on the 8-prompt suite | 49.6 |
| v0.8: sampled drafts, grouping, fusion, lighter drafter | 58.9 |
| + shortlisted drafter head | about 2.6 ms less per round (3%) |

## 5. Weights: W4A8 products

W4A8 means 4-bit weights times 8-bit activations. This is the most valuable kernel in the engine: products are over 85% of
the verify pass.

### 5.1 Use the format the model was trained in

Glimmer was trained with quantization in the loop: asymmetric INT4 weights with one scale per 256 weights, and dynamic int8
activations. Meta ships them as GGUF Q4_K, whose blocks could hold eight different scales but here hold eight equal ones.
So the weights are exactly an INT4 grid with groups of 256.

This matters in three ways:

- **Exact**: no requantization, so no quality question about the weights.
- **Cheap**: with one scale per 256 weights, the matrix units accumulate plain integers over the whole group and the float
  work is one multiply and add per group.
- **int8 activations are part of the training**, so quantizing them at run time follows the recipe.

At load, `g0_check_uniform` tests each Q4_K tensor for equal scales. Tensors that pass are repacked; the others keep the stock
path.

**For a new model:** read the model card for the training format first. Look for the group size, symmetric or asymmetric,
and whether activations were int8. If the scales are not uniform over 256, see section 16.

### 5.2 Repack into a layout that matches the kernel

Reading the original rows cost 1.6 to 2.3 times a plain read. A row-major file spreads the 16 rows a wave needs over 16 places.

The tiled layout stores 16 rows x 256 weights as one 2,112-byte record: 2,048 bytes of nibbles ordered as the matrix unit
wants them, then 64 bytes with the scales and zero points of the 16 rows as fp16. One wave reads one tile front to back.
Products then cost 1.05 to 1.2 times a plain read, later 1.02 to 1.08.

- The record is smaller than its source blocks, so the repack happens in place with one temporary copy of the tensor.
- After the repack, only the g0 kernels may read the tensor. Every other path needs a guard (`ggml_cuda_g0_w4a8_owns`),
  including the backend's own fusions. A missing guard gives silent garbage.
- Embeddings are read row by row by another operation and stay as they are.
- fp16 scales instead of fp32 save 3% of the bytes. The largest relative error was 4.9e-4. The speed effect was about zero.

### 5.3 Overlap loading and computing

The first correct kernel loaded a group, then computed it: 1.32 to 1.41 times the read. The kernel that shipped keeps three
register buffers and requests group g+2 while computing group g: 1.10 to 1.13 on the largest matrices.

| variant (16 tokens; ffn_up / ffn_down) | x plain read |
| --- | --- |
| load a group, compute it | 1.32 / 1.41 |
| prefetch the next group into registers | 1.18 / 1.32 |
| loop unrolled by two, buffers swap roles, no copies | 1.28 to 1.44 |
| three buffers, two groups ahead | 1.17 / 1.21 |
| the same without shared memory or barriers, one tile per wave | **1.10 to 1.13 / 1.21 to 1.23** |

Lessons:

- **Keep the prefetch free of branches.** With `if (more) load()`, the compiler moved the loads or waited on them right
  away. Clamp the index (`min(g + 2, last)`) and load unconditionally.
- **Do not copy register buffers.** A copy of a value that is still loading forces a wait. Unroll the loop and rotate the
  names.
- **Read the ISA.** Look for `s_waitcnt` just after a load, and for spills. Spilled kernels ran 2 to 5 times slower.
- Occupancy limits (`amdgpu_waves_per_eu`) caused spills here. Fewer registers per wave worked better.
- Activations come straight from cache. Copying them to shared memory first was slower for up to 32 tokens.

### 5.4 Small matrices

A matrix with few rows gives few waves, which cannot keep the memory busy. Such products are split along the 256-weight groups
as well: each part writes partial sums and a second small kernel adds them. The target is about 160 waves.

### 5.5 Quantize activations once

Activations use one int8 scale per token and 256 values (absmax / 127), stored in the order the matrix unit reads them, along
with their sum for the zero-point term. q, k, v and the gate read the same input, as do the FFN's up and gate, so the quantized
input is cached per graph evaluation. A scale per whole token was worse: +1.4% perplexity against +0.65% per group, though such
small differences are close to the noise (section 12).

### 5.6 Large batches need another kernel

Above 32 rows, a block computes 128 rows x 64 tokens and keeps the activations in shared memory. It reached about 23 TOPS, 52% of
the peak. pp2048 went from 292 (stock) to 413 tok/s with this kernel alone.

## 6. Attention and the KV cache

### 6.1 Store KV in the trained format

Glimmer's model card specifies INT4 in groups of 32 for the KV cache of its 13 global layers (exactly ggml's `q4_1`) and fp16 for
its 39 sliding-window layers. The patch lets the two kinds of layers use different types.

| global KV | bytes per token |
| --- | --- |
| fp16 | 13,312 |
| q4_1 | about 4,160 |

That is what makes 524,288 tokens of context fit next to the model in about 23 GB.

**For a new model:** check for a trained KV format before choosing one. If there is none, treat 8 bits as the safe default and
measure anything lower.

### 6.2 Read the cache as it is stored

Stock flash attention converted the whole q4_1 cache to fp16 on every call. At 128K tokens plain decode fell to 7.9 tok/s,
against 12.2 with fp16 KV. The g0 kernel dequantizes each value on its way into shared memory instead: 11.6 tok/s at 128K with a
third of the memory.

### 6.3 Shape the kernel after the head layout

Glimmer shares one KV head among 16 query heads, and 16 is the width of a matrix unit. Computing the transposed products
(`S^T = K Q^T`, then `O^T += V^T P^T`) puts one head in each lane:

- K and V are read once for all 16 heads.
- Each lane keeps the softmax state of its own head, so no values move between lanes.
- The first version, not transposed, spilled registers and was slower than stock. The transposed one runs at 16 to 17 TFLOPS:
  0.50 ms per global layer at 32K tokens, stock about 1.3.

Other details: scores stay in log2 units so the exponential is a single instruction; the running maximum is only rescaled when it
grows; the KV length is cut into about 40 slices per KV head and a second kernel merges the partial results.

Verify pass at depth, tok/s of a 16-token batch (higher is better):

| context | g0 attention, q4_1 KV | stock, fp16 KV |
| --- | --- | --- |
| 0 | 214 | 204 |
| 32K | 187 | 176 |
| 128K | 150 | 126 |

### 6.4 Skip what the mask removes

A sliding-window layer masks most of the keys in a long batch. If every key in a chunk is masked for the whole wave, the kernel
skips the chunk. This is exact and matters for prefill.

### 6.5 Look at the working memory of a long context

The working buffers are reserved for the worst case: a full cache and a full micro-batch. At 524,288 cells and 512 tokens two parts of them were
only there because of the context length:

- The attention mask, fp16: 512 MB in RAM and 512 MB more for its copy on the GPU. One bit per cell says the same (attend or not) in 32 MB each. The
  kernel tests a bit where it read a number; the result is identical.
- Room to convert a quantized cache to fp16, 512 MB, which stock kernels need and an attention that reads the cache as stored (6.2) never uses. The
  allocator does not know that, so tell it for the nodes that can only run on your kernel.

Together this saved 1.1 GB; the parts do not add up because the buffers share space.

No other kernel can read a packed mask. Decide once per context that every full-attention layer runs on yours, and stop with an error
where it does not, or the mask is read as something else.

## 7. Fewer, larger kernels

Glimmer's graph has 2,340 nodes. Once the products are close to the roof, the time between them is what remains.

- **One launch for products with the same input.** A launch takes a table of up to 10 products; each wave finds its matrix
  from its tile number. q/k/v/gate become one kernel, up/gate another, the drafter's context projections another. Verify
  pass: 70.6 to 68.35 ms, prefill +2 to 3%. The model code must build the products next to each other, and nothing in between
  may reuse their memory.
- **Let the producer write the int8 input.** `norm * weight (+ residual)`, SwiGLU and the sigmoid gate used to write fp32, which
  another kernel read back to quantize. Now they write the int8 activations directly. When only a product reads the result, the
  fp32 copy is not written at all. Verify pass: 68.35 to 66.4 ms.
- **Check overlaps by hand.** The graph allocator reuses memory: an output may start inside an input. Fusing is only safe when
  they do not overlap or are the same rows.

## 8. Speculative decoding

### 8.1 Choose the drafter by tokens per round and cost

DFlash2 drafts a block of 16 positions in one pass and then picks a path through 16 candidates per position. Cost: one small dense
pass per round, whatever the number of drafted tokens. Tokens per round on Glimmer, 512 tokens per prompt, greedy drafts:

| | code | rust | chat | edit | agent |
| --- | --- | --- | --- | --- | --- |
| temperature 1.0 | 4.38 | 3.61 | 2.57 | 6.42 | 2.84 |
| temperature 0 | 4.88 | 3.79 | 2.61 | 7.37 | 3.41 |

Expect a factor of three between chat and code editing. Quote the mean of a fixed set of prompts, never a single one.

### 8.2 Sample the draft

With greedy drafts, a token is accepted when the target happens to sample the drafter's top guess. With rejection sampling, the
drafter samples from its own distribution q, and a token is accepted with probability min(1, p/q). The output distribution stays
exactly the target's, and more tokens are accepted: 3.92 to 4.29 per round. In llama.cpp it is one option,
`--spec-draft-sampling probabilistic`. **Do this first; it is free.**

### 8.3 Shape the draft distribution

The acceptance per position is the sum of min(p, q) over the vocabulary. The target samples with top-p 0.95, so whatever q puts in
the tail is mostly rejected. Drafting at 0.9 times the target's temperature inside a 0.95 nucleus scored best, by about 0.6 points of
acceptance per position. It stays exact as long as the verifier gets the *shaped* q. To tune this for another model, log the sum of
min(p, q) instead of comparing speeds: it has far less noise.

### 8.4 Quantize the drafter

Drafter errors cost acceptance, never output quality. The drafter's convolution projections shipped as BF16; as INT4 they gave the
same tokens per round at temperature 0 (4.57 BF16, 4.54 Q8, 4.59 INT4) and took 2.1 ms off the drafter. The conversion happens at load.
Look for tensors a release leaves in BF16.

### 8.5 Shortlist the drafter's output head

The drafter read the full LM head, 202,048 rows, to find 16 candidates per position. Now:

1. `shortlist_proj` (1024 x 6656, INT4) projects the hidden state.
2. `shortlist_head` (202,048 x 1024, INT4) gives approximate scores for the whole vocabulary, with the same W4A8 kernel.
3. A histogram over the scores' float bits gives a threshold that keeps at most 320 tokens.
4. The real head scores only those tokens, and the 16 best continue.

Head and top-k: 3.52 to 0.88 ms. At temperature 0 all eight test prompts accepted exactly the same number of tokens.

How to fit it (`muse/make-shortlist.py`):

- **Fit on the drafter's hidden states**, not on the weights alone. The best rank-R approximation comes from the SVD of
  `W C^(1/2)`, where C is the second-moment matrix of the states. Without the states, 256 candidates held 80% of the top-16
  probability; with them, 99.86%.
- **Rotate the columns inside each group of 256** before quantizing. An SVD sorts columns by energy, so the first few set the scale of
  their group and the rest round to nothing: 93% without the rotation, 99.9% with it.
- **Test on text it was not fitted on.** French and German, absent from the fit, still kept 99.8%.
- Rank 1024 in INT4 takes the same bytes as rank 512 in INT8. In floating point, rank 1024 was the more accurate of the two.

This works for any model with a large vocabulary and any drafter that only needs the best few tokens. The larger the vocabulary and
the smaller the drafter, the more it helps.

### 8.6 Do not draft wider than the hardware verifies cheaply

Others use blocks of 24 on machines with more power. Here a 32-token pass costs 1.6 to 1.8 times a 16-token pass, and
the later positions are rarely accepted. For the same reason a tree of 32 nodes does not pay off.

### 8.7 Stop a hopeless draft early, but only at a long context

A verify pass has two costs. Reading the weights is the same for 1 or 16 tokens; attention over the context is paid per token. Measured
on Glimmer, 16 against 8 checked tokens: 1.2 ms more at a short context, 8 ms at 50K, 10 ms at 100K. So a narrower pass is
worthless in a short chat and pays in a long session.

The rule: map the drafter's top probability to a measured chance of acceptance, multiply along the draft, and stop at 7 or 11 tokens when the
next 4 would add fewer than 0.3 accepted tokens (less below 100K, off below 16K). It cost 0.1% of the tokens per round and saved 5 to
12% of the time at 50K to 100K. The decision may use only tokens already drafted, never the one about to be drawn, or the output
distribution changes. Keep few widths: every change of width rebuilds the graph (2 to 3 ms).

### 8.8 Short turns

An agent's tool result is often 100 tokens. The server split it to take a second checkpoint 4 tokens before its end: an extra pass and an extra
state copy per turn. One checkpoint at the start of the turn is enough: 563 to 422 ms at 50K.

### 8.9 Small steps between the passes

- DFlash2's convolution was 6 small launches per call, 4 calls per layer. One kernel does it with the same operations in the same order
  and contraction off, so the bits match: 0.8 ms per round. The timer promised 1.5; part of that was the timer itself.
- When top-k is the first sampler that acts, the k-th best maximum over blocks of 64 logits bounds the k-th best logit. A vectorized scan
  for those maxima and a sort of what is left take 0.04 ms per token instead of 0.11, with the same result. Together with not cloning the
  sampler every round: about 0.6 ms.

## 9. Several chats at once

With one shared pool (`-np 3 --kv-unified`) stock llama.cpp gives every chat its own full draft. Two chats then check 32 tokens per round, which
costs 1.6 times a round of 16: twice the chats, the same total speed. A dense model has one cheap batch of 16 rows per read of the weights, so the
chats have to share it.

1. **Share the rows.** Every chat keeps the row of its last token; the rest of the 16 go, one at a time, to the draft token with the best chance to
   count (the product of the acceptance estimates of section 8.7 along its draft). The chance of a token depends only on the tokens before it,
   so the output distribution of every chat stays exact. The round keeps one shape, so its graph is reused.
2. **Keep the drafter small.** Two chats double the drafter's batch. Extend its shortlist to more rows, feed the accepted tokens of all chats in
   one step (steps of 7 and 9 rows rebuild a graph each time, one of 16 does not), and from three chats, or two long ones, draft blocks of 8.
3. **Read only the chat's own cells.** All chats live in one array, and attention reads up to the highest used cell. Give each chat whole blocks of 256
   cells, make a list of the 32-key chunks that a group of 16 tokens can see at all, once per graph, and let every layer divide that list
   instead of the array. An idle 100K chat cost a 50K one 4.4 ms per round before and about 1 ms after. A graph capture keeps the pointers it saw, so
   never free such a list.
4. **Cut prompts into steps, the shortest one first.** A 2,048-token step stops every other chat for 5 seconds. While a chat generates, a step has 192 rows, drafts included (the batch
   kernel pads to 64: 128 prompt tokens plus 16 draft rows would cost as much as 192). Two more rules, both found in real use: fill a step with
   the prompt that has the least left, not in slot order, or a short message waits for the whole long prompt of a lower slot (18 s in a test); and
   read a lone prompt in steps of 512, not 2,048, because a message that arrives waits for the step that runs. That costs no reading speed.
5. **Choose the slot by what has to be read again.** Chats of one client start with the same system prompt and tools. Picking the slot with the longest common
   prefix lets a new chat take a long one's slot and drop its history. Count the new tokens plus the tokens another chat would lose, and treat a
   prompt that covers the slot's last user message as the same chat, whose dropped reasoning is no loss. The same rule picks who leaves a full pool.
6. **Share the common start.** The cells of a common start can belong to several chats. The sliding window cannot be shared like that, but the
   checkpoint after the system prompt holds it. A new chat with a known start reads only its own message.

Measured at 45 W against the same three slots without these steps: 2 short chats 69.6 to 81.5 tok/s in total, 3 short chats 73.3 to 103.8, a 50K chat
with 2 short ones 44.8 to 82.6, a 50K and a 100K chat 37.4 to 40.6. Two long chats stay slow because attention must read both.

Also: a saved chat that is restored must be able to push idle chats out of a full pool, like a new prompt does.

A single chat must not pay for any of this: with one slot the paths are the old ones, and the list kernel is a separate template.

## 10. Prefill

Prefill is limited by compute, so it follows the clock, and the clock follows the power limit.

- The batch kernel of section 5.6, 128 x 64 tiles.
- The g0 attention also for prompt batches of up to 2,048 tokens: 162 to 112 ms per 512 tokens, averaged over a 16K
  prompt.
- Skipping masked key chunks (6.4).
- Grouped products (section 7).
- Micro-batches of 512 tokens. 2,048 gave 3% more speed for 1.9 GB more memory.

At 45 W a 30K prompt went from about 350 to about 390 tok/s. **Compare power before comparing engines.** The same build did
529 tok/s on a 2K prompt at 80 W and 408 at about 44 W. Other projects report
[554](https://github.com/ROCm/plasm/pull/103) and [591 to 652 tok/s](https://huggingface.co/rubixhacker/muse-glimmer-1.5-30b-loom)
on the same chip without stating their power.

The cheapest prefill is the one that does not happen: keep the prompt cache, save and restore slots, and read long system prompts
ahead of time. A saved 10,026-token slot re-read 5 tokens after a restore.

## 11. Host, power and memory

- **One power budget.** CPU and GPU share the 45 W. HIP's default wait kept two CPU threads busy, about 190% CPU. A blocking
  wait (`hipDeviceScheduleBlockingSync`) brought that to 113%, with no measurable change in speed. It stays on because it
  costs nothing.
- **The GPU does not wait for the host** between graphs: the gap was about zero, and submitting a graph takes 0.4 to 0.65 ms. Host
  sampling over 202,048 tokens is the largest host cost left, about 1 ms (*estimate*).
- **Watch total memory, not only the model.** An early build looked slow in real use (116 ms per round, 98 expected) because the
  machine was swapping. llama.cpp's defaults allow an 8 GiB prompt cache and 32 context checkpoints of about 100 MB each. The
  launcher sets 1 GiB and 4.
- **Heat hides everything.** See section 13.

**The busy core.** ROCr 7.2's event thread (`AsyncEventsLoop`) removes duplicate events with `std::unique` but does not move their ages
along, so the next wait sees an old age and returns at once: one core at 95% during generation. `muse/hsa-wait-fix.c` wraps that ioctl and
puts the right age back. CPU use drops from 107% to 13%, a round gets about 1 ms longer because the CPU is asleep when a pass ends. A free
core was preferred here; `G0LDEN_HSA_WAIT_FIX=0` gives the millisecond back.

## 12. Checking quality

Rules:

1. Weights and KV stay in the format the model was trained with, or 8 bits and up. Nothing below that ships for speed.
2. Drafter changes may cost acceptance but must not touch the output distribution.
3. Every kernel change is compared with stock kernels by KL divergence.

Perplexity is too coarse. Changing only the order of fp32 additions moved a 6 x 512 perplexity by +/-0.5%. KL divergence against
stored logits of the stock engine separates real errors from noise:

| | KLD |
| --- | --- |
| prompt path, v0.7.1 / v0.8 | 0.00329 / 0.00337 +/- 0.00016 |
| verify path (16 rows), v0.7.1 / v0.8 | 0.00422 / 0.00412 |
| prompt path with q4_1 global KV, v0.7.1 / v0.8 | 0.00581 / 0.00553 |

Test the 16-row path separately (`-ub 16`): it is another kernel than the prompt path, and it produces the answers.

Then test behaviour through the real launcher at the real context size: an image with text, several tool calls, a password hidden in a
long prompt, and a slot saved, erased and restored.

## 13. Measuring without fooling yourself

- **Switch modes inside one server when you can.** Separate runs gave 1.6 ms per checked token; alternating requests in one server gave 0.9.
- **Pin the power mode and check it after each run.** After a hot run the regulator cut the limit to 28 to 37 W for a while: the same
  build went from 70 to 97 ms.
- **Alternate A and B** (A B B A). Never measure all of A and then all of B. A single pair in one session showed the faster build as
  10% slower.
- **Do not benchmark at 80 W.** It reached 90 °C, and the runs after it were useless.
- **Short bursts for kernels** (`llama-bench -p 16 -r 20`): repeatable to 0.05 to 0.3 ms. **Sustained runs for claims.**
- **Report tokens per round and ms per round separately.** The first depends on the text and the seed, the second on the engine. Single
  runs at temperature 1.0 ranged from 28 to 55 tok/s for one configuration.
- **Temperature 0 for equivalence.** If tokens per round match prompt by prompt, the drafts are the same.
- **A timer per operation.** `rocprofv3` hung on this setup. `G0_OPPROF=1 GGML_CUDA_DISABLE_GRAPHS=1` waits after each operation
  and prints a table at exit. Views and reshapes show about 0.5 ms that is only the timer.
- **Micro-benchmarks need cold weights.** Rotate through several copies of a matrix, or the cache makes the kernel look faster than the
  memory allows. Run once with cached weights too: that shows the compute-only time, so you know which limit you are at.

## 14. What did not work

| idea | result |
| --- | --- |
| 24 or 32 tokens per verify | a 32-token pass costs 1.6 to 1.8 times 16 |
| fp16 products from INT4 weights | 1.6 to 1.8 times the read; the conversion eats the overlap |
| occupancy caps on kernels | register spills, 2 to 5 times slower |
| attention without the transposed products of section 6.3 | spills, slower than stock |
| scales in a separate block, for cache lines | no gain (68.7 against 68.3 ms) |
| other numbers of waves per block | no gain |
| fp16 scales | smaller, not faster |
| `HSA_ENABLE_INTERRUPT=0` | slower (69.8 against 68.35 ms) |
| `HSA_ENABLE_MWAITX`, spin or yield waits | no change |
| larger prompt micro-batches | +3% speed for 1.9 GB |
| lower-bit weights | not tried: rejected for quality |
| hand-scheduled assembly, wider blocks and cached loads in the prompt GEMM | no gain: at 45 W it is limited by energy (about 25 TOPS), not by scheduling |
| hand-scheduled attention loops | 11% faster in a short burst, the same at a steady 45 W |
| the int4 matrix instruction for int8 activations | needs two passes, same energy |
| skipping values with a negligible softmax weight | none are exactly zero at 100K, and thresholds lose real mass |
| sampling from a CPU shortlist with a plain scan | 0.11 against 0.11 ms per token; with vector instructions it is 0.04, see 8.9 |
| waking ROCr's event thread more often, polling 0.2 to 4 ms after each event, or 1 ms main-thread waits | does not win back the 1 ms that a sleeping event thread costs (section 11) |
| an unrelated busy loop on another core | 79 to 99 ms per round: it takes the GPU's power |

## 15. Open ideas

Gains are *estimates* for Glimmer's round of about 82 ms.

| idea | gain | risk |
| --- | --- | --- |
| shortlist the target's own LM head | 2.3 ms | changes the output if a token is missed; needs a bound or a full-head fallback, and KLD |
| skip the drafter's first position in the head (its token is known) | small | none |
| batch kernel closer to the peak (52% today) | prefill | none |
| attention closer to the peak (about 40% today) | long context | none |
| one kernel per layer half (norm, products, gate) | up to 2 ms | complex |
| a 16-node tree instead of a 16-token line | 5 to 10% more tokens per round | the drafter's later positions assume its first choice |
| train or tune the drafter on your own kind of text | unknown | training cost |

## 16. Porting to a new dense model

In this order. Stop when the numbers are good enough.

**A. Before any code**

1. Read the model card: weight group size, symmetric or not, activation format, KV format, window layers, sampling defaults.
2. Count bytes: weights / 240 GB/s is the plain step. KV bytes per token x context + weights + drafter + vision must fit with room
   for the desktop.
3. Find a drafter made for this exact model. Without one, plain decode is the ceiling: 15.7 GB means about 15 tok/s.
4. Run the model in any engine, however slow, and measure tokens per round over a fixed set of prompts at the default temperature.
5. Put both into the formula of section 2. That is the target; decide whether it is worth the work.

**B. Does the g0 code apply as it is?**

| part | works when | otherwise |
| --- | --- | --- |
| W4A8 products | Q4_K with equal scales per 256, width a multiple of 256, rows a multiple of 16 | see below |
| BF16 to INT4 at load | the tensor's name is in the list in `prepare()` | extend the list; only for drafter tensors unless KLD says otherwise |
| grouped products | products with the same input are adjacent in the graph | reorder them in the model's build function |
| fused norm and gates | RMS norm x weight, SwiGLU with two inputs, sigmoid gate | add the pattern |
| g0 attention | 16 query heads per KV head, head size 128, KV fp16 or q4_1 | stock attention works; section 6.3 has the design |
| sampled and shaped drafts | a DFlash2 drafter | other drafters need the shaped q passed to the verifier |
| shortlisted head | a DFlash2 drafter that shares the target's head; states recorded and fitted | `make-shortlist.py` assumes drafts of 16 positions and a head named `output.weight` |

Qwen's dense models are the likely next case. Check the group size and the number of query heads per KV head first: those two decide
how much carries over.

**If the weights are not INT4 in groups of 256** (*untested*):

- Groups of 32 or 64: keep the tiled layout but give each record more scales, and convert the integer sum to float once per group.
  This adds bytes and float work. Measure it as a micro-benchmark first, against the plain read.
- fp16 or BF16 only: use a published quantization made with care for this model. Converting to groups of 256 ourselves is easy with
  `g0_quant_bf16`, but a model that was not trained for it will lose quality. KLD decides.
- Activations not trained for int8: compare int8 and fp16 activations by KLD before anything else.

**C. Build order**

1. Stock HIP build, KLD base logits, a fixed prompt set, power mode pinned.
2. W4A8 products. Check the 16-token pass against the plain read.
3. Drafter with 15 tokens per round and `--spec-draft-sampling probabilistic`.
4. KV in the trained format; the attention kernel if the stock one converts the cache.
5. Per-operation timer on the target and the drafter. Work from the top of the list.
6. Grouping, fusion, BF16 leftovers in the drafter, shortlisted head.
7. Prefill: batch kernel, attention for large batches.
8. Quality and behaviour checks of section 12, then the launcher.

**D. Traps in llama.cpp's HIP backend**

- `mul_mat` already uses `src[2]` for a weight scale. Our hints sit in `src[8]` and `src[9]`.
- Graphs are recorded once and replayed: code in an operation does not run on every pass, and waiting for the GPU inside a recording
  aborts. Debug with `GGML_CUDA_DISABLE_GRAPHS=1`.
- State kept between nodes must be tied to the graph evaluation, not to tensor addresses, which are reused.
- `t_logits` is always marked as an output. If a graph no longer computes all logits, do not declare them.
- Code under a CUDA-only `#if` compiles without a word and never runs. Check that a new switch changes something.
- Loading a changed model file: optional tensors must be declared, or the loader rejects the file.

**MoE models** read only part of their weights per token, so the balance is different: a wide verify touches more experts and should
not be expected to be nearly free. Sections 6 to 9 and 11 to 13 should carry over better than section 5 (*not tested with these kernels*).

## 17. Switches and code map

All kernels live in `muse/llama.cpp-muse.patch`. Set a switch to compare with and without a step.

| switch | effect |
| --- | --- |
| `G0LDEN_W4A8=0` | stock products |
| `G0LDEN_GROUP=0` | one launch per product |
| `G0LDEN_FUSE=0` | separate norm, gate and quantize kernels |
| `G0LDEN_CONV_W4=0` | drafter convolution projections stay BF16 |
| `G0LDEN_SHORTLIST=0` | full drafter head |
| `G0LDEN_SHORTLIST_DUMP=file` | record hidden states for `make-shortlist.py` |
| `G0LDEN_FA=0` | stock attention |
| `G0LDEN_FA_MAX=n` | largest batch the g0 attention takes (2048) |
| `G0LDEN_KV_SWA=same` | window layers use the global KV type |
| `G0LDEN_WAIT=spin\|yield\|block\|auto` | how the host waits for the GPU |
| `G0LDEN_CONV=0` | drafter convolution as separate operations |
| `G0LDEN_SAMPLER_SHORTLIST=0` | sampling scans every logit |
| `G0LDEN_HSA_WAIT_FIX=0` | launcher: do not load the ROCr fix |
| `G0LDEN_DRAFT_STOP=0` | always check the full draft (0.3: the expected gain below which a draft stops, at 100K) |
| `G0LDEN_SHORT_TURN=0` | two checkpoints on every turn |
| `G0LDEN_DRAFT_ROWS=n` | rows that the chats of a round share (16), 0 = every chat checks its whole draft |
| `G0LDEN_DRAFT_BLOCK=n` | draft block with several chats (16, or 8 from three chats and for long ones) |
| `G0LDEN_PROMPT_SHARE=n` | rows of a prompt step while another chat generates (192), 0 = no limit |
| `G0LDEN_PROMPT_STEP=n` | rows of a prompt step in a shared pool while no chat generates (512), 0 = no limit |
| `G0LDEN_FA_LIST=0` | attention reads all cells of a shared pool |
| `G0LDEN_MASK_BITS=0` | attention mask in fp16 instead of one bit per cell |
| `G0LDEN_SLOT_AUTO=1` | launcher: "slot 0" means the chat that ran last (save) or a free slot (restore) |
| `G0LDEN_MUSE_DRAFT_SAMPLING=greedy` | launcher: greedy drafts |
| `G0LDEN_MUSE_DRAFTER=file` | launcher: another drafter file |
| `G0_OPPROF=1` | time per operation at exit, with `GGML_CUDA_DISABLE_GRAPHS=1` |

| file in the patched llama.cpp | contents |
| --- | --- |
| `ggml/src/ggml-cuda/g0-w4a8-kernels.cuh` | repack, products, batch kernel, fused norm and gates, shortlist |
| `ggml/src/ggml-cuda/g0-w4a8.cu` | which tensors and graph patterns use them |
| `ggml/src/ggml-cuda/g0-fattn-kernels.cuh` | attention |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | hooks, wait mode, per-operation timer |
| `src/models/muse-glimmer.cpp`, `dflash.cpp`, `dflash2.cpp` | graph order, drafter, shortlist hint |
| `common/speculative.cpp` | draft sampling, draft blocks of several chats |
| `tools/server/server-context.cpp`, `server-slot-sched.cpp` | shared rows, prompt steps, slot choice and eviction |
| `src/llama-kv-cache.cpp` | cells of a chat kept together |
| `src/llama-kv-cache-iswa.cpp` | separate KV types for global and window layers |

Measurements: [v0.8.0](verification/v0.8.0.md), [v0.9.0](verification/v0.9.0.md), [v0.10.0](verification/v0.10.0.md), [v0.10.1](verification/v0.10.1.md). Changes to upstream code: [MODIFICATIONS.md](MODIFICATIONS.md).
