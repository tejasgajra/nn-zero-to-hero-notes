# From Zero to Hero to training and serving a modern LLM

[Course notes](README.md) · [First experiment](#start-here) · [Pretraining](#pretraining) · [Kernels](#kernels) · [Serving](#serving) · [Distributed systems](#distributed-systems) · [DeepSeek-V4.1-Flash](#deepseek-v41-flash) · [Final project](#final-project)

Take a model you understand from [the GPT lesson](07-build-gpt/Notes.md). Give it a 4,096-token document and ask for 128 more tokens. Where does the time go before the first word appears? Why does the model sometimes slow down as it writes? Which parts could have been computed yesterday, when somebody asked about the same document? What had to change **during pretraining** to make some of those shortcuts possible?

This is a proposed **24-week path at 8–10 hours a week**. Keep one small transformer throughout. It will become your training run, your reference for numerical correctness, your benchmark and eventually the model behind a small serving engine. The last four weeks use [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) to put the pieces together. You can do the architectural analysis without running a 552B-parameter model.

| Weeks | Build | Question you should be able to answer |
|---|---|---|
| [1–4](#start-here) | A decoder with an explicit KV cache and a memory budget | What changes between a prompt and the next token? |
| [5–8](#pretraining) | A reproducible small pretraining run | How much useful learning did each compute budget buy? |
| [9–12](#kernels) | A tiled matrix multiply and online attention | Which bytes did the faster kernel avoid moving? |
| [13–16](#serving) | A request scheduler with paged memory and speculative decoding | How do you improve throughput without starving a user? |
| [17–20](#distributed-systems) | A sharded decoder and a routed expert layer | What moves between GPUs and which transfers block progress? |
| [21–24](#deepseek-v41-flash) | A sparse-attention simulator and a model-specific systems report | How does a long-context model reduce work at several levels at once? |

**How to use the readings.** Each week, start with the first link and implement the experiment. Use the other links to answer the specific question or compare implementations. For a paper, read the method figure, identify what baseline it replaces and find the ablation that isolates the claimed improvement. Write down the sequence length, precision, batch size and hardware behind the result. Avoid comparing headline speedups across papers.

**Hardware path.** A CPU handles the reference model, small training runs, cache allocator, scheduler, routing, attention arithmetic and two local Gloo processes. One compatible NVIDIA GPU lets you study CUDA, Triton, BF16 and kernel traces. Use two or more GPUs only for hardware measurements of collectives and overlap. A CPU simulation answers correctness questions. It cannot establish GPU bandwidth, occupancy or distributed speedups. For a 16-week version, combine weeks 1–2, 3–4, 5–6, 7–8, 9–10, 13–14, 17–18 and 21–22. Defer optional kernels and large runs.

## Start here

### Week 1 · Turn the training model into a modern decoder

Finish [GPT](07-build-gpt/Notes.md), [tokenization](08-gpt-tokenizer/Notes.md) and the CPU path of [GPT-2](09-reproduce-gpt2/Notes.md). Save a working checkpoint. Read [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) only if the dimensions are still hard to picture. Then follow a single forward pass in [Karpathy’s llama2.c](https://github.com/karpathy/llama2.c/blob/master/run.c). Find the allocation, layer loop, position calculation, attention loop and output classifier.

Start a separate Llama-style model with four layers, width 256, eight query heads, two KV heads and head dimension 32. Use a 4,096-token vocabulary or your own tokenizer. Change one component at a time. A GPT-2 checkpoint cannot simply be loaded into this different architecture.

| Change | What to implement | What to look for |
|---|---|---|
| [RMSNorm](https://arxiv.org/abs/1910.07467) | Compute x / sqrt(mean(x²) + ε), then apply a learned scale. | Which reduction disappears compared with LayerNorm? |
| [RoPE](https://arxiv.org/abs/2104.09864) | Rotate pairs of Q and K coordinates using their absolute positions. | A common position shift preserves the relative rotation in a query-key dot product. |
| [SwiGLU](https://arxiv.org/abs/2002.05202) | Multiply SiLU of one projection by a second projection and project back down. | Three matrices of inner width about 8d/3 cost roughly as many parameters as two of width 4d. |
| [Grouped-query attention](https://arxiv.org/abs/2305.13245) | Map four query heads to each KV head. Compare with [multi-query attention](https://arxiv.org/abs/1911.02150). | The stored K and V tensors use two heads. Materializing eight copies inside a kernel can still waste bandwidth. |

**Finish when** you can annotate each tensor with shape, dtype, storage lifetime and owner. Mark which tensors are parameters, per-request state or temporary workspace.

### Week 2 · Stop recomputing the prefix

Read [The KV cache explained](https://huggingface.co/docs/transformers/en/cache_explanation) and trace the generation loop in the GPT article. Run one prompt in two ways. First recompute every prefix. Then pass the prompt through once, retain each layer’s K and V and compute only the new queries and new K/V rows on subsequent steps.

Why is this legal? In a causal model, appending a token cannot change an older token’s hidden state at any layer. Future queries still need its keys and values. They don’t need its old query. The last prompt logit already predicts the first output token. Generating 128 output tokens therefore needs one prefill and normally 127 further forward passes, assuming no speculation or extra scoring.

**First sitting, about 90 minutes.** Run this tiny attention experiment before modifying the entire model. Inputs are shaped batch × heads × time × head dimension. Treat Q and K as already position-encoded. The irregular chunk lengths exercise both prefill and decode.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(7)
B, H, T, D = 2, 4, 11, 8
q, k, v = [torch.randn(B, H, T, D) for _ in range(3)]
reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
kc, vc = torch.empty_like(k), torch.empty_like(v)
pieces = []
start = 0
for length in [5, 1, 3, 2]:
    end = start + length
    kc[:, :, start:end] = k[:, :, start:end]
    vc[:, :, start:end] = v[:, :, start:end]
    positions = torch.arange(start, end)[:, None]
    visible = torch.arange(end)[None, :] <= positions
    y = F.scaled_dot_product_attention(
        q[:, :, start:end], kc[:, :, :end], vc[:, :, :end],
        attn_mask=visible
    )
    pieces.append(y)
    start = end
actual = torch.cat(pieces, dim=2)
torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
print("largest difference", (actual-reference).abs().max().item())
```

For the second chunk the single query is at position 5 and must see keys 0 through 5. A naive 1 × 6 upper-left causal triangle would expose only key 0. Check [PyTorch’s non-square mask semantics](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). When decoding a single position with no future or padded entries in the supplied cache, all supplied keys are already visible.

**Extend it.** Add caches to every layer, preallocate storage, rotate each new key once with the right position offset and keep a separate cursor per request. Use the same teacher-forced input IDs for both implementations. Compare all logits before comparing generated strings. Test one-token prompts, several chunk boundaries, unequal lengths and capacity exhaustion. Decide whether overflow should reject a request or use a model trained for a sliding window. Silently dropping old tokens changes full attention.

### Week 3 · Predict the memory bill before running the model

Read [All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) and [Transformer inference](https://jax-ml.github.io/scaling-book/inference/). In ordinary dense attention with L layers, Hkv key/value heads, equal head dimensions D and b bytes per element, the logical cache per stored token is

$$
m_{KV}=2L H_{kv}D b,\qquad M_{KV}=m_{KV}\sum_i T_i.
$$

The factor two counts K and V. For 32 layers, eight KV heads, dimension 128 and BF16 this is 131,072 bytes, or **128 KiB per token**. At 8,192 tokens that is **1 GiB per request**. With 32 KV heads the same request costs 4 GiB. With one, it costs 128 MiB. If 24 GiB remains after weights, workspaces and a safety margin, the idealized eight-head case holds 24 such contexts. Output growth, page rounding and extra buffers reduce the usable limit. Shared prefixes can increase it. Don’t apply this formula unchanged to MLA or cross-layer sharing.

A second estimate concerns **time**. With peak arithmetic F FLOP/s, sustained bandwidth BW bytes/s, work W FLOP and traffic M bytes, a lower-bound model is

$$
t \gtrsim \max(W/F,\ M/BW).
$$

For a dense 7B model in BF16, reading the weights once is about 14 GB. At a hypothetical 2 TB/s that alone takes 7 ms per step. One token per step gives about 143 tokens/s before accounting for KV reads, kernels and communication. If a batch of B tokens reuses the same weights, the linear layers do about 2PB FLOPs per Pb bytes, so intensity is about 2B/b. At BF16 and a machine balance of 150 FLOPs/byte the weight-only crossover is roughly batch 150. Long contexts, routing, imperfect reuse and kernel shapes shift this estimate substantially.

**Lab.** Sweep prompt lengths 128, 1,024 and 4,096 and batches 1, 4 and 16 where memory allows. Time prefill separately from steady decode. Plot measured and predicted milliseconds per step. Compute model bandwidth utilization as estimated model bytes moved per step divided by step time and peak bandwidth. State whether you included KV traffic. This is a model-based estimate. Hardware counters measure actual traffic.

### Week 4 · Reduce precision without losing the measurement

Start with [A Visual Guide to Quantization](https://www.maartengrootendorst.com/blog/quantization/). Compare [LLM.int8()](https://arxiv.org/abs/2208.07339), [SmoothQuant](https://arxiv.org/abs/2211.10438), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978) and [KIVI](https://arxiv.org/abs/2402.02750). Ask which object is compressed in each case. Weights, activations and cached state have different distributions and lifetimes.

Implement a groupwise signed INT4 weight experiment. For a group of 64, store one FP16 scale, round to integers in [−7,7] and pack two nibbles per byte. The payload takes 32 bytes plus two scale bytes, or 4.25 bits per weight before padding. First dequantize into PyTorch and measure validation loss. Only then try a fused low-precision kernel. A smaller checkpoint alone proves nothing about throughput. Compare short-prompt weight traffic with long-prompt cache traffic and decide which precision change matters.

## Pretraining

### Week 5 · Make the data pipeline reproducible

Work through the data sections of [Stanford CS336](https://stanford-cs336.github.io/spring2025/) and [the FineWeb paper](https://arxiv.org/abs/2406.17557). Use a small, appropriately licensed corpus. Record its source, version and permitted use. Deduplicate and split by source document before chunking. Train any custom tokenizer only on training data. Save a manifest, tokenizer version, shard order and a held-out set.

Build a packed token stream with document boundaries. Compare packing that allows cross-document attention with packing that masks it and resets positions. An end marker gives a cue, while an attention mask enforces isolation. Track bytes per token, padding waste, duplicate rate, data-loader wait time and tokens per second. If you change tokenizer, compare bits per byte on the same raw text in addition to loss per token.

### Week 6 · Pretrain a small decoder and recover from interruptions

Use [CS336’s basics assignment](https://github.com/stanford-cs336/assignment1-basics) and trace [llm.c](https://github.com/karpathy/llm.c). Start with 1–10M parameters and a modest token budget. Memorize a fixed batch, then train on a stream. Use AdamW, warmup, a decay schedule, gradient clipping and periodic fixed-set validation. Compare accumulating four equal microbatches to one larger batch with dropout off.

At step 100, save model, optimizer, scheduler, scaler if used, RNG states, data cursor and configuration. Resume twice and compare the next batch IDs and loss trajectory with an uninterrupted run. Record validation loss against **tokens consumed** and wall time. A run that processes more tokens per step can look better on a step-number plot while using far more compute.

### Week 7 · Choose model size and token budget together

Read [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), [Chinchilla](https://arxiv.org/abs/2203.15556) and [the Llama 3 report](https://arxiv.org/abs/2407.21783). For an initial dense training estimate use $C\approx6ND$ with N parameters and D training tokens. Matrix multiplies dominate this approximation. Long-context attention, embedding accounting, recomputation and sparse routing need separate treatment.

Run a tiny fixed-compute comparison. Try 2M parameters × 12M tokens, 4M × 6M and 8M × 3M, or shrink every token budget by the same factor. Each nominal run is about 144 trillion FLOPs before shrinking. Use actual parameter counts, comparable schedules and more than one seed if feasible. Plot held-out loss and decode time. Which checkpoint would you choose for a single evaluation? Which would you choose to serve a billion output tokens? Don’t infer a universal tokens-per-parameter rule from these small runs.

### Week 8 · Account for every training allocation

Read [ZeRO](https://arxiv.org/abs/1910.02054), [activation checkpointing](https://arxiv.org/abs/1604.06174) and [the mixed-precision section of DeepSeek-V3](https://arxiv.org/abs/2412.19437). Separate parameters, gradients, optimizer moments, optional master weights, saved activations, communication buffers and workspace. An illustrative layout with BF16 parameters and gradients, two FP32 Adam moments and an FP32 master copy costs 16 bytes per parameter before activations. Inspect your optimizer’s actual dtypes and avoid counting a master copy that doesn’t exist.

Measure peak memory and step time in FP32, BF16 autocast where supported, and with block checkpointing. Checkpointing trades extra forward computation during backward for lower activation storage. Explain why this helps training but does little for a no-grad decode loop. Study how FP8 training handles scaling, outliers and higher-precision accumulation separately from INT4 weight-only serving.

**Milestone.** Publish a run sheet with a reproducible command, token budget, checkpoint-resume evidence, loss curve, peak memory and a short account of the bottleneck. Keep the model for the next stages.

## Kernels

### Week 9 · Learn to read the machine

Read [CUDA programming basics](https://docs.nvidia.com/cuda/cuda-programming-guide/) and, if available, the memory chapters of *Programming Massively Parallel Processors* by Hwu, Kirk and El Hajj. Use the [GPU MODE lecture materials](https://github.com/gpu-mode/lectures) for exercises. Begin with contiguous and strided vector additions, then transpose a matrix. Draw the addresses accessed by the 32 lanes of one warp. Explain coalescing, divergent branches, shared-memory bank conflicts and why register pressure can reduce resident blocks.

Use [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) to find gaps and CPU launch stalls. Use [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) on the expensive kernel to inspect memory transactions, achieved bandwidth, occupancy and stalls. Maximum occupancy is not the objective. Ask whether more resident warps would hide the latency you actually measured.

### Week 10 · From a dot product to a tiled GEMM

Read [Simon Boehm’s CUDA matrix multiplication worklog](https://siboehm.com/articles/22/CUDA-MMM) alongside [Triton’s matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html). Implement one output per thread, cooperatively load shared-memory tiles, then accumulate several outputs in registers. Benchmark against the library implementation for both a wide prefill matrix and a one-row decode projection.

For an M × K times K × N multiply, count approximately 2MKN FLOPs. The ideal input-output traffic at b bytes per element is b(MK + KN + MN), assuming one read of each input and one output write. Compute that lower bound, then explain where a naive implementation rereads data. Test odd dimensions as well as tile multiples. A kernel that wins only for square powers of two may be irrelevant to your decoder.

### Week 11 · Derive FlashAttention before implementing it

Read [Online normalizer calculation](https://arxiv.org/abs/1805.02867), [FlashAttention](https://arxiv.org/abs/2205.14135) and [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html). Dense attention still compares each query with every allowed key. The opportunity is to avoid writing a giant score matrix and probability matrix to high-bandwidth memory.

For one query keep a running maximum m, a scalar denominator l and a vector numerator u. Initialize them to negative infinity, zero and zero. For a nonempty tile of valid scores s and their values V, update

$$
m'=\max(m,\max s),\quad a=\exp(m-m'),\quad p=\exp(s-m'),
$$
$$
l'=a l+\sum_j p_j,\qquad u'=a u+\sum_j p_j V_j.
$$

Finally return u/l. If a new tile raises the maximum, all old contributions must be rescaled by the same factor. Try scores [0,2] followed by [4] and scalar values [1,3] followed by [5]. After the first tile l = 1 + exp(−2). After the next, l = 1 + exp(−2) + exp(−4). Forget the rescaling and the earliest tile gets far too much influence. Skip fully masked tiles so you never subtract two negative infinities.

**Lab.** Write the tile loop in PyTorch using FP32 accumulators. Compare against a dense reference for random tile sizes, large logits, causal boundaries and a final partial tile. In backward, saving row log-sum-exp statistics lets a kernel reconstruct probabilities instead of retaining the entire matrix. Explain why extra arithmetic can make the operation faster.

### Week 12 · Turn the algorithm into a GPU kernel

Follow [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) and [FlashAttention-2](https://arxiv.org/abs/2307.08691). Assign a block of query rows to a program and stream key/value tiles through it. Study work partitioning across warps and the cost of non-matrix operations. Compare against **both** a materialized implementation and PyTorch SDPA. Determine which SDPA backend actually ran. SDPA can already dispatch to a highly optimized kernel.

For a hardware deep dive, read [FlashAttention-3](https://arxiv.org/abs/2407.08608) for Hopper’s asynchronous execution and low precision, then [FlashAttention-4](https://arxiv.org/abs/2603.05451) for Blackwell-era hardware balance. For decode, examine [Flash-Decoding](https://pytorch.org/blog/flash-decoding/). With one query there may be too few query tiles to occupy the GPU. Split the KV sequence and merge partial softmax results using the same rescaling principle.

**Milestone.** Produce a profile for 2,048 queries × 2,048 keys and another for one query × 2,048 keys. Report numerical error, time, peak allocated memory and kernel choice. FlashAttention changes **how** you compute dense attention. Sparse attention changes **which** entries participate. A KV cache changes **what is retained** across steps. These optimizations can coexist.

## Serving

### Week 13 · Build a scheduler before building an API

Read [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) and inspect [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm). Begin with a CPU simulator. Each request has arrival time, prompt length, remaining output tokens, cached length and completion time. A static batch waits for its longest sequence. An iteration-level scheduler can retire finished requests and admit others between decode steps.

Replay the same arrival trace under both policies. Include a short request arriving behind a long generation and several long prompts arriving together. Count live tokens, padded tokens, idle slots and wait time. Next connect the scheduler to the week 2 model. Verify that deterministic per-request outputs agree with isolated runs. Handle cancellation and reclaim memory even when a request stops early.

### Week 14 · Page the KV cache and share prefixes

Read [PagedAttention](https://arxiv.org/abs/2309.06180), [the vLLM PagedAttention design](https://docs.vllm.ai/en/latest/design/paged_attention/) and [SGLang’s RadixAttention](https://arxiv.org/abs/2312.07104). Separate the allocator from the attention kernel. An allocator maps logical token positions to physical pages. A paged kernel consumes that indirection without gathering a contiguous copy of the entire cache.

For a page size of 16, a 35-token request occupies three pages and leaves 13 unused slots. Position 33 is logical page 2, offset 1. Resolve it through a fake block table [9,2,14]. Implement a free list, per-page reference counts and copy-on-write when branches diverge in a shared partial page. Test random allocate, fork, append, cancel and free operations. When everything is released, the original free capacity must return.

Prefix reuse needs the same causal prefix and compatible model, adapter, positions and cache format. Two identical suffixes after different histories generally have different keys and values. Benchmark cold prompts and a repeated system prompt separately. Report useful tokens per allocated page and cached **tokens** reused, not just the fraction of requests with any hit.

### Week 15 · Schedule long prompts around active users

Read [Sarathi-Serve](https://arxiv.org/abs/2403.02310) and [the PyTorch CUDA Graphs guide](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/). A single giant prefill can occupy the GPU while existing users wait for the next token. Give an iteration a token budget, reserve work for active decodes and use the remainder for chunks of waiting prompts. Add a fairness rule so long prompts eventually progress.

Try several chunk sizes. Plot time to first token against the 95th percentile gap between output tokens. Then capture a small set of stable decode batch shapes with persistent buffers and replay them. Compare CPU launch gaps, wasted padding, capture memory and total latency. CUDA Graphs help when launch overhead matters. They cannot remove compulsory KV reads.

### Week 16 · Speculate, verify and roll back

Start with [Fast Inference via Speculative Decoding](https://arxiv.org/abs/2211.17192). Implement greedy verification first. A small model proposes k tokens. The target scores the proposal positions together. Commit the matching prefix, correct the first mismatch and discard rejected cache entries. If all match, the target can provide an additional token. Test the next decode against a fresh forward pass after a rejection.

For stochastic sampling, if the draft distribution is q and the target is p, accept proposed token x with probability min(1, p(x)/q(x)). On rejection sample from the normalized positive part of p−q. With p = [0.7,0.3] and q = [0.4,0.6], the second token is accepted half the time and rejected mass goes to the first. Simple equality testing would not recover the desired distribution. Validate frequencies on a tiny alphabet before adding [EAGLE](https://arxiv.org/abs/2401.15077) or model-specific draft heads.

**Milestone.** Sweep draft length and request concurrency. Report committed tokens per verification, draft time, verification time, rollback rate and end-to-end tokens/s. At high batch sizes the target may already be well utilized. Extra draft computation can then cost more than it saves.

## Distributed systems

### Week 17 · Make the collectives visible

Read [the Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) and [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html). Use two CPU processes with Gloo to demonstrate all-reduce, all-gather, reduce-scatter and all-to-all on labeled tensors where supported. Draw each rank’s input and output. Repeat on NCCL if you have GPUs.

For a ring all-reduce of an S-byte tensor on p ranks, each rank sends roughly 2(p−1)S/p bytes across reduction and gathering. That is a traffic estimate, not elapsed time. Small messages pay startup latency. Large messages expose link bandwidth. Identify NVLink versus inter-node paths before interpreting a trace.

### Week 18 · Split a model, then split its training state

Read [Megatron-LM `3](https://arxiv.org/abs/1909.08053) and [PyTorch FSDP](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html). Split a feedforward layer’s first projection by output channels, apply the nonlinearity locally and split its second projection by input channels. Sum partial outputs with an all-reduce. Add the output bias **once**. For SwiGLU keep corresponding activation and gate slices together. Compare to the original unsharded layer.

Contrast data parallel replicas that synchronize gradients, sharded training that gathers parameters and reduces gradient shards, and tensor parallelism that communicates **inside** each layer. Profile a small forward and backward. Label the parts of communication hidden by useful work and the exposed tail. Separately draw a two-stage pipeline and count idle slots for one versus eight microbatches.

### Week 19 · Route tokens through experts

Read [DeepSeekMoE](https://arxiv.org/abs/2401.06066), [auxiliary-loss-free balancing](https://arxiv.org/abs/2408.15664) and [DeepEP](https://github.com/deepseek-ai/DeepEP). Build eight tiny experts and one shared expert. Route each token to two specialists, sort assignments by destination, run grouped matrix multiplies, weight outputs and scatter-add to the original token order. Compare with an explicit per-token loop.

With 128 tokens and top-2 there are 256 routed assignments. Uniform routing averages 32 per expert. Now force most choices onto one expert. Log the maximum-to-mean load, destination bytes and slowest rank. Simulate dispatch and return across two ranks. Distinguish total resident expert weights, arithmetic per token and distinct expert weights touched by a whole batch. A sparse model can be expensive to store even if each token uses very little of it.

### Week 20 · Move context or move requests?

Study [Ring Attention](https://arxiv.org/abs/2310.01889), [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) and [Mooncake](https://arxiv.org/abs/2407.00079). Context parallelism splits a long sequence across devices and exchanges KV blocks or equivalent partial results. Prefill/decode disaggregation assigns different stages of a request to different workers. Each has a separate communication bill.

A 1 GiB cache moved across an effective 50 GB/s link costs at least about 21.5 ms one way, before queuing and repacking. Compare that with the time saved by avoiding interference. Repeat the calculation after cache compression. Sketch when staging transfers or overlapping them with layer execution changes the critical path. This is a good place to see why model architecture and serving infrastructure are designed together.

## DeepSeek-V4.1-Flash

Use the [official technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf), [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [released configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) and [reference model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) side by side. The report describes the algorithm, the configuration fixes dimensions, the reference shows dependencies, and a runtime determines what actually gets allocated. Record the revision you read. The figures below refer to the named Flash release. Don’t transfer them to a different checkpoint or an unspecified API backend.

### Week 21 · Reconstruct the design history

Read these in order. Draw the object that survives from one generated token to the next after each paper.

| Reading | Question to answer in your diagram |
|---|---|
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | How does multi-head latent attention compress KV into a lower-dimensional latent? Why separate positional information from content so projections can be absorbed? |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | How do routed experts, shared experts, load balancing, multi-token prediction, FP8 training and DualPipe change the cost of learning? |
| [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) | How can a cheaper indexer select positions before expensive attention? What work still grows with history length? |
| [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/553034d7dd9e06c2eeaee68cf85a17d6d4754cf0/DeepSeek_V4.pdf) | Compare compressed sparse attention with heavily compressed attention. How do they trade selectivity for compression? |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) | Which layers own global state, which recompute sparse indices and which reuse them? Which part of the prompt can skip most decoder work? |

**Small experiment.** Use a random down-projection to produce one latent per token. Expand it into per-head keys and values. Compare explicitly expanded key scores with scores computed by absorbing the key up-projection into the query. Algebraically, $q^\top(W_k c)=(W_k^\top q)^\top c$. Measure the bytes required to cache c instead of expanded tensors. This demonstrates the algebra of MLA. It does not establish the quality of a compressed model or reproduce V4.1’s cache layout.

### Week 22 · Follow a long prompt through the causal encoder and decoder

DeepSeek reports 40 backbone layers split into a 20-layer causal encoder and a 20-layer decoder. Unlike the bidirectional encoder in a translation transformer, this encoder respects token order. The decoder can derive its global memory from the final encoder representations. That makes the dependency graph unusually important.

1. **Cold prompt.** Process the prompt through the causal encoder. Its final outputs supply the decoder’s global history. Most prompt positions avoid traversing the full decoder stack.
2. **Local detail.** The decoder also uses a recent sliding window. Reconstruct local state by replaying a bounded suffix. The configured window is 128 tokens. A runtime can retain extra tokens for backtracking. Check [DeepInfer’s implementation notes](https://github.com/deepseek-ai/DeepInfer) before choosing a buffer size.
3. **Decode.** A new generated token runs through both halves. DeepSeek reports about 8B activated parameters per prompt token and 16B per decode token, versus 552B backbone parameters in total. These counts describe different things. They do not imply the model fits in the memory required for 16B weights.
4. **Resume a conversation.** Compare loading persisted global state plus replay with storing all the local state on SSD. The [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) compares persistent footprint with V4-Flash separately from its comparison of global KV bytes. Keep both baselines labeled.

Read [YOCO](https://arxiv.org/abs/2405.05254) for the earlier cross-layer memory idea. Then trace the [released generation loop](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/generate.py) and identify the boundary between prompt processing and sampling. For the systems view read [SGLang’s V4.1 optimization log](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization).

**Build a dependency simulator.** For an 8,192-token prompt draw the encoder work, the final encoder memory and the decoder’s replayed suffix, followed by 32 generated tokens. Count layer-token evaluations for a conventional 40-layer prefill and a simplified 20-layer prefill plus 20 layers over a 128-token suffix. The resulting 327,680 versus 166,400 counts are illustrative. A layer-token is not a fixed unit of time. Sparse indexing, projections, communication and local attention have different costs.

### Week 23 · Derive the 890-byte global cache

Read the `Compressor`, `Indexer` and `Attention` classes in [model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py). Compare the source-layer lists in [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json). A layer can need access to the past without owning a separate copy of it.

| CSA2 mode | Main global KV and indexer key | Sparse selection |
|---|---|---|
| Full | Produces a new source | Computes fresh indices |
| Reindex | Uses an existing source | Computes fresh indices with a new query |
| Reuse | Uses an existing source | Reuses an earlier selection |

The released KV source IDs are 2, 8, 14 and 20. Index sources additionally include 24, 28, 32 and 36. The decoder’s hierarchical indexer takes a candidate set from source 20. Its configured 2,048 blocks of eight give **up to 16,384 candidate positions** for later searches before the top-512 selection. Short histories, boundaries and validity masks can make that smaller. The first search still has work to do. It would be incorrect to conclude that the entire model now has constant cost for any context length.

**Reproduce the accounting.** The [SGLang breakdown](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization) explains the following logical representation. The main latent contains 512 FP4 values and a one-byte scale for each group of 16. The index key contains 128 FP4 values with one byte of scale per 32. The first three sources each pool two tokens into one entry. The final source keeps an entry per token.

```python
main = 512 // 2 + 512 // 16       # 256 payload + 32 scale bytes
index = 128 // 2 + 128 // 32      # 64 payload + 4 scale bytes
per_token = (main + index) * (3/2 + 1)
for length in (8192, 65536, 1_000_000, 1_048_576):
    print(length, per_token, round(length * per_token / 2**20, 2), "MiB")
```

That is **(288 + 68) × 2.5 = 890 bytes per original token**, or about **848.77 MiB at 1,000,000 tokens**. At the configuration’s 1,048,576 positions the same calculation gives 890 MiB. This is a logical global-cache average over complete groups. It excludes local windows, allocator rounding, scales beyond the specified format, metadata, buffers, model weights and replication. Actual runtime layouts can differ. A paged allocator can reduce waste and share prefixes while leaving this logical payload unchanged.

**Experiment.** On a toy sequence implement a dense oracle, pooled KV, top-k indexing, then index reuse. Plot bytes, candidates examined, fraction of dense attention mass retained and output error. Record how a rare high-score token can disappear after pooling. Inspect the first selection that lost it. This is a lossy architectural approximation, unlike the numerically equivalent online softmax in week 11. A model trained with sparse retrieval can adapt in ways a retrofit cannot.

### Week 24 · Connect pretraining, conditional computation and generation

Return to the report with a column for **training changes** and another for **runtime changes**.

- **Training and context.** The [release description](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) reports 45T multimodal training tokens, sparse attention trained at 64K and extension to 1M at the 34T-token point. Read [YaRN](https://arxiv.org/abs/2309.00071). Relate the config’s 65,536 original positions and factor 16 to its final limit. Extending the position scale alone cannot demonstrate retrieval at distance. Test evidence near the beginning, middle and end, alongside short-context quality.
- **Experts versus lookup.** Each MoE layer uses one shared expert and selects six of 384 routed experts. [Engram](https://arxiv.org/abs/2601.07372) supplies another form of conditional capacity through token-pattern lookups. A router acting on hidden states and an n-gram table acting on token identities have different locality and prefetch opportunities. Trace `Gate`, `MoE` and `Engram` in the reference. Explain why the reported 196B Engram parameters should not be added again to a backbone count that includes them.
- **Residual traffic.** Read [manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880) and revisit the ordinary residual addition in lecture 7. Draw four residual streams, the reduction to a layer input and the write back. Investigate Single-Pass mHC and why fusing mixing with normalization can reduce memory traffic.
- **Vision.** Follow an image through the vision encoder, 2D position handling, 3 × 3 spatial downsampling and projector into language-model embeddings. Estimate how the visual sequence length affects prefill and cache allocation. Use the actual processed grid rather than the source image resolution.
- **DSpark.** Compare the classical draft loop from week 16 with the released `DSparkBlock`, `DSparkMarkovHead` and `DSparkConfidenceHead`. Several draft positions can be proposed together and confidence informs verification scheduling. Track the distribution of accepted lengths on real prompts. [SGLang’s benchmark](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization) explicitly uses simulated acceptance for its headline speculative run. It is useful for studying kernels, but cannot predict your application’s acceptance rate.
- **Post-training boundary.** Identify what supervised fine-tuning, reinforcement learning and on-policy distillation change about behavior. Holding the model fixed, compare the cost of short and long reasoning outputs. A faster decode kernel can still produce a slower answer if the policy generates substantially more tokens.

### Read the production code in this order

| Repository | Trace one path |
|---|---|
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Request admission → prefill → replay → decode → draft verification. Compare its supported checkpoint revision with the report. |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Read the supported attention shapes, cache format and split/reduction logic before reading kernel code. |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | Compare dense and grouped GEMMs, scale placement and alignment constraints. |
| [DeepEP](https://github.com/deepseek-ai/DeepEP) | Follow a token through dispatch and combine. Contrast throughput-oriented prefill with latency-sensitive decode. |
| [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) | Follow one request through scheduling, cache ownership, model execution and output streaming. Pin a commit before taking notes. |

## Final project

**Question.** You have an interactive coding assistant with repeated repository prefixes and occasional large document uploads. Where would you spend the next engineering week, and what evidence would change your mind?

Use the same small checkpoint and replay a saved workload. Implement one change at a time. Keep pretraining quality experiments separate from inference optimizations that are expected to preserve outputs.

| Workload | Sweep | Likely constraint to investigate |
|---|---|---|
| Interactive chat | 128 input, 128 output, concurrency 1 then 8 | Weight reads, launch latency and draft overhead |
| Document analysis | 4,096 input, 32 output, cold and warm | Prefill, long-context attention and prefix reuse |
| Long generation | 256 input, 1,024 output | KV growth, per-step reads and cache pressure |
| Mixed arrivals | Interleave the first three at rising offered request rates | Queuing, fairness, fragmentation and tail latency |

Use smaller lengths if the trained context or device requires it. Keep arrivals, sampled lengths, seeds, prompt IDs, precision, decoding policy, framework revision and hardware fixed across comparable runs. Include warmup, multiple repetitions and a cold-cache pass. Separate useful output tokens from padding and rejected drafts. A serving result needs an offered load and a latency target.

- **TTFT** runs from arrival through queuing and prefill to the first visible token.
- **ITL** measures the gaps between successive visible tokens. Report median and p95. Mark whether speculative tokens were streamed in a burst.
- **Throughput** counts committed output tokens per wall-clock second across all requests. Report input throughput separately.
- **Goodput** counts completed requests per second satisfying your chosen TTFT and ITL limits. State those limits before comparing schedulers.
- **Memory** distinguishes logical live KV bytes, reserved pages and peak device allocation. Record cache hits, evictions and recomputations.
- **Quality** uses held-out loss, retrieval accuracy or distributional agreement as appropriate. Greedy output equality alone is weak evidence for quantized or stochastic systems.

Deliver a two-page engineering memo, a reproducible benchmark command, a trace annotated with three expensive operations and a diagram of one prompt through V4.1. For every claim label it **measured**, **estimated** or **reported by the authors**. End with a table containing baseline, change, expected benefit, observed benefit, regression and the workload where you would disable the optimization.

### Questions to answer without looking anything up

- [ ] Why can an exact FlashAttention kernel make prefill faster without reducing persistent cache capacity requirements?
- [ ] When can a paged cache improve concurrency while making a single request slower?
- [ ] How many bytes does the next token add for an ordinary GQA model? Why is V4.1 different?
- [ ] What breaks if a cached query at position 4,096 uses position zero or a top-left causal mask?
- [ ] Why might a checkpoint with fewer active parameters still require more GPUs?
- [ ] How would you distinguish data starvation, HBM traffic, excess kernel launches and an exposed collective on a trace?
- [ ] What changes if you double training sequence length at fixed tokens per optimizer step?
- [ ] Which V4.1 optimizations require training the architecture, which can be implemented in a serving engine, and which assumptions are specific to a hardware generation?
