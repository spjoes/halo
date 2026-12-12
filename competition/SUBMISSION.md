# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @spjoes
- Branch of the public fork that holds the final code: work

## What changed and why

On short rows the one-GPU Inkling-2-Mini LoRA step waited on tens of thousands of small kernel launches. On long rows it waited on FlexAttention's per-score relative-bias gather. `halo/kernels/relative_bias_attention.py` replaces that gather with a Triton forward and backward. Inkling 2's small fp32 helpers run as fused Triton kernels, with backward passes that round like the upstream torch ops. Three of them load 16 bytes at a time and stay bit-identical.

Once those kernels were in, the short-row step was host-bound, and under the row's reentrant checkpointing each decoder-layer forward ran twice. `halo/models/recompute_skip.py` skips recomputing calls whose activations fit in free memory while keeping the same checkpoint node, so losses and gradients match full checkpointing bit for bit. When every call is kept, `halo/models/step_graphs.py` replays the decoder step from two CUDA graphs, and uses them only after one replay matches the eager step bit for bit. An in-place logit softcap and two tensors rebuilt in the backward give the skip more room. The head projection pads its rows to a multiple of 8 so cuBLAS picks a faster kernel, and we measured bit-identical logits on H200.

The skip, the graphs, the memory changes and the padded head run only when every trained text-model parameter belongs to a PEFT adapter. A full fine-tune runs the base path.

None of the twenty other public entries we read in this track holds, at its 11 Dec head, one rounding rule matching sigmoid, exp and rsqrt to torch op for op, generated per-kernel argument binding, the kept checkpoint node, or CUDA graphs of that step. `competition/results/private-push-times.txt` holds our private repo's push events, which date each of these four.

## Result

On one H200 the organisers' kit (`compare.py run`) measured the reference row against the base commit db5cca3f: 25 steps per launch, one discarded warm-up launch and 3 interleaved repeats per side, seed 42. Over the 9 points that fit on both sides, the geometric mean is 2,456.6 tokens/s/GPU for the base and 7,429.2 for ours, a gain of 3.0242. All 7 kit checks passed at every point on every repeat, and no point fell within noise. Seq 32k at batch 1 fits our commit (111.6 GiB allocated) but not the base, so it is not counted. The kit measured bc9fbe90, and `git diff bc9fbe90 HEAD -- halo/ scripts/` is empty.

| Point | Base tokens/s/GPU | Ours |
|---|---|---|
| seq 1k, batch 1 | 1196.6 | 5310.5 |
| seq 1k, largest batch that fits (16) | 2703.7 | 8138.5 |
| seq 2k, batch 1 | 2239.0 | 7089.9 |
| seq 2k, largest batch that fits (8) | 2867.6 | 7880.4 |
| seq 4k, batch 1 | 2678.9 | 8682.5 |
| seq 4k, largest batch that fits (5) | 2900.6 | 7643.1 |
| seq 8k, batch 1 | 2742.9 | 7844.8 |
| seq 8k, largest batch that fits (2) | 2817.0 | 7534.4 |
| seq 16k, batch 1, also its largest batch | 2612.9 | 7279.2 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

On one H200 the first run from a fresh clone and empty cache, download included, takes 4 minutes.

## What it builds on

We did not reuse any code, only these ideas, and `builds_on` lists what we added:

- newjordan's [opt-inkling entry](https://github.com/newjordan/halo/tree/opt-inkling): skipping the checkpoint recompute where memory allows, and graphing the whole decoder step when every call skips.
- Droptops' [opt-inkling entry](https://github.com/Droptops/halo/tree/opt-inkling): turning checkpointing off on layers that fit in free memory.
- Rooster-Cogburn77's [opt-inkling entry](https://github.com/Rooster-Cogburn77/halo/tree/opt-inkling): skipping bias work for keys past the relative extent, and saving the grouped GEMM input only when the expert weights train (we use that rule unchanged and do not claim it).
- [lunomi-inkling](https://github.com/slatesys/lunomi-inkling) (MIT): which Inkling 2 operations to fuse for the message-gate blend and the dynamic short convolution.
- [Liger Kernel attention residuals](https://github.com/linkedin/Liger-Kernel) (`src/liger_kernel/ops/attn_res.py`, BSD-2-Clause): fusing an attention residual into one per-token kernel.

## Limits

Losses are not bit-identical to the base, because our kernels round once where upstream rounds after each op. The skip avoids the reentrant checkpoint recompute whenever free memory allows. It needs no flag, and every kit check passes with it on. On 8 Dec the organisers told us this is acceptable, and that at equal speedup less memory ranks higher; they have that message. At batch 1 up to 8k our commit uses more memory than the base, but only free memory. Short-row throughput depends on the host CPU. The skip and the graphs were only fully measured on the H200, on this row. The full list is under `limitations` in the manifest.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @spjoes, 2026-12-01
