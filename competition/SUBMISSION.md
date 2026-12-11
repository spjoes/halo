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

The one-GPU Inkling-2-Mini LoRA step waited on tens of thousands of small kernel launches at short rows and on FlexAttention's per-score relative-bias gather at long ones. `halo/kernels/relative_bias_attention.py` replaces that gather with a Triton forward and backward, and Inkling 2's small fp32 helpers run as fused Triton kernels whose backwards round as the torch ops upstream calls. With the kernels in place the short-row step was host-bound, and under the row's reentrant checkpointing every decoder-layer call ran its forward twice. `halo/models/recompute_skip.py` skips the recompute on calls whose activations fit in free memory, inside the same checkpoint node, so losses and gradients equal full checkpointing's bit for bit. Where every call is kept, `halo/models/step_graphs.py` replays the decoder step from two CUDA graphs, kept only after one replay matches the eager step bit for bit. Three memory changes give the skip more room, and the skip, the graphs and these changes run only where every trained parameter of the text model belongs to a PEFT adapter; a full fine-tune runs the base path.

Coding agents, listed in the manifest, built it under the team lead's direction. No other entry in this track whose public code we could read before submitting holds these: the direct Triton launch, the rounding rule (sigmoid, exp and rsqrt matched to torch op for op), argument binding generated per kernel, the kept checkpoint node and CUDA graphs of that step, and the head's fp32 logits softcapped in place. AdamWBF16's sm90 launch is left out: the launch itself is base Halo's. `competition/results/private-push-times.txt` dates each from our private repository's push events.

## Result

On one H200 the organisers' kit (`compare.py run`) measured the reference row against the base commit db5cca3f: 25 steps per launch, one discarded warm-up launch and 3 interleaved repeats per side, seed 42. Over the 9 points that fit on both sides, the geometric mean is 2,443.0 tokens/s/GPU for the base and 6,946.1 for ours, a gain of 2.8432. All 7 of the kit's checks passed at every point on every repeat, and no point fell within noise. Seq 32k at batch 1 fits ours, at 111.6 GiB allocated, and not the base, so it is not counted. The kit measured commit 8ea72460, whose `halo/` and `scripts/` equal this branch's: `git diff 8ea72460 f1a1dc9e -- halo/ scripts/` is empty.

| Point | Base tokens/s/GPU | Ours |
|---|---|---|
| seq 1k, batch 1 | 1145.7 | 4991.8 |
| seq 1k, largest batch that fits (16) | 2707.5 | 7583.4 |
| seq 2k, batch 1 | 2200.6 | 6609.3 |
| seq 2k, largest batch that fits (8) | 2873.8 | 7364.1 |
| seq 4k, batch 1 | 2682.4 | 8081.6 |
| seq 4k, largest batch that fits (5) | 2905.5 | 7166.0 |
| seq 8k, batch 1 | 2750.0 | 7347.7 |
| seq 8k, largest batch that fits (2) | 2818.2 | 7041.3 |
| seq 16k, batch 1, also its largest batch | 2616.3 | 6818.9 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

On one H200 the first run from a fresh clone and empty cache, download included, takes 4 minutes.

## What it builds on

No code was reused; we took these ideas and say in `builds_on` what we added:

- newjordan's [opt-inkling entry](https://github.com/newjordan/halo/tree/opt-inkling): skipping the checkpoint recompute where memory allows, and graphing the whole decoder step when every call skips.
- Droptops' [opt-inkling entry](https://github.com/Droptops/halo/tree/opt-inkling): turning checkpointing off on layers that fit in free memory.
- Rooster-Cogburn77's [opt-inkling entry](https://github.com/Rooster-Cogburn77/halo/tree/opt-inkling): keys past the relative extent need no bias work; and saving the grouped GEMM's input only where the expert weights train, which we apply as it stands and do not claim.
- [lunomi-inkling](https://github.com/slatesys/lunomi-inkling) (MIT): which Inkling 2 operations to fuse for the message-gate blend and the dynamic short convolution.
- [Liger Kernel attention residuals](https://github.com/linkedin/Liger-Kernel) (`src/liger_kernel/ops/attn_res.py`, BSD-2-Clause): fusing an attention residual into one per-token kernel.

## Limits

Losses are not bit-identical to the base's, since the kernels round once where upstream rounds after each op. The skip drops the recompute the row's reentrant checkpointing asks for, where memory allows; on 8 Dec an organiser answered our team lead that this is fine, and that a submission with the same speedup and less memory ranks above ours unless ours is much faster. At the one-row points up to 8k ours holds more memory than the base, and only where the device has it free. The short-row rates move with the host's CPU. The skip and the graphs were measured in full on the H200 and this row only. The manifest's `limitations` holds the full list.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @spjoes, 2026-12-01
