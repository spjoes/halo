# Scan of the public entries behind "Found in no other public entry"

This file backs the five items our writeup claims as found in no other public entry of the opt-inkling track's
sft-step-time category, and records the nearest public work for a sixth, the in-place softcap, which the writeup does not
claim. For each item it gives our code at the submitted commit bc9fbe90 and our first push, then
what each of nine other public entries holds nearest to it, by repository, file and line, at the head we read. It
describes other teams' code in words only and quotes none of it. All times are 2026, UTC. A rescan on 11 Dec, at the end of this file, read eleven more entries and the nine's later commits: it withdraws method 7 and narrows method 9.

## How the scan was done

- Finding the entries. On 6 Dec we listed the forks of whitecircle/halo pushed since 1 Dec, read the
  `competition/submission.yaml` on every branch head that is not an upstream commit, and kept the entries whose
  manifest names opt-inkling and sft-step-time. That gave six entries. Three more appeared later: newjordan's and
  mevlanayalcin's, read on 7 Dec, and Pranav-Karra-3301's, read on 8 Dec.
- Reading them. For each entry we read its changes under `halo/` against the base commit its manifest names, so a
  base Halo file it never touched is not counted as its work.
- Searching per item. On 8 Dec, at each entry's head as of 14:10, we searched the entry's whole `halo/` for each
  item's mechanism, read every hit, and checked it against the entry's own list of changed files.
- Dates. Our push times are the first GitHub push or branch-creation events of our private repository whose branch head holds the item's
  commit (`competition/results/private-push-times.txt`). For other teams we can see only public pushes, so each of
  their dates is the first public push of the branch, from GitHub's events for that fork.
- Limits. Code was read, not run. Branches without a `competition/submission.yaml`, forks of forks and private
  repositories are outside the scan. We read each entry's head of 8 Dec, so code an entry later removed is not
  covered.

## The entries read

| Team | Branch | Head read (8 Dec, 14:10) | Base of the entry | First public push of the branch |
|---|---|---|---|---|
| Rooster-Cogburn77 | `opt-inkling` | 4e5b1d00 | 2e91de0e | 5 Dec 00:55:07 |
| Microck | `opt/inkling-fused-softcap-glu` | 308f6e06 | db5cca3f | 4 Dec 15:57:21 |
| Droptops | `opt-inkling` | 23f5ead1 | 71fadc48 | 6 Dec 09:53:45 |
| mr-jones123 | `optimization/inkling-2-mini` | db4f4c22 | 85b2d556 | 6 Dec 07:33:28, on a branch since renamed |
| sean-regents | `opt-inkling` | 41c2fe97 | e4048dd7 | 3 Dec 23:18:12 |
| billy-enrizky | `opt-inkling` | b1585edb | e4048dd7 | 3 Dec 15:40:51 |
| newjordan | `opt-inkling` | 5619bce0 | 2ffbfc15 | 6 Dec 23:18:48 |
| mevlanayalcin | `opt-inkling` | b0657e12 | 37fee13f | 7 Dec 16:39:17 |
| Pranav-Karra-3301 | `opt-inkling-wave2` | 7522d247 | 4a6c0a60 | 8 Dec 04:46:58 |

## Per item

File paths below are in the named team's repository at the head in the table above.

### Method 7, the direct launch

Ours: a warm launch goes straight to Triton's compiled launcher (`halo/kernels/triton_launch.py:229`). First pushed
2 Dec 00:40:52.

No entry changes Triton's launch path. None of the nine changes a launch module, and a search of each `halo/` for
Triton's launcher internals finds only base Halo's FLA launch wrapper, which every entry leaves as the base has it.

### Method 9, the rounding rule

Ours: the kernels match sigmoid, exp and rsqrt to torch op for op (`halo/kernels/correctly_rounded.py:8-14`), with
the gradient-cosine measurement behind the rule. First pushed 3 Dec 03:24:43, rsqrt as torch rounds it 06:44:06.

| Team | Nearest related code |
|---|---|
| Microck | A correctly rounded divide in one kernel, `halo/kernels/fused_glu.py:133-134`; its sigmoid stays Triton's approximate one (`:123`, `:135`). No rule is stated for sigmoid, exp or rsqrt |
| Droptops | Triton's rsqrt, which rounds as torch's does, in its norm kernels (`halo/kernels/inkling2.py:179`, `:365`, `:712-713`), with no rounding rule stated; sigmoid and exp stay approximate |
| Rooster-Cogburn77 | Approximate sigmoid (`halo/kernels/fused_glu.py:120`, `:155`, `:162`) |
| mr-jones123 | Approximate sigmoid (`halo/kernels/fused_glu.py:121`, `:157`, `:162`) |
| sean-regents | Approximate sigmoid (`halo/kernels/fused_glu.py:122`, `:132`, `:169`) |
| billy-enrizky | Approximate sigmoid (`halo/kernels/fused_glu.py:110`, `:145`, `:186`) |
| newjordan | Approximate sigmoid and exp (`halo/kernels/attention_sink_scale.py:31`, `:177`, `:219`; `halo/kernels/block_residual.py:164`) |
| mevlanayalcin | Approximate sigmoid (`halo/kernels/fused_glu.py:111`) |
| Pranav-Karra-3301 | Approximate sigmoid, exp and rsqrt (`halo/kernels/attention_sink.py:52`, `:111`; `halo/kernels/attention_residual.py:85`, `:89`) |

No entry's writeup, docs or manifest states a rounding rule, and none records a gradient-cosine measurement.

### Method 14, the generated binder

Ours: a binder generated per kernel binds each warm launch's arguments (`halo/kernels/triton_launch.py:124`, `:150`,
`:191`). First pushed 5 Dec 20:49:10.

No entry generates an argument binding. The rest of method 14, a bare forward where no gradient is needed, is not
claimed: newjordan's entry also has one (`halo/kernels/gradient_mode.py:6-13`, public 6 Dec 23:18).

### Method 15, the kept checkpoint node

Ours: a call whose recompute is skipped keeps its reentrant-checkpoint node, so its gradients equal full
checkpointing's bit for bit (`halo/models/recompute_skip.py:81`, `:117`). First pushed 7 Dec 06:09:18. The idea of
skipping the recompute is credited to newjordan and Droptops in our `builds_on`.

| Team | Nearest related code |
|---|---|
| Droptops | Skips the recompute by turning checkpointing off on the chosen layers for the call (`halo/models/families/inkling2.py:73`, `:137-144`); public 6 Dec 09:53 |
| newjordan | Turns checkpointing off on the calls its plan skips (`halo/models/families/inkling2.py:798-834`); public 6 Dec 23:18 |
| mevlanayalcin | Turns checkpointing off on the tail of layers its plan fits (`halo/models/families/inkling2.py:845-919`); public 7 Dec 16:39 |
| The other six | No change to gradient checkpointing |

None keeps the checkpoint node on a skipped call.

### Method 16, CUDA graphs of the kept-node step

Ours: the kept-node step replays from two CUDA graphs, its backward captured as autograd's own backward into fixed
gradient buffers (`halo/models/step_graphs.py:86-103`, `:562`). First pushed 7 Dec 08:52:34 (37762b8e); an earlier step was graphed from 05:27:29. The idea of graphing the
whole step when every call skips is credited to newjordan in our `builds_on`.

| Team | Nearest related code |
|---|---|
| newjordan | Graphs its whole text backbone (`halo/kernels/inkling2_cudagraph.py:1-4`, `:165`), admitted only when every call runs with checkpointing off (`halo/models/families/inkling2.py:693-695`); no checkpoint node in the graph; public 6 Dec 23:18 |
| The other eight | No CUDA graph capture; a search of each `halo/` finds only base Halo's weight-sync client |

### Method 18, the in-place softcap

Ours: the head's fp32 logits plane is softcapped in place, forward and backward (`halo/kernels/logit_softcap.py:12`,
`:36`, wired at `halo/models/families/inkling2.py:545-556`). First pushed 7 Dec 18:21:16.

Eight of the nine entries never build the fp32 plane: they route the head into a fused softcapped cross-entropy,
base Halo's or Liger's, or write a chunked one of their own. The earliest public is billy-enrizky's (3 Dec 15:40:51),
then sean-regents' (3 Dec 23:18:12). Microck changes neither the head nor the loss. No entry rewrites the head's plane in
place.

| Team | Nearest related code |
|---|---|
| sean-regents | Hands the softcap to Liger's fused loss as `final_logit_softcapping` and turns it on by default for both Inkling 2 families (`halo/model_loading/liger/cross_entropy.py:149`; `halo/model_loading/liger/family_specs.py:291`, `:302`); public 3 Dec 23:18:12 |
| Rooster-Cogburn77 | The same switch (`halo/model_loading/liger/family_specs.py:298`, `:309`; `halo/model_loading/liger/cross_entropy.py:157-158`); public 5 Dec 00:55 |
| mr-jones123 | The same switch (`halo/model_loading/liger/cross_entropy.py:155`; `halo/model_loading/liger/family_specs.py:310`); public 6 Dec 07:33 |
| billy-enrizky | Removes base Halo's refusal and routes both Inkling 2 families into base Halo's hidden-state fused cross-entropy, softcap and vocabulary cut inside the kernel (`halo/model_loading/liger/cross_entropy.py:122`, `:177`, `:307`; `halo/model_loading/liger/family_specs.py:289-290`, `:300-301`); first public 3 Dec 15:40:51, the earliest |
| Droptops | A chunked softcapped cross-entropy of its own (`halo/kernels/inkling2.py:911-975`); public 6 Dec 09:53 |
| newjordan | A chunked softcapped cross-entropy of its own (`halo/kernels/softcap_flce.py`, dispatched at `halo/model_loading/liger/cross_entropy.py:129-136`); public 6 Dec 23:18 |
| mevlanayalcin | A chunked frozen-head loss with a softcapped cross-entropy (`halo/models/families/inkling2.py:924`, `:957-995`); public 7 Dec 16:39 |
| Pranav-Karra-3301 | A chunked cross-entropy that writes the softcapped gradient in place into its chunk buffer (`halo/kernels/frozen_head_loss.py:22`, `:108-118`), a different buffer from the head's plane; public 8 Dec 04:46 |
| Microck | No head or loss change |

## What the scan does not claim

Methods 1 to 5, 8, 10, 12, 13, 17, 19 and 20 have related or equal code in other entries, as, from the 11 Dec rescan, does method 7, and methods 13, 15, 16 and 17 build on
other teams' ideas, which our `builds_on` credits. Method 6 extends base Halo's own multi-tensor launch to sm90, so the
list leaves it out. Method 11, the SM90 tile set, was found in no other entry either, but it has no gain on the row,
so it is not claimed.

## Rescan of 11 Dec

- Finding the entries. On 11 Dec at 19:44 we listed all 1,327 forks of whitecircle/halo, read every branch head's
  `competition/submission.yaml` through GitHub's GraphQL API between 19:44 and 19:47, and kept those naming
  opt-inkling and sft-step-time. Eleven entries are new to this file. One of them, czhou578's, had carried such a
  manifest since 7 Dec 04:14 and the 8 Dec scan missed it. First public pushes come from each repository's activity
  feed, which gives the nine the same times as the 8 Dec scan.
- Reading them. The eleven new entries were read in full under `halo/` against the base each manifest names. For the
  nine above we read only what each branch gained after its 8 Dec head. Code was read, not run, as before.

| Team | Branch | Head read (11 Dec) | Base of the entry | First public push of the branch |
|---|---|---|---|---|
| AdelZakirov | `opt-inkling-attn` | 1e076616 | bbf58212 | 11 Dec 16:13:01 |
| Cganzorig | `opt-inkling-release` | d4d694b6 | 37fee13f | 9 Dec 21:42:21 |
| chafreaky | `rtx-round17-fp8-attn-and-ptx-decode` | 3079b97d | d1828363 | 10 Dec 16:37:24 |
| chinesepowered | `opt-inkling-sft-exact` | 4116b6c9 | 70cd62be | 11 Dec 02:23:41 |
| czhou578 | `work` | f7e74515 | 2e91de0e | 7 Dec 04:14:25; this head 11 Dec 05:26:47 |
| ihansel | `opt-inkling` | 3b4b51b1 | d1828363 | 11 Dec 07:26:42 |
| legchikov | `submission` | 201bc5ed | db5cca3f | 11 Dec 12:21:27 |
| rohanarun | `opt-inkling` | 8022bc0f | e4048dd7 | 10 Dec 13:49:06 |
| solumos | `opt-inkling` | 843f61f6 | 70cd62be | 11 Dec 01:54:22 |
| valtteri-hashlist | `opt-inkling` | ea625451 | 2ffbfc15 | 10 Dec 10:43:49 |
| zereraz | `opt/inkling2-wave5` | 9e4f2471 | 2e91de0e | 10 Dec 20:12:42 |

Of the nine, Rooster-Cogburn77 (now a5c77e07) and Droptops (08cce1fb) gained no change under `halo/`, billy-enrizky
(9628fef1) gained a softcapped SwiGLU with Triton's approximate sigmoid, and the other six heads had not moved.

### Per item, 11 Dec

- Method 7, the direct launch: WITHDRAWN as found in no other entry. solumos's entry also sends a warm launch straight
  to the compiled kernel's own launcher (`halo/kernels/triton_launch.py:139-292`), keyed by a launch key each call
  site builds by hand (for example `halo/kernels/fused_glu.py:412-456`), where ours derives the key from the arguments.
  Its file's first commit is dated 5 Dec 09:24 by its author, and it was first public on 11 Dec 01:54:22. Ours was first
  pushed to our private repository on 2 Dec 00:40:52. The other new entries leave base Halo's launch path as it is.
- Method 9, the rounding rule: NARROWED. Three entries compute the softcapped SwiGLU's sigmoid as we do, from
  libdevice's exp under a round-to-nearest divide, to match torch: Cganzorig (`halo/kernels/fused_glu.py:151`, public
  9 Dec 21:42), chafreaky (`halo/kernels/softcapped_swiglu.py:47`, public 10 Dec 16:37) and legchikov
  (`halo/kernels/softcapped_swiglu.py:36-38`, public 11 Dec 12:21), whose docstring states that rule for that kernel
  (`:1-4`). chinesepowered matches torch's rsqrt norm bit for bit (`halo/kernels/weightless_rms_norm.py:1-5`). No entry
  states one rule across sigmoid, exp and rsqrt, and none records a gradient-cosine measurement behind its rounding.
- Method 14, the generated binder: holds. No entry generates a binder. solumos's warm launches pass a positional tuple
  and a hand-built key instead of running Triton's binder (`halo/kernels/fused_glu.py:412-456`); nothing is generated
  per kernel.
- Method 15, the kept checkpoint node: holds at every head. chafreaky's history held the same mechanism: a layer run
  with grad inside its reentrant checkpoint, the graph kept and replayed from the recompute through a custom node
  (`halo/callbacks/inkling2_retained_layers.py:191-241`). It was live from commit 7f82e3fb, dated 8 Dec 09:04 by its
  author, until fa2ba955 (8 Dec 14:34), and first public 10 Dec 16:37:24; at its head the path is unreachable (`:342-347`).
  Ours was first pushed 7 Dec 06:09:18. czhou578 keeps only the attention kernel's first-pass graph inside the
  checkpoint (`halo/models/attention/inkling2_relative_flex.py:331-380`, commit dated 7 Dec 09:23, public 11 Dec
  05:26:47). ihansel, solumos, zereraz and AdelZakirov turn checkpointing off, or move it, where memory allows.
- Method 16, graphs of the kept-node step: holds. chafreaky, ihansel, solumos and AdelZakirov capture a forward and
  backward in CUDA graphs, each only with checkpointing off on every layer it captures, so no graph holds a
  checkpoint node.
