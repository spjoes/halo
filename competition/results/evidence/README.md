# Evidence

Result data behind figures in the writeup that `../result.json` does not hold. Each file is an extract of the organisers' kit output, with the kit's own field names. Previews ran one launch a side and are never judged results. The first four files hold runs of 12bfbbe8, 8ea72460 or f1a1dc9e, ancestors of the measured commit bc9fbe90, which ran on H200 only, in its row in `../result.json`; the last two hold bc9fbe90's own runs, the first of them beside 8ea72460's.

- `entry-12bfbbe8-row.json`: the kit row of our earlier entry, 12bfbbe8, on one H200 (gain 2.2166, 3 repeats a side). 12bfbbe8 is an ancestor of bc9fbe90 on this branch. It holds methods 1 to 14; methods 15 to 24 came after it. At all nine points bc9fbe90's `step1_loss`, `loss_mean` and `step1_grad_norm` in `../result.json` equal the values here, so methods 15 to 24 leave the row's losses and step-1 gradient norms unchanged.
- `offgrid-8ea72460.json`: seven points off the kit's grid on one H200, one launch each for the base db5cca3f, 8ea72460 and 12bfbbe8, and the summary of the 25-input check with methods 15 and 16 on and off.
- `h100-preview-f1a1dc9e.json`: previews on one 80 GB H100 of f1a1dc9e, whose `halo/` and `scripts/` trees equal 8ea72460's, at the base's largest batches on that card and at 1k, 2k, 4k and 8k x1.
- `previews-b200-b300-rtx.txt`: the preview job's summary line per point for 8ea72460 on a B200, a B300 and an RTX PRO 6000.
- `rows-8ea72460-vs-bc9fbe90.txt`: per point, whether every launch's 25 losses, 25 gradient norms, batch digests and layout digests in the kit's recordings are equal between 8ea72460's row (8 Dec) and bc9fbe90's (11 Dec), on each side. They are equal at all ten points; at 32k x1 the base has no recordings, as it does not fit.
- `cold-bc9fbe90.txt`: the cold run of `run.command` for bc9fbe90 and the base on one H200, 11 Dec, from fresh clones with an empty Hugging Face cache and no token: the job's own summary lines.
