# Evidence

Result data behind figures in the writeup that `../result.json` does not hold. Each file is an extract of the organisers' kit output, with the kit's own field names. Previews ran one launch a side and are never judged results.

- `entry-12bfbbe8-row.json`: the kit row of our earlier entry, 12bfbbe8, on one H200 (gain 2.2166, 3 repeats a side). 12bfbbe8 is an ancestor of 8ea72460 on this branch. It holds methods 1 to 14; methods 15 to 20 came after it. At all nine points 8ea72460's `step1_loss`, `loss_mean` and `step1_grad_norm` in `../result.json` equal the values here, so methods 15 to 20 leave the row's losses and step-1 gradient norms unchanged.
- `offgrid-8ea72460.json`: seven points off the kit's grid on one H200, one launch each for the base db5cca3f, 8ea72460 and 12bfbbe8, and the summary of the 25-input check with methods 15 and 16 on and off.
- `h100-preview-f1a1dc9e.json`: previews on one 80 GB H100 of f1a1dc9e, whose `halo/` and `scripts/` trees equal 8ea72460's, at the base's largest batches on that card and at 1k, 2k, 4k and 8k x1.
- `previews-b200-b300-rtx.txt`: the preview job's summary line per point for 8ea72460 on a B200, a B300 and an RTX PRO 6000.
