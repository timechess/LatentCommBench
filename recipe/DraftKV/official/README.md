# Upstream Draft-KV Stage 1/2/3 code

The Python files in this directory are copied from `vendor/DraftKV` (Apache-2.0).
Their source headers identify that origin. Package imports point to
`recipe.DraftKV.official`. The split Qwen implementation is adapted to the
Transformers 5 cache/mask API without changing its logits. Stage 3 has one policy
change: absence of a reconstruction-eligible `best.pt` no longer makes a completed
run fail; its `last.pt` remains available and is exported as `last.ckpt`. The copied
Stage-1 evaluator also separates training mode (`overfit`/`pilot`) from reconstruction
profile (`base`/`longrun`), fixing an upstream variable overwrite that otherwise
rejects the checkpoints produced by the upstream long-run launcher itself.

`recipe.DraftKV.pretrain` supplies the upstream Stage-1/2 arguments from
`run_three_stage_training.sh`. `recipe.DraftKV.posttrain` adapts the project's
ARC-Easy/ARC-Challenge bundle to the upstream Stage-3 schema and runs the copied
trainer. The project-wide shared prompt is retained after checking that its task
content and answer contract are equivalent. Both launchers write lossless native
checkpoint exports.
