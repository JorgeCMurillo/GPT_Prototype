# Equivalent comparison controls

[Side-by-side review](generated/review.md) · [Paired JSONL](generated/pairs.jsonl) · [Source hashes](generated/manifest.json)

Each of 15 original pairs has one matched converse. Both contexts and the key stay fixed. Both targets exchange the arguments and invert the comparison. This tests sensitivity to equivalent wording. The entity order and predicate change together, so a score difference cannot isolate either change alone.

The pilot covers four size comparisons, four spatial scenes, four time comparisons and three quantitative chains. It omits comparisons with ambiguous viewpoints and events whose sequence would change. The temporal items include midnight rollover and duration comparisons. The quantitative sample uses one name rotation and premise order across three routes. It is a diagnostic outside all primary scores.

Group by `scenario_group_id` and use `target_converse` to distinguish original and converse. Each link has two binary pairs. Require both directions on both pairs for a consistent success. Keep linked rows together in splits and avoid pooling the original copies into the source releases.

Run `python3 diagnostics/target_converse_pilot/generate.py` from moonshotGPT to regenerate. Run `python3 -m pytest -q diagnostics/target_converse_pilot` to check the saved files.
