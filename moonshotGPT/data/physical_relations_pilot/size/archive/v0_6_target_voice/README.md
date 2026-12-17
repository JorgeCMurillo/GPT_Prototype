# Size v0.6 before the area wording revisions

This frozen release preserves all 85 v0.6 minimal pairs, their manifest,
review text, and exact generator source before v0.7 revised seven area pairs.
The active suite is described in [the size README](../../README.md).

The original hierarchy, gold evidence and answer keys remain available here.
To rescore likelihoods computed on these exact archived prompts, pass
`--category size --pairs data/physical_relations_pilot/size/archive/v0_6_target_voice/pairs.jsonl`
to the shared reporter. Use the current reporter; `input_generator.py` is a
provenance snapshot. Archived and current prompts require separate likelihoods.
