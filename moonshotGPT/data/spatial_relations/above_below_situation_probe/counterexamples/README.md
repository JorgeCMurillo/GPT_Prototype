# Above/below counterexamples for v1.3

[Read all 26 pairs](generated/review.md) · [Physical cases](cases.csv) · [Scores by family](generated/shortcut_scores.json) · [File hashes](generated/manifest.json)

The ball moves from step 3 to step 4. When the cone stays on step 2, the ball ends **above** it. When the cone stays on step 5, the ball ends **below** it. The ball's entire path and the two possible answers stay the same. A prediction based only on the ball must fail on one of the two scenes.

## Two diagnostic sets

| Set | Physical pairs | Rendered pairs | What stays fixed within a pair |
|---|---:|---:|---|
| [Fixed target](generated/fixed_target.jsonl) | 15 | 2,880 | The target ends at the same level. The reference ends on opposite sides of it. |
| [Same band](generated/same_band.jsonl) | 11 | 2,112 | All four final levels are in the same group, either 1–3 or 4–5. |

The fixed-target set keeps the target's whole path unchanged in 14 pairs. In the target-crossing case it must approach step 3 from different directions to cross the stationary reference in both scenes. Levels 1 and 5 cannot serve as fixed targets because nothing can finish below 1 or above 5.

Both sets cover static placement, target crossing, reference crossing, motion without crossing and both objects moving. The CSV uses a single number for a stationary object and `3>4` for motion from level 3 to level 4. Each case has 192 variants from the original four object pairs, four evidence types, three lengths, two context orders and two answer entity orders. These are repeated measurements. Some individual scenes recur across sets. Keep the variants together and report the two sets separately.

## Shortcut checks

Each cell shows family-balanced **accuracy / fraction of pairs with both answers correct**. The cutoff is 4. The chosen object is predicted to be above the other if its final level is 4 or 5, and below otherwise. The prediction is reversed when the selected object comes second in the answer. Only the first rule uses the designated target identity from metadata.

| Rule | Original applied v1.3 | Fixed target | Same band |
|---|---:|---:|---:|
| Track the designated target | 90% / 80% | 50% / 0% | 50% / 0% |
| Track the subject of the answers | 90% / 80% | 69.17% / 38.33% | 50% / 0% |
| Track the sole mover, otherwise the answer subject | 100% / 100% | 62.50% / 25% | 50% / 0% |
| Compare both final levels directly | 100% / 100% | 100% / 100% | 100% / 100% |

The same-band test targets the specific cutoff of 4. Changing the mover rule's cutoff to 3 gives 80.83% accuracy on that set and 62.50% on the fixed-target set. Other cues, including movement direction in crossing cases, can still help. These results describe deterministic rules. No language model was evaluated.

## Reproduce

From `moonshotGPT/`, with Python 3.11 and NumPy, run the following commands.

```bash
python data/spatial_relations/above_below_situation_probe/counterexamples/build.py
python data/spatial_relations/above_below_situation_probe/counterexamples/check.py
```

The first command reuses the v1.3 renderer and validates the geometry. The second parses both trajectories from every rendered context, checks the keys, retests each rule with the answer candidates reversed, and uses the original spatial report's balanced aggregation. It excludes direct-label controls.

For model testing, use the two JSONL files separately. Send only one context and the two answer sentences to the scorer. Score each sentence by mean target-token log likelihood. Count ties as wrong. The existing `score_probes` function in the parent evaluator accepts these rows. Its command-line entry point still loads v1.3 by default. Keep the original six-category score separate.
