# First physical relations audit

**Review volume first.** This audit checks whether simple textual cues can
predict a target on held-out scenes. All results on this page use completion
choice. The [full report](report.md) also covers fixed-target context sensitivity.
These are exploratory findings on authored pairs. They do not identify any
language model's reasoning strategy.

## What to review

| Volume probe | Correct / decisive | Coverage of 138 judgments | Both directions correct / 69 pairs |
|---|---:|---:|---:|
| Nearest verb | 24 / 26 | 18.8% | 12 / 69 |
| Shallow tree | 30 / 32 | 23.2% | 15 / 69 |
| Logistic regression | 84 / 124 | 89.9% | 26 / 69 |

The nearest-verb rule compares the two labels that distinguish the targets.
It favors the label nearer to a verb. Ten of the 31 volume scenes contributed
decisive predictions. Requiring both the mention and verb to be in the same
sentence left these counts unchanged. The learned models trained across the
size category and held out whole scenes. The volume subset was identified
after inspecting results, so validate these patterns on fresh scenes before
drawing broader conclusions.

**Clay balls, S11e and S11f.** In the first context of each pair, Leo flattens
the brown ball and discards part of the tan one. In both word orders, brown
is two token positions from “flattens.” Tan is four positions from “discards”
in S11e and three from “flattens” in S11f. The rule picks brown in both and
correctly switches to tan in both swapped contexts. Reversing action order
alone leaves this cue intact.

A candidate follow-up would keep the targets fixed and use these contexts.

- Starting with identical clay balls, Leo flattens the whole brown ball and trims the tan ball, discarding the trimmings.
- Starting with identical clay balls, Leo flattens the whole tan ball and trims the brown ball, discarding the trimmings.

This proposed wording deliberately puts the reduced ball closer to a verb.
With the same parser and S11e targets the rule fails in both directions.
The word “whole” introduces another potential cue. Review this draft and
balance the descriptions before adding any items. The benchmark pairs remain
unchanged.

**Tiles, S07g and S07j.** Both contexts describe sanding one tile thinner and
another narrower. Reversing the order of those actions flips the nearest-verb
rule from right twice to wrong twice. Keep this contrast as a control.

**Box walls, S12a, S12c and S12o.** The rule succeeds twice on each of S12a
and S12o and fails twice on S12c. In S12a and S12c the only token tagged as a
verb is “share,” so proximity can act like
mention order. These three variants belong to one scene.

## Across the full categories

| Held-out logistic regression | Correct / decisive | Coverage | Accuracy on decisions | Half credit for ties |
|---|---:|---:|---:|---:|
| Fit | 133 / 246 | 85.4% | 54.1% | 53.5% |
| Size | 163 / 282 | 88.1% | 57.8% | 56.9% |
| Support and coupling | 173 / 324 | 69.2% | 53.4% | 52.4% |

The exact entity-order rule solved 5/10 eligible fit pairs, 23/36 size pairs
and 15/30 support and coupling pairs in both directions. Within size the
scene average was 62.5% with a descriptive interval of 45.1% to 78.8%.
The matched numeric controls in fit remain balanced. The smaller number
predicts success on 4/8 dimension-change pairs and on both rotation pairs.

## Topic and wording checks

The provisional kitchen and tableware tag covers 27 scenes. The tray examples
span gravity support and attachment. In a tilt test, a tray can carry an object
by supporting it or by holding it with a clamp. Reusing a topic across different
mechanisms can provide a useful contrast. Review shared nouns and actions (`overlap.csv`)
before deciding whether to broaden an overrepresented topic.

Support and coupling had the highest distinct context bigram ratio (86.7%) and
the lowest distinct context POS trigram ratio (35.1%). Its targets averaged
5.9 tokens compared with 9.6 for size. Length and the intended use of short
contrasts complicate comparisons. Compare future releases under fixed sampling
and length conditions before setting diversity thresholds.

[Inspect size pairs](review_size.md) · Per-judgment results (`pairs.csv`) ·
[Methods](../../../../data/physical_relations_pilot/benchmark_audit/README.md)
