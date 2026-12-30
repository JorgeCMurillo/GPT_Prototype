# Can a solver pass while ignoring a necessary fact?

Three-agent pilot · Social Interactions v0.1 · 28 December 2026

[Current drink-order draft](cider.csv) · [24 earlier pilot items](refined/candidates.csv) · [Blind judgments](tables/review.csv) · [Design critique](design_notes.md) · [Worked drink-order example and mathematical checks](math.md) · [Original model results](tables/models.csv)

**Start by asking which fact a correct answer is supposed to depend on. Then try changing just that fact.** The nine cue grids already test whether a distracting cue interferes with a judgment. In some grids a necessary fact never varies, so a perfect response leaves open whether the solver used it.

## A problem a vote on the key would miss

The original filing example says Nora grouped folders by letter before Kate filed them. That sounds helpful. If Kate files by date, the same action might create work. Both blind readers chose the intended answers and both pointed out the missing filing rule.

There is also a mechanical clue. Count whitespace-separated words in the original grids.

| Grid | Context supporting the first target | Context supporting the second target | Comparisons with this pattern |
| --- | ---: | ---: | ---: |
| HH10, filing | 13 | 14 | 4/4 |
| TI10, warning versus threat | 17 | 18 | 4/4 |
| TI12, shed | 18 | 19 | 4/4 |

In the other six grids the counts tie. Within each of these three, length perfectly separates the answers. The only grid where Llama got all eight completion choices right was TI10. It also admits the rule “wind means warning.” These are alternative explanations worth testing. The saved scores cannot establish that Llama used either. A first follow-up for TI10 would replace weather with a third party intending harm, while equalizing length and keeping the speaker's tone varied.

## Three views of the same evidence

Each agent began with a fresh conversation and its own packet. The two blind tasks used independently shuffled displays. The design reviewer saw the text and keys. None saw the model scores during review.

| Reviewer | What they saw | What they did |
| --- | --- | --- |
| [Reader](inputs/reader.csv) | One context and two possible conclusions | Chose a conclusion or could abstain, then flagged assumptions and wording. |
| [Comparison reviewer](inputs/comparison.csv) | One conclusion and two possible contexts | Chose the better supporting context and checked whether it justified the conclusion on its own. |
| [Design reviewer](inputs/design.csv) | All 36 items across nine grids with answer keys | Looked for a grid-specific rule that could ignore part of the claim and proposed a case that would break it. |

For the initial sample I selected one aligned and one conflicting item per grid, in opposite clause orders. The first two reviewers judged the same 18 keyed context–target links from opposite directions. Both matched 18/18 keys. The reader flagged 10 and the comparison reviewer flagged 9. They both identified concerns in HH09, HH10, RR08, TI11 and TI12. The [joined records](tables/review.csv) include each reason. The design reviewer found a short text rule for every grid. I [tested each rule](tables/rules.csv) against all eight completion decisions in its own grid. Each got 8/8. These rules were developed with the keys visible, with a different rule per grid. Some use genuinely relevant evidence. This checks what the design can distinguish, with no claim of generalization.

**Use the agents to find counterexamples.** They share a model family, they answered different questions, and starting a fresh conversation does not create independent human evidence. The initial sample included 12 first-target links and six second-target links. Display positions were randomized and uneven. Run a separately counterbalanced human study before estimating agreement. Present one variant per scene to each reader and include an “unclear” option.

## Current drink-order proposal

> Maya ordered a **cold** drink. After agreeing to bring one, Leo delivered iced cider.

Leo got Maya's drink order right.

> Maya ordered a **hot** drink. After agreeing to bring one, Leo delivered iced cider.

Leo got Maya's drink order wrong.

The [single draft item](cider.csv) varies only Maya's request. The review counts and shortcut tests below describe the earlier pilot.

## Earlier pilot results

The [candidate file](refined/candidates.csv) contains three scenes, eight items per scene and two contexts per item. Each scene has two reference values, two observed outcomes, two distracting cues and two clause orders. That produces 16 contexts per scene, with repeated measures. Keep each scene together for scoring weight, splits and uncertainty. These drafts follow the paired format and word limits. They have local IDs and do not constitute a compiled release.

| Scene | Revision and result | Recommendation |
| --- | --- | --- |
| RR07, drink order | Cross cold and hot requests with iced and steaming cider. Earlier agreement or refusal and sentence order vary independently. The “iced means right” rule falls from 8/8 to 8/16. | Retain only the request change for the current draft. |
| HH10, filing | State whether Kate needs name or date order. Describe both the initial and final sort. Length and unordered word counts each top out at 8/16. | Pilot for matching the required and resulting order. The initial order is always opposite the final order. Add unchanged cases with a neutral outcome before claiming sensitivity to changes in work. |
| TI12, access | State what Sam needs and what Kate actually says. Vary which place is threatened and which closes either way. | Hold for revision. Both stories contain a threat. The question now concerns access to the needed place. Keep this separate from coercion versus a bare request. |

**Why two rounds helped.** In the [first draft](followup/proposals.csv), a rule using “hot” anywhere still got 12/16. Changing the delivery word to “steaming” reduced that rule to 8/16. A word-counting approach that can combine several words can still separate all 16 cider answers.

Both readers flagged an initial shed revision where Sam might never hear the condition. The next draft used direct speech. Both still flagged all four sampled judgments per task about an unconditional closure. Closing a shop could happen after Sam needs it. A subsequent pilot could say “Sam needs the shed tomorrow. Sam worries. Kate tells Sam, ‘Sweep or lose shed access tomorrow. No shop access tomorrow.’” Swap the locations inside the quote. Ask what Kate says about tomorrow's access under refusal versus either choice. This last suggestion is untested.

The same two readers revisited the designs without seeing the keys. Each judged ten links in the first revision, including four filing links, then 16 judgments on the revised drink and access items. The last round sampled complementary judgments on the two axes. Both readers matched every sampled key. They flagged no final cider examples or sampled filing revisions. Repeated exposure limits these checks. The separate [design notes](design_notes.md) cover all nine original grids.

## How to repeat the procedure

1. Write down the capability, necessary facts, permitted assumptions and what should change the answer. Record which edits should preserve it. Use the [authoring sheet](../template.md).
2. Split the review by exposure. Send each reviewer only their packet. Keep the answer key, model results and other reviews separate. Collect the choice and strongest alternative reading independently. Freeze these judgments before discussing changes.
3. Adjudicate the substance of flags. Test each proposed shortcut on the original and revised text. Preserve the original challenge when a change would alter the capability. Keep a new topic out of the editing loop for confirmation.
4. Publish per-condition choices, the matched reversals and both score axes. Report the exact text version and the number of distinct scenes. Apply [the checks](math.md) as diagnostics alongside historical weighting.

No benchmark data or scoring code changed. The model analysis uses existing December 25 scores on the original 481 items. The proposed texts have no new model scores or human evaluations.

### Reproduction

Run these commands from this folder using Python 3.10 or later with the local checkout. Choose a fresh output directory. The first three commands recreate the displays and local keys. The last command reads the recorded votes and reruns the text checks. It does not rerun reviewers. The [model summary](tables/models.csv), [per-item results](tables/items.csv) and [grid results](tables/grids.csv) are archived here. Recomputing these three tables also requires the original scores under `moonshotGPT/runs/research/llama31_8b_qwen25_7b_20261225_2315/{llama,qwen}/scores/social_interactions.csv`. The script skips those three tables when the local run is unavailable.

```bash
python3 -B packets.py replay/inputs
python3 -B proposals.py replay/followup
python3 -B refined.py replay/refined
python3 -B analyze.py replay/tables
```

[Packet generator](packets.py) · [First revisions](proposals.py) · [Design checks](refined.py) · [Score and review analysis](analyze.py)
