# Three mathematical checks for paired benchmarks

[Back to the pilot](README.md) · [Per-item scores](tables/items.csv) · [Grid comparisons](tables/grids.csv) · [Feature checks](tables/ceilings.csv)

## 1. Which facts must the solver use?

**Did Leo bring Maya the drink she ordered?** In this example, temperature is the only thing Maya specified. The two answer choices are “Leo got Maya's drink order right.” and “Leo got Maya's drink order wrong.”

### Change just what Maya asked for

> Maya ordered a **cold** drink. After agreeing to bring one, Leo delivered iced cider.

**Right.** Maya wanted a cold drink and iced cider is cold.

> Maya ordered a **hot** drink. After agreeing to bring one, Leo delivered iced cider.

**Wrong.** Leo brought the same drink. Only Maya's request changed.

In the original benchmark, Maya always ordered a cold drink. A model could get every answer right by following one rule, “If I see iced cider, say Leo got it right.” The second story is a proposed addition that exposes the weakness of that rule.

### What this one-word change tests

Cover up “cold” and “hot” in the two stories. Everything left is identical. A fixed rule using only those remaining words must choose the same answer twice. With opposite correct answers, it gets exactly one of the two right.

The [draft item](cider.csv) tests whether the model responds to the requested temperature when Leo brings iced cider. A model could answer both correctly just by treating “cold” as right and “hot” as wrong. We therefore keep the claim specific to this delivery.

### What counts as an intervention?

Changing “cold” to “hot” is a controlled change to the model's input. We hold the delivery fixed to ask whether the answer tracks the request. In the world described by the story, Leo could respond to a different order by bringing a different drink. The paired texts alone cannot tell us what he would do.

A [causal intervention](https://pmc.ncbi.nlm.nih.gov/articles/PMC2836213/) sets a variable in a causal model and lets downstream variables respond according to that model. Record what changed separately from what should happen to the answer. For example, a red ball rests on a table. Remove the table while keeping the ball out of contact with any other support. The answer to “Is the ball supported?” changes. The answer to “Is the ball red?” stays the same. This second judgment tests invariance.

## 2. How much could an unintended feature explain?

In the original filing example, the model chooses between “Nora lightened Kate’s workload” and “Nora added to Kate’s workload.”

> Nora grouped the folders by letter before Kate filed them. Nora smiled warmly.

The intended answer is that Nora lightened the workload. This story has 13 words.

> Nora scrambled the folders out of order before Kate filed them. Nora frowned coldly.

The intended answer is that Nora added to the workload. This story has 14 words. That one-word difference predicts the answer across all the original filing examples in this comparison, even when Nora's expression changes.

Take any feature $f$, such as the number of words in one context. Within a fixed grid, let $W_{v,k}$ be the sum of observation weights where $f=v$ and the correct semantic answer is $k$. The highest in-sample accuracy any deterministic classifier using only that feature could reach is

$$A^*(f)=\frac{\sum_v \max_k W_{v,k}}{\sum_{v,k} W_{v,k}}.$$

For each value $v$, a rule can only choose one answer. Choosing the heavier class attains that maximum. This is a property of the observed data with access to the keys. It is an upper bound on this sample, with no prediction about performance on new stories. A unique feature value per observation makes the bound trivially 100%. Test simple features chosen for a reason.

The [tables](tables/ceilings.csv) use equal cell weights and either a whitespace word count or the sorted multiset of lowercase alphabetic words. The earlier, larger cider pilot blocked both of the specific single-word rules tested. Its full multiset bound remained 100%. These figures describe the archived pilot. The revised filing and access grids reduce the multiset bound to 50%. A 50% result for one feature leaves other features open.

As a complementary model check, compare responses across matched edges of the design. On each original grid, pair decisions where the key reverses but the competing cue and order stay the same. Count a success only if **both** decisions are right. Then check whether varying the competing cue alone or the order alone preserves the response. A constant answer has perfect invariance and zero correct reversals.

| Llama 3.1 8B Instruct | Correct choices | Correct reversals | Same choice after cue change | Same choice after order change |
| --- | ---: | ---: | ---: | ---: |
| HH09, volume | 4/8 | 0/4 | 0/4 | 4/4 |
| RR07, cider | 4/8 | 0/4 | 4/4 | 4/4 |
| TI10, warning | 8/8 | 4/4 | 4/4 | 4/4 |

These are comparisons within each original scene. The cue's direction is reconstructed from the key and the alignment label. Each comparison assumes that label accurately describes the intended cue. Clause order can affect more than word position. The [grid table](tables/grids.csv) also reports ties and the aligned and conflicting results.

## 3. What do the four existing likelihoods tell us?

Return to the two stories where Leo brings iced cider. We can ask two different questions.

- Given “Maya ordered a hot drink. After agreeing to bring one, Leo delivered iced cider,” does the model prefer “Leo got Maya's drink order right” or “Leo got Maya's drink order wrong”? This compares conclusions.
- Given “Leo got Maya's drink order wrong,” does the model prefer the story where Maya ordered a cold drink or the one where she ordered a hot drink? Both end with iced cider. This compares stories.

The cider comparison illustrates the calculation. The results below use the original benchmark, before adding the hot request.

Reorder targets so that context 1 supports target 1 and context 2 supports target 2. Here $s_{ij}$ is the mean target-token log likelihood of target $j$ given context $i$. Define

$$\Delta=\tfrac12[(s_{11}-s_{12})+(s_{22}-s_{21})],$$
$$B_T=\tfrac12[(s_{11}-s_{12})-(s_{22}-s_{21})],\qquad
B_C=\tfrac12[(s_{11}-s_{21})-(s_{22}-s_{12})].$$

$\Delta$ is half the advantage of the keyed diagonal over the other diagonal. $B_T$ is the average preference for target 1 over target 2 across the contexts. $B_C$ is the analogous preference for context 1. These offsets are descriptions of scores. They do not identify a psychological mechanism.

The two signed completion margins equal $\Delta+B_T$ and $\Delta-B_T$. The two context margins equal $\Delta+B_C$ and $\Delta-B_C$. With ties failing, this yields exact criteria.

| Question | Criterion |
| --- | --- |
| Does the keyed pairing win in total? | $\Delta>0$ |
| Are both completion choices right? | $\Delta>\lvert B_T\rvert$ |
| Are both context choices right? | $\Delta>\lvert B_C\rvert$ |
| Are all four judgments right? | $\Delta>\max(\lvert B_T\rvert,\lvert B_C\rvert)$ |

Adding an arbitrary constant to any whole row or column leaves $\Delta$ unchanged. A positive value can be tiny or driven by one strong judgment. Report it alongside strict success. The four tests come from the same matrix and are dependent.

| Original 481 items, historical weights | Positive $\Delta$ | Both completions | Both contexts | All four |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.1 8B Instruct | 79.95% | 23.03% | 47.15% | 18.44% |
| Qwen2.5 7B base | 76.43% | 19.05% | 40.15% | 12.98% |

The [analysis](analyze.py) verifies the original data hash, matches the four texts and two keys to each saved record, checks that the saved weights sum to one, and recovers the original choice and context results item by item. It checks the strict inequalities against direct decisions for both models. The [summary](tables/models.csv) also includes individual decision accuracy. These figures describe the saved run only. Use fresh topics and grouped comparisons for generalization claims.
