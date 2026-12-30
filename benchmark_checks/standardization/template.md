# Review one capability before expanding it

Use the [agreed terminology](README.md#agreed-terminology). Copy the first section once per capability and repeat the experimental design and item tables as needed. Preserve historical scoring columns separately. When adapting a former subscenario, record the content facet it covers, the experimental condition it specifies or the test design it describes.

## Authoring sheet

| Prompt | Author response |
| --- | --- |
| Domain, optional subdomain, family | … |
| Capability in one sentence | Given ___, the model should be able to ___. |
| Content facet, if applicable | This example covers the following subtype of the capability ___. |
| Rule and boundary | Under ___, changing ___ should change ___ because ___. This stops applying when ___. |
| Neighboring claim | The closest other capability is ___. Their answers diverge in this scene ___. |
| Explicit conditions and background | The reader is told ___. The reader must supply ___. |
| Operation, direction and query | The reader must ___. The missing fact is ___. |
| Strength and basis | Entailed, expected, directional only or intentionally undetermined. Justify by an explicit rule, definition, calculation or everyday assumption. |
| Strongest alternative | A reader could also interpret this as ___. A shortcut is ___. It fails on ___. |
| Matched control, if applicable | Change ___ in parent item ___ to test whether ___. |
| Expected invariant | Changing ___ should preserve ___. For a role exchange, state exactly which referent or proposition should change. |
| Prerequisite | Remove the focal inference by supplying ___. Keep ___ constant. |
| Transfer | Hold out these topics, templates or structures ___. Define the unit of resampling ___. |

**Before expansion**, show two distinct complete items per proposed design, with a short plan for remaining topics. A paraphrase of the first item belongs with that item. Aim for broad coverage where natural. Vary the topic independently of the intended answer. Identify any condition that would need an extra inference.

| Experimental design | Scene | Factor varied | Held fixed | Expected response | Linked items | Included in which score? |
| --- | --- | --- | --- | --- | --- | --- |
| … | … | … | … | Flip, preserve, exchange referents or unclear | … | … |

| Item ID | Experimental condition | C1 | C2 | T1 | T2 | Keys for C1 and C2 | Parent ID for matched control |
| --- | --- | --- | --- | --- | --- | --- | --- |
| … | … | … | … | … | … | … | … |

## Worked example from Requests and Responses

**Does changing what Maya ordered change whether Leo got it right?** Temperature is the only requirement. Leo agrees to bring the drink and delivers iced cider in both stories.

| Story | Correct answer |
| --- | --- |
| Maya ordered a **cold** drink. After agreeing to bring one, Leo delivered iced cider. | Leo got Maya's drink order right. |
| Maya ordered a **hot** drink. After agreeing to bring one, Leo delivered iced cider. | Leo got Maya's drink order wrong. |

Present both answer choices for each story. The [draft item](pilot/cider.csv) changes one word. A model that ignores the request sees the same evidence twice. This item checks sensitivity to the request while the delivery stays fixed.

## Audit before release

1. **Structure.** Validate unique IDs within version and domain, label mappings, nonempty texts, complete links and grids, normalized weights and invariant scene totals. Check the expected answer against a programmatic rule when possible. Keep restrictions on digits, word counts and vocabulary specific to the domain.
2. **Meaning.** Have independent readers judge blinded, counterbalanced items. Use separate presentations for the two scoring axes. Allow “both plausible”, “neither” and “unclear”. Ask for a competing interpretation and the missing condition. Keep author, agent, editorial and human decisions distinct.
3. **Review decisions.** Record the number of independent judgments, agreement with the proposed key by direction, reader agreement and the unclear rate. Set the decision rule before looking at model scores. One possible pilot rule is to obtain three independent votes per judgment and send any disagreement or uncertainty to adjudication. Report the original votes and retest revised items on fresh readers. A plausible shift alone belongs in a directional diagnostic if neither target wins reliably in context.
4. **Shortcuts.** Test order, lexical overlap, negation, length, answer priors, topic, templates and a domain-specific rule. Include a simple positive control. Group related scenes for train/test folds. Show correct, incorrect, tied and unavailable decisions by condition, plus exact grid passes, inverse performance and coverage. Recheck on untouched scenes after revising.
5. **Scoring.** Save all four target likelihoods. For completion choice compare T1 with T2 in each context. For context sensitivity compare C1 with C2 for each target. Apply the stored key and count ties as failures. Show each axis, both-correct rates, same-answer frequency, aligned and conflicting results, paired control outcomes and strict grid success. A matched reverse item changes the question. Rescoring a forward item on the other axis does not make it a reverse item.
6. **Release.** Freeze source and evaluation hashes, transformation versions, texts, keys, weights, linked groups, review decisions, exclusions, scoring reduction, tokenizer, prompt and precision. Recheck reviews if text or key changes. Audit the exact default and any reduced selection separately.

| Blind ID | Better target for C1 | Better target for C2 | Better context for T1 | Better context for T2 | Alternative reading | Reviewer and text version |
| --- | --- | --- | --- | --- | --- | --- |
| … | … | … | … | … | … | … |

Keep the answer key and any explanation on the author side. Use the table above to combine independent responses after undoing randomization. Store the blind sheet and answer key separately.
