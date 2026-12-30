# Authoring agent properties

Use this guide to design matched pairs and check whether the wording gives away the answer.

## 1. Draft and review a family

1. Define each skill, the evidence it requires and how it differs from neighboring skills. Agree on the boundaries before drafting.
2. Review two examples per sub-scenario before expanding the family. Check for everyday wording and a single change between the contexts.
3. Compile and test the family from `moonshotGPT/`.
   - Run `python data/agent_properties_pilot/generate.py`.
   - Run `python -m pytest -q data/agent_properties_pilot/test_generate_and_report.py`.
   - Inspect `<family>/generated/manifest.json`: confirm `"predicate_leak_warnings": []`, equal `weight_share` across skills, expected `grids` count, and balanced counts across all 7 settings.
   - Check `C1`/`C2` `SequenceMatcher` similarity (`mean_sim >= 0.78`, aim for `0.80–0.85+`, zero `<0.55` pairs).
   - Scan top context/target verbs, redundant/stacked context adjectives, and target comparatives/repeated frames (e.g., `would rather`, `prefers`, `feels`).
   - Run a **read-only heuristic shortcut audit** using `diagnostics.physical_heuristic_audit` (`learned_cues`, fixed rules, `generic_logistic`, `full_logistic`, `generic_tree`, `full_tree`) without writing scratch scripts into the repo; verify **`0 / N` strict grids passed** on both `completion_choice` and `context_sensitivity`.
4. **Update `README.md`** with the completed family's counts and grid count.

## 2. Minimal-pair & linguistic expectations

- **Simple, everyday scenes:** Default to 1 focal agent + 1 object/event/setting (`simple_baseline`). Do not add extra agents or unnecessary plot complexity. Reserve 2-entity / 2-option swaps strictly for `binding_control` (`role_swap__variable_swap`) and `mention_order` 2×2 grids.
- **Tight `C1`/`C2` minimal pairs:** Keep `C1` and `C2` nearly identical outside the causal contrast (`SequenceMatcher` `mean_sim >= 0.78`, target `0.80–0.85+`, avoid `<0.55` pairs).
- **Both-axes admissibility:** Every item in the main benchmark must be naturally decidable by human readers on both `ewok_context_sensitivity` and `completion_choice` (no awkward negated foils with lopsided base rates). Use crisp periods instead of commas where clause scope could blur (e.g., relief items).
- **Clean, varied wording:**
  - Trim **redundant / stacked adjectives** (e.g., avoid `icy cold`, `sore and swollen`, `raw scratchy`, `calm quiet`, `deep thick`) and unnecessary decorative adjectives.
  - **Vary sentence framing:** Do not repeatedly front the location; mix beginning, middle, and end.
  - **Diversify verbs & predicates:** Do not overuse single terms (`prefers`, `feels`, `wants`, `would rather`, `thinks`, `has no idea`, `soft`, etc.). Avoid `fond of` in `needs_and_preferences`.
  - **Prefer common, natural phrasing** (e.g., `big crowds` instead of `lively crowds`) and make comparative contrasts explicit where needed.
  - **Broad, non-cliché facet coverage:** Cover distinct channels/mechanisms within each sub-scenario (e.g., multiple body parts and sensory/motor channels rather than legs only; balance person-side vs. item-side blockers; keep precipitation separate from solar glare).
- **Balanced settings & canonical agents:** Balance core scenes evenly across all 7 `catalog.SETTINGS` (`household`, `workplace`, `school_study`, `outdoor_nature`, `street_transit`, `shop_cafe`, `sport_recreation`), using only canonical names from `catalog.AGENT_NAMES` (and `catalog.ROLE_NOUNS`).

## 3. Hard technical & control invariants

Enforced by `generate.py`, `controls.py`, and `catalog.py`:

- **Length & exact Notes:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`). Every pair's `- **Notes:**` must begin with exact `<wc1>w / <wc2>w; <wt1>w / <wt2>w.` matching `len(s.split())`.
- **Forbidden tokens:** Zero digits (`\d`), zero `"identical"`, `"alike"`, or cardinal directions (`north`, `south`, `east`, `west`).
- **Sub-scenario docs:** Every `### Sub-scenario` requires all 5 lines: `*Plain goal:*`, `*Explicit conditions:*`, `*Required background:*`, `*Strongest alternative:*`, `*Expected invariant:*`.
- **Predicate leaks:** Zero banned `likes ↔ fond of` substitutions on `needs_and_preferences` and zero reverse intention leaks.
- **Passive-voice scope:** Restrict `context_voice=passive` to event/action clauses that passivize naturally (`perception`, `knowledge_and_belief`, `capability_and_constraints`, `goal_directed_action`). **Disallowed** on `STATIVE_FAMILIES` (`needs_and_preferences`, `emotion_and_appraisal`), which use `clause_order` / `context_framing` / `mention_order` instead.
- **Strict 2×2 cue-dissociation grids (`controls.py`):**
  - `(Target1, Target2)` must stay identical across all 4 cells.
  - `mention_order` grids: targets differ by **1 label token** appearing **once** in each context; exact lowercased alphabetic word-multiset equality between `correct_first` and `correct_second` cells. Ensure **symmetric `VERB`/`POS` tags** (verify with spaCy `en_core_web_sm`) around the two distinguishing labels so `nearest_verb` ties (`0/8`).
  - `clause_order` grids: exact lowercased alphabetic word-multiset equality between `base_order` and `reordered` cells with differing surface text.
  - `row_factor` must match `cue_alignment` (`aligned` / `conflicting`).
  - Only `grid=...` core cells may set `matched=<other_row_core_id>`; non-grid core pairs must NOT set `matched=...`.
- **Matched controls:**
  - `role_swap__variable_swap`: exact lowercased alphabetic word-bag equality between `C1` and `C2` (avoid mixed-gender `his`/`her` swaps).
  - `tense=past`: must update **both** contexts and targets relative to the parent.
  - `target_form=negated`: zero `catalog.NEGATION_WORDS` in `Context1` or `Context2`.
- **Valid `catalog.py` enums:** Keep `queried_property` in `QUERIED_PROPERTIES` and `antecedent_type` in `ANTECEDENT_TYPES`.

## 4. Release coverage

The [family table](README.md#families) links to the six authored families and their examples. See the [manifest](generated/manifest.json) for skill counts, scoring weights and checks. Independent human validation and model evaluation are pending for this release.
