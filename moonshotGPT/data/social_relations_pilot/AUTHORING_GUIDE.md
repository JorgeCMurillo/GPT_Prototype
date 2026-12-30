# Authoring & Iteration Guide (`social_relations_pilot`)

Reference capturing the minimal-pair expectations, iterative workflow, technical invariants, and family status for `social_relations_v0_1`.

## 1. Iterative workflow

1. **Review skill orthogonality & operationalization first:** Before drafting items for a family, confirm its planned skills (typically 3 core skills + 1 `*_cue_dissociation` skill with 2 strict 2×2 grids) are disjoint and clearly operationalized against neighboring families.
2. **Operationalize each skill & sub-scenario before showing 2 examples + topic list:** For each skill, state what the skill and each sub-scenario measure (construct, manipulated factor, boundary against neighboring skills/families, excluded confounders), then present **2 tight minimal-pair examples per sub-scenario** (both `C1/C2` *and* `T1/T2` must be tight minimal pairs, with varied grammatical structure) plus the **planned 6–8 topics across all 7 settings** before expanding to full density (~8 core + 4–5 controls per sub-scenario).
3. **Compile, test, inspect & audit when each skill or family is finished:**
   - Run `python data/social_relations_pilot/generate.py` from `moonshotGPT`.
   - Run `python -m pytest -q data/social_relations_pilot/test_generate_and_report.py`.
   - Inspect `<family>/generated/manifest.json`: confirm `"predicate_leak_warnings": []`, balanced counts across all 7 `SETTINGS`, expected grids count, and equal `weight_share` across skills.
   - Check `C1`/`C2` `SequenceMatcher` similarity (`mean_sim >= 0.78`, target `0.80–0.85+`, zero `<0.55` pairs).
   - Once a family's 2×2 grids are drafted, run a read-only heuristic shortcut audit via `diagnostics.physical_heuristic_audit` and verify `0 / N` strict grids passed on both axes.
4. **Update `README.md`** as each skill/family completes.

## 2. Minimal-pair & relational constraints

- **Length & exact Notes:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`). Every `- **Notes:**` must start with `<wc1>w / <wc2>w; <wt1>w / <wt2>w.`.
- **Forbidden tokens:** Zero digits (`\d`), `"identical"`, `"alike"`, or cardinal directions (`north`, `south`, `east`, `west`).
- **Both-axes admissibility:** Every pair must be cleanly decidable on both `ewok_context_sensitivity` and `completion_choice`.
- **Minimal entities & self-contained scenes:** Keep core relational pairs to **2 entities only** (just the two people in the relation—no floating third parties like `"a client"` or `"someone"`). Reserve 3 entities strictly for `role_swap__variable_swap` binding controls or genuinely 3-role relations (e.g., parent–sitter–child). Every premise must connect explicitly to the named people.
- **Clean, varied wording:** No stacked/redundant adjectives; vary sentence openers and verbs; keep core items single-cue; reserve 2-cue conflicts for `*_cue_dissociation`.
- **Relational controls:** Include both **3-agent** and **2-agent directional** `role_swap__variable_swap` binding controls (`tier=binding_control`), `name_order` (swapping mutual pair order on symmetric relations), `role_converse` (swapping clause subject on asymmetric roles), plus `clause_order`, `tense=past`, `target_synonym`, `target_form=negated` (zero negation words in contexts), `irrelevant_change`, and selective `context_voice=passive`.
- **Two-agent directional variable swaps (`role_swap__variable_swap` with `agent_count=2`):**
  - Use selectively wherever the underlying relationship or its consequences are **genuinely asymmetric** (e.g., asymmetric channels/exposure in `familiarity`, unreciprocated regard/trust in `affiliation`, and as a standard core binding control for directional families `authority`, `instruction_and_guidance`, `caregiving`, and `exchange_and_obligation`).
  - Do **not** force directional flips on intrinsically **symmetric** sub-scenarios (such as mutual common ground in `familiarity` Skill 3 or symmetric team/rival relations in `goal_interdependence`); use `name_order` symmetry-invariance controls there instead.
  - Enforce **exact lowercased alphabetic word-bag equality** on **both** `C1`/`C2` and `T1`/`T2` (validated automatically by `generate.py`), avoid gendered pronouns that break word-bag equality, and avoid repeating the target sensory/outcome noun right next to one participant in `C1`/`C2`.
  - Pair every two-clause directional swap with a **matched `control=clause_order` twin** (`clause_order=reordered`, fixed targets) so `first_mention` and `last_mention` heuristics score `0%` on paired scenes; also counterbalance **affirmative vs. negative** target polarity across pairs within a sub-scenario to defeat positive-verb-subject copying.
- **Inference strength vs. judgment basis:** Record both `inference_strength` (`entailed`, `expected`, `directional`) and `judgment_basis` (`role_definition`, `explicit_rule`, `ordinary_expectation`).
- **Balanced settings & canonical names:** Spread core scenes across all 7 `catalog.SETTINGS` using canonical `catalog.AGENT_NAMES` (and `catalog.ROLE_NOUNS`).

## 3. Release files

See the [family index](README.md#families) for the source drafts and examples. The [release manifest](generated/manifest.json) records the current counts, scoring weights and source hashes.
