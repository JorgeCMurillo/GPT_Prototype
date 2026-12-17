# Physical Interactions — `thermal_interactions` (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **151 pairs** across **1 family**, **5 skills**, **17 sub-scenarios**, and **74 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `thermal_interactions` | `heat_flow_and_equilibrium` | 3 | 15 | 36 (15 + 21) | 20.00% |
| `thermal_interactions` | `heat_transfer_modes_and_barriers` | 4 | 17 | 30 (17 + 13) | 20.00% |
| `thermal_interactions` | `phase_changes_and_rubbing_heat` | 4 | 17 | 30 (17 + 13) | 20.00% |
| `thermal_interactions` | `thermal_rates_and_capacity` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `thermal_interactions` | `thermal_dissociation` | 3 | 12 | 29 (12 + 17) | 20.00% |

## Family: `thermal_interactions` (74 scenes, 151 pairs)

### TH01a (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A lukewarm glass jar rests in a basin of hot water.

**Context2:** A lukewarm glass jar rests in a basin of cold water.

**Target1:** The jar warms up.

**Target2:** The jar cools down.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word environment temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 water medium.

### TH01b (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.

**Context2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.

**Target1:** The cider in the jug turns colder.

**Target2:** The cider in the jug turns hotter.

Review: 15w / 15w; 7w / 7w. Two-sentence direct scene testing cooling in a cold room vs. warming in a hot room; paired with explicit heat-flow wording in `TH01h`.

### TH01c (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Fresh from the counter, a lukewarm milk bottle stands in an icy bath.

**Context2:** Fresh from the counter, a lukewarm milk bottle stands in a hot bath.

**Target1:** The milk inside grows colder.

**Target2:** The milk inside grows warmer.

Review: 13w / 13w; 5w / 5w. Non-human kitchen scene with fronted modifier opener and strictly 1 object + 1 bath medium; parent for past-tense `TH01j`.

### TH01d (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `bowl_attic_vs_garage` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A lukewarm stoneware bowl rests on a shelf in a hot attic.

**Context2:** A lukewarm stoneware bowl rests on a shelf in a cold garage.

**Target1:** The stoneware bowl heats up.

**Target2:** The stoneware bowl chills down.

Review: 12w / 12w; 5w / 5w. Everyday household scene with strictly 1 object + 1 surrounding air space and varied target verbs (`heats up` / `chills down`).

### TH01e (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** The lukewarm green can sits on hot stone while the lukewarm yellow can sits on cold stone.

**Context2:** The lukewarm yellow can sits on hot stone while the lukewarm green can sits on cold stone.

**Target1:** The green can warms up.

**Target2:** The yellow can warms up.

Review: 17w / 17w; 5w / 5w. Exact word-bag `while`-clause swap in both contexts and targets isolating surface-to-can role binding.

### TH01f (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | medium=`solid` | matched=`TH01e` | parent=`TH01e`)

**Context1:** The lukewarm yellow can sits on cold stone while the lukewarm green can sits on hot stone.

**Context2:** The lukewarm green can sits on cold stone while the lukewarm yellow can sits on hot stone.

**Target1:** The green can warms up.

**Target2:** The yellow can warms up.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `TH01e`, preserving every word while naming the queried hot-stone can second.

### TH01g (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH01a` | parent=`TH01a`)

**Context1:** A tepid glass jar sits in a pan of steaming water.

**Context2:** A tepid glass jar sits in a pan of icy water.

**Target1:** The jar warms up.

**Target2:** The jar cools down.

Review: 11w / 11w; 4w / 4w. Matched context-wording synonym twin of `TH01a` (`lukewarm ... rests ... basin ... hot/cold` ↔ `tepid ... sits ... pan ... steaming/icy`), holding targets fixed.

### TH01h (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH01b` | parent=`TH01b`)

**Context1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.

**Context2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.

**Target1:** Heat flows from the jug into the air.

**Target2:** Heat flows from the air into the jug.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `TH01b`, pairing everyday cooling/warming phrasing with explicit heat-flow direction phrasing.

### TH01i (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH01a` | parent=`TH01a`)

**Context1:** A lukewarm glass jar rests in a basin of hot water.

**Context2:** A lukewarm glass jar rests in a basin of cold water.

**Target1:** The jar does not cool down.

**Target2:** The jar does not warm up.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH01a`, holding contexts fixed with zero negation in the contexts.

### TH01j (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH01c` | parent=`TH01c`)

**Context1:** Fresh from the counter, a lukewarm milk bottle stood in an icy bath.

**Context2:** Fresh from the counter, a lukewarm milk bottle stood in a hot bath.

**Target1:** The milk inside grew colder.

**Target2:** The milk inside grew warmer.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TH01c`.

### TH02a (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline` | target_clause_order=`original` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`spoon` | column_factor=`spoon`)

**Context1:** Eli dips a hot porcelain spoon into a bowl of cold cream.

**Context2:** Eli dips a cold porcelain spoon into a bowl of hot cream.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w. 7w / 7w. Solid-in-liquid two-body lexical baseline with exact temperature swap; active-voice parent for `TH02f` and `TH02h`.

### TH02b (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `tea_poured_into_milk` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`liquid`)

**Context1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.

**Context2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.

**Target1:** The tea loses warmth as the milk gains warmth.

**Target2:** The tea gains warmth as the milk loses warmth.

Review: 12w / 12w; 9w / 9w. Liquid-liquid mixing scene with fronted modifier opener testing mutual shift toward equilibrium.

### TH02c (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`solid`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The potato cools down and the plate warms up.

**Target2:** The potato warms up and the plate cools down.

Review: 12w / 12w; 9w / 9w. Solid-on-solid everyday kitchen contact scene; parent for negated-target `TH02i`.

### TH02d (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `palm_pressed_on_tile` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`solid`)

**Context1:** A warm palm presses firmly against a cold clay tile.

**Context2:** A cold palm presses firmly against a warm clay tile.

**Target1:** The palm turns cooler while the tile turns warmer.

**Target2:** The palm turns warmer while the tile turns cooler.

Review: 10w / 10w; 9w / 9w. Direct skin-object thermal exchange with matched material across contexts and no conductivity contrast.

### TH02e (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `bricks_pressed_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.

**Context2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.

**Target1:** The black brick gains warmth.

**Target2:** The white brick gains warmth.

Review: 16w / 16w; 5w / 5w. Two-sentence exact word-bag swap querying the second-mentioned cold brick that gains warmth from contact.

### TH02f (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | target_clause_order=`original` | medium=`liquid` | matched=`TH02a` | parent=`TH02a`)

**Context1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.

**Context2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH02a`, holding targets fixed.

### TH02g (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `bricks_pressed_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`TH02e` | parent=`TH02e`)

**Context1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.

**Context2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.

**Target1:** The white brick loses warmth.

**Target2:** The black brick loses warmth.

Review: 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `TH02e`, querying the hot brick that loses warmth on identical contexts.

### TH02h (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | target_clause_order=`original` | medium=`liquid` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.

**Context2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH02a` (`dips ... hot ... bowl ... cold` ↔ `lowers ... heated ... dish ... chilled`), holding targets fixed.

### TH02i (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH02c` | parent=`TH02c`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The potato does not gain warmth from the plate.

**Target2:** The potato does not lose warmth to the plate.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `TH02c`, holding contexts fixed with zero negation in the contexts.

### TH02j (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`spoon` | column_factor=`cream` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Eli dips a hot porcelain spoon into a bowl of cold cream.

**Context2:** Eli dips a cold porcelain spoon into a bowl of hot cream.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. 7w / 7w. Matched to `TH02a`. The cream comes first in both outcomes.

### TH02k (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `tea_poured_into_milk` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02b` | parent=`TH02b`)

**Context1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.

**Context2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.

**Target1:** The milk gains warmth as the tea loses warmth.

**Target2:** The milk loses warmth as the tea gains warmth.

Review: 12w / 12w. 9w / 9w. Matched to `TH02b`. The milk comes first in both outcomes.

### TH02l (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`solid` | matched=`TH02c` | parent=`TH02c`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The plate warms up and the potato cools down.

**Target2:** The plate cools down and the potato warms up.

Review: 12w / 12w. 9w / 9w. Matched to `TH02c`. The plate comes first in both outcomes.

### TH02m (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `palm_pressed_on_tile` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`solid` | matched=`TH02d` | parent=`TH02d`)

**Context1:** A warm palm presses firmly against a cold clay tile.

**Context2:** A cold palm presses firmly against a warm clay tile.

**Target1:** The tile turns warmer while the palm turns cooler.

**Target2:** The tile turns cooler while the palm turns warmer.

Review: 10w / 10w. 9w / 9w. Matched to `TH02d`. The tile comes first in both outcomes.

### TH02n (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02f` | parent=`TH02f`)

**Context1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.

**Context2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 14w / 14w. 7w / 7w. Matched to `TH02f`. The cream comes first with the passive context unchanged.

### TH02o (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02h` | parent=`TH02h`)

**Context1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.

**Context2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. Matched to `TH02h`. The cream comes first with the alternate wording unchanged.

### TH02p (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`context_order` | target_clause_order=`original` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`cream` | column_factor=`spoon` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.

**Context2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

### TH02q (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`cream` | column_factor=`cream` | matched=`TH02p` | parent=`TH02p`)

**Context1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.

**Context2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

### TH03a (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:8/8 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.

**Context2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.

**Target1:** The kitchen air is cooler than the soup.

**Target2:** The kitchen air is warmer than the soup.

Review: 13w / 13w; 8w / 8w. Single-object reverse diagnostic with zero room-temperature cues in context; paired with explicit heat-flow wording in `TH03h`.

### TH03b (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `ladle_pot_broth_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:14/15, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly chills.

**Context2:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly heats up.

**Target1:** The broth in the pot is cold.

**Target2:** The broth in the pot is hot.

Review: 14w / 15w; 7w / 7w. Two-sentence liquid-bath reverse diagnostic with zero verbatim word echo between outcome (`chills` / `heats up`) and target (`cold` / `hot`).

### TH03c (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:8/8 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Left alone inside a closed locker, a lukewarm ceramic cup drops in temperature.

**Context2:** Left alone inside a closed locker, a lukewarm ceramic cup rises in temperature.

**Target1:** The locker air is colder than the cup.

**Target2:** The locker air is hotter than the cup.

Review: 13w / 13w; 8w / 8w. Fronted-modifier reverse diagnostic inferring relative air temperature directly from temperature drop vs. rise; parent for past-tense `TH03f`.

### TH03d (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `roll_tray_surface_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A lukewarm bread roll lies on a metal tray and steadily chills down.

**Context2:** A lukewarm bread roll lies on a metal tray and steadily heats up.

**Target1:** The metal tray is chilly.

**Target2:** The metal tray is hot.

Review: 13w / 13w; 5w / 5w. Single-object solid-surface reverse diagnostic with strictly 1 object + 1 tray and zero tray-temperature cues in context.

### TH03e (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control` | medium=`gas`)

**Context1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.

**Context2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.

**Target1:** The tan mug's room is colder.

**Target2:** The gray mug's room is colder.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the colder room from cooling vs. warming outcomes.

### TH03f (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:8/8 | control=`tense` | tense=`past` | medium=`gas` | matched=`TH03c` | parent=`TH03c`)

**Context1:** Left alone inside a closed locker, a lukewarm ceramic cup dropped in temperature.

**Context2:** Left alone inside a closed locker, a lukewarm ceramic cup rose in temperature.

**Target1:** The locker air was colder than the cup.

**Target2:** The locker air was hotter than the cup.

Review: 13w / 13w; 8w / 8w. Matched past-tense twin of `TH03c`.

### TH03g (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | medium=`gas` | matched=`TH03e` | parent=`TH03e`)

**Context1:** Two equally warm mugs stand in separate rooms: the gray warms up, the tan cools down.

**Context2:** Two equally warm mugs stand in separate rooms: the tan warms up, the gray cools down.

**Target1:** The tan mug's room is colder.

**Target2:** The gray mug's room is colder.

Review: 16w / 16w; 6w / 6w. Matched clause-order twin of `TH03e`, preserving exact word bag while naming the queried colder room second.

### TH03h (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH03a` | parent=`TH03a`)

**Context1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.

**Context2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.

**Target1:** Heat is flowing from the soup into the room.

**Target2:** Heat is flowing from the room into the soup.

Review: 13w / 13w; 9w / 9w. Matched target-synonym twin of `TH03a`, pairing everyday relative-temperature phrasing with explicit heat-flow direction phrasing.

### TH03i (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH03e` | parent=`TH03e`)

**Context1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.

**Context2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.

**Target1:** The gray mug's room is warmer.

**Target2:** The tan mug's room is warmer.

Review: 16w / 16w; 6w / 6w. Matched `target_polarity` twin of `TH03e`, querying the warmer room on identical contexts.

### TH04a (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `stew_lidded_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A lidded pot of hot stew sits in a chilly kitchen.

**Context2:** An open pot of hot stew sits in a chilly kitchen.

**Target1:** The stew cools down slowly.

**Target2:** The stew cools down quickly.

Review: 11w / 11w; 5w / 5w. Plain everyday lexical baseline with 1-word barrier contrast (`lidded` ↔ `open`) and non-comparative cooling targets.

### TH04b (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Leo lifts a hot baking tray with a padded oven mitt.

**Context2:** Leo lifts a hot baking tray with his bare right hand.

**Target1:** Leo's hand stays cool for a while.

**Target2:** Leo's hand feels intense heat right away.

Review: 11w / 11w; 7w / 7w. Direct solid-to-solid conductive barrier scene pairing padded mitt vs. bare hand; parent for explicit thermal-transfer `TH04g`.

### TH04c (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `room_curtains_vs_bare_window` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** In a warm room, thick curtains cover a cold glass window.

**Context2:** In a warm room, no curtains cover a cold glass window.

**Target1:** The warm room holds its heat well.

**Target2:** The warm room loses its heat quickly.

Review: 11w / 11w; 7w / 7w. Fronted-modifier indoor air-retention barrier scene using natural negative context phrasing (`no curtains`) against thick curtain shielding.

### TH04d (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Two identical cups of equally hot cocoa sit in chilly air; Maya's has an insulated sleeve and Eli's sits bare.

**Context2:** Two identical cups of equally hot cocoa sit in chilly air; Eli's has an insulated sleeve and Maya's sits bare.

**Target1:** Maya's cocoa stays warm longer.

**Target2:** Eli's cocoa stays warm longer.

Review: 20w / 20w; 5w / 5w. Exact word-bag semicolon swap isolating insulated-sleeve binding across two identical cocoa cups.

### TH04e (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | medium=`liquid` | matched=`TH04d` | parent=`TH04d`)

**Context1:** Two identical cups of equally hot cocoa sit in chilly air; Eli's sits bare and Maya's has an insulated sleeve.

**Context2:** Two identical cups of equally hot cocoa sit in chilly air; Maya's sits bare and Eli's has an insulated sleeve.

**Target1:** Maya's cocoa stays warm longer.

**Target2:** Eli's cocoa stays warm longer.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH04d`, preserving every word while naming the queried insulated cup second.

### TH04f (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `stew_lidded_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH04a` | parent=`TH04a`)

**Context1:** A covered pot of steaming stew rests in a cold kitchen.

**Context2:** A lidless pot of steaming stew rests in a cold kitchen.

**Target1:** The stew cools down slowly.

**Target2:** The stew cools down quickly.

Review: 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH04a` (`lidded/open ... hot ... sits ... chilly` ↔ `covered/lidless ... steaming ... rests ... cold`), holding targets fixed.

### TH04g (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH04b` | parent=`TH04b`)

**Context1:** Leo lifts a hot baking tray with a padded oven mitt.

**Context2:** Leo lifts a hot baking tray with his bare right hand.

**Target1:** Thermal energy transfers slowly into Leo's hand.

**Target2:** Thermal energy transfers rapidly into Leo's hand.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH04b`, pairing everyday hand sensation with explicit thermal-energy transfer rate phrasing.

### TH05a (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `soup_blowing_vs_still_air` | design=`airflow_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/10, T:5/5 | tier=`lexical_baseline` | medium=`gas`)

**Context1:** Maya blows steadily across a spoonful of hot soup.

**Context2:** Maya holds a spoonful of hot soup in still air.

**Target1:** The soup cools down quickly.

**Target2:** The soup cools down slowly.

Review: 9w / 10w; 5w / 5w. Everyday forced-convection lexical baseline contrasting steady blowing against still air; parent for negated-target `TH05h`.

### TH05b (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `palm_above_vs_beside_kettle` | design=`position_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Sam holds his palm just above a steaming kettle of tea.

**Context2:** Sam holds his palm just beside a steaming kettle of tea.

**Target1:** Sam's palm warms up quickly.

**Target2:** Sam's palm warms up slowly.

Review: 11w / 11w; 5w / 5w. Natural buoyancy convection scene with 1-word spatial contrast (`above` ↔ `beside`) at matched proximity; parent for `TH05g`.

### TH05c (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ben stirs a bowl of hot chowder steadily in a cool kitchen.

**Context2:** Ben leaves a bowl of hot chowder still in a cool kitchen.

**Target1:** The chowder loses its heat rapidly.

**Target2:** The chowder loses its heat gradually.

Review: 12w / 12w; 6w / 6w. Liquid-convection stirring scene with non-comparative rate targets; active-voice parent for `TH05f` and past-tense `TH05i`.

### TH05d (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `pies_breeze_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`binding_control` | medium=`gas`)

**Context1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.

**Context2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.

**Target1:** The blue pie cools down faster.

**Target2:** The red pie cools down faster.

Review: 20w / 20w; 6w / 6w. Two-sentence `while`-clause exact word-bag swap querying the second-mentioned pie sitting in a breeze.

### TH05e (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `pies_breeze_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH05d` | parent=`TH05d`)

**Context1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.

**Context2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.

**Target1:** The red pie stays hot longer.

**Target2:** The blue pie stays hot longer.

Review: 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `TH05d`, querying the still-air pie that stays hot longer on identical contexts.

### TH05f (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH05c` | parent=`TH05c`)

**Context1:** A bowl of hot chowder is stirred steadily in a cool kitchen by Ben.

**Context2:** A bowl of hot chowder is left still in a cool kitchen by Ben.

**Target1:** The chowder loses its heat rapidly.

**Target2:** The chowder loses its heat gradually.

Review: 14w / 14w; 6w / 6w. Matched passive-voice twin of `TH05c`, holding targets fixed.

### TH05g (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `palm_above_vs_beside_kettle` | design=`position_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`gas` | matched=`TH05b` | parent=`TH05b`)

**Context1:** Sam keeps his hand right over a boiling kettle of tea.

**Context2:** Sam keeps his hand right next to a boiling kettle of tea.

**Target1:** Sam's palm warms up quickly.

**Target2:** Sam's palm warms up slowly.

Review: 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `TH05b` (`holds his palm just above/beside ... steaming` ↔ `keeps his hand right over/next to ... boiling`), holding targets fixed.

### TH05h (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `soup_blowing_vs_still_air` | design=`airflow_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/10, T:6/6 | control=`target_form` | target_form=`negated` | medium=`gas` | matched=`TH05a` | parent=`TH05a`)

**Context1:** Maya blows steadily across a spoonful of hot soup.

**Context2:** Maya holds a spoonful of hot soup in still air.

**Target1:** The soup does not cool slowly.

**Target2:** The soup does not cool quickly.

Review: 9w / 10w; 6w / 6w. Matched negated-target twin of `TH05a`, holding contexts fixed with zero negation in the contexts.

### TH05i (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH05c` | parent=`TH05c`)

**Context1:** Ben stirred a bowl of hot chowder steadily in a cool kitchen.

**Context2:** Ben left a bowl of hot chowder still in a cool kitchen.

**Target1:** The chowder lost its heat rapidly.

**Target2:** The chowder lost its heat gradually.

Review: 12w / 12w; 6w / 6w. Matched past-tense twin of `TH05c`.

### TH06a (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `bench_sunlight_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/5 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** A cool stone bench sits outdoors in direct midday sunlight.

**Context2:** A cool stone bench sits outdoors in deep tree shade.

**Target1:** The stone bench warms up quickly.

**Target2:** The stone bench stays cool.

Review: 10w / 10w; 6w / 5w. Outdoor radiant-heating lexical baseline contrasting direct sunlight against shade; paired with explicit radiant-heat wording in `TH06f`.

### TH06b (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `eli_close_vs_far_heater` | design=`proximity_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Eli sits close to a glowing space heater. The room around him is cool.

**Context2:** Eli sits far from a glowing space heater. The room around him is cool.

**Target1:** Eli senses strong warmth from the heater.

**Target2:** Eli senses faint warmth from the heater.

Review: 14w / 14w; 7w / 7w. Two-sentence indoor radiant-proximity scene with 2-word contrast (`close to` ↔ `far from`) and zero contact.

### TH06c (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `lemonade_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Out on the lawn, a chilled pitcher of lemonade sits in bright sun.

**Context2:** Out on the lawn, a chilled pitcher of lemonade sits in deep shade.

**Target1:** The lemonade warms up rapidly.

**Target2:** The lemonade warms up slowly.

Review: 13w / 13w; 5w / 5w. Fronted-modifier liquid-in-sunlight scene with non-comparative warming targets.

### TH06d (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `campfire_close_far_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:4/4 | tier=`binding_control` | medium=`gas`)

**Context1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.

**Context2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.

**Target1:** Ana receives stronger heat.

**Target2:** Leo receives stronger heat.

Review: 17w / 17w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap isolating radiant-proximity binding across two campers.

### TH06e (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `campfire_close_far_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH06d` | parent=`TH06d`)

**Context1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.

**Context2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.

**Target1:** Leo receives weaker heat.

**Target2:** Ana receives weaker heat.

Review: 17w / 17w; 4w / 4w. Matched `target_polarity` twin of `TH06d`, querying the farther camper who receives weaker heat on identical contexts.

### TH06f (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `bench_sunlight_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH06a` | parent=`TH06a`)

**Context1:** A cool stone bench sits outdoors in direct midday sunlight.

**Context2:** A cool stone bench sits outdoors in deep tree shade.

**Target1:** Radiant heat from the sun warms the bench.

**Target2:** Radiant heat from the sun misses the bench.

Review: 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH06a`, pairing everyday sun warming with explicit `radiant heat` phrasing and zero C→T lexical echo.

### TH07a (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `broth_pot_cover_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A pot of hot broth sits on a cool counter. It holds its heat well.

**Context2:** A pot of hot broth sits on a cool counter. It loses its heat fast.

**Target1:** The pot is covered.

**Target2:** The pot is open.

Review: 15w / 15w; 4w / 4w. Two-sentence reverse barrier diagnostic with minimal 1-word target contrast (`covered` ↔ `open`) and zero cover cues in context; parent for `TH07g`.

### TH07b (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `chair_sun_shade_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A cool porch chair sits outdoors at noon. It grows hot to the touch.

**Context2:** A cool porch chair sits outdoors at noon. It stays cool to the touch.

**Target1:** The chair sits in sunlight.

**Target2:** The chair sits in shade.

Review: 14w / 14w; 5w / 5w. Two-sentence reverse radiation diagnostic inferring sunlight vs. shade purely from warming; parent for past-tense `TH07h`.

### TH07c (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `oatmeal_airflow_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A dish of hot oatmeal sits by an open porch window and cools down fast.

**Context2:** A dish of hot oatmeal sits by an open porch window and cools down slowly.

**Target1:** The air around the oatmeal is moving.

**Target2:** The air around the oatmeal is still.

Review: 15w / 15w; 7w / 7w. Single-object reverse airflow diagnostic with 1-word target contrast (`moving` ↔ `still`) and zero device/appliance confounds.

### TH07d (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `nora_fire_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | tier=`simple_baseline` | medium=`gas`)

**Context1:** With a fire lit outdoors, Nora notices intense warmth.

**Context2:** With a fire lit outdoors, Nora notices faint warmth.

**Target1:** Nora sits close to the fire.

**Target2:** Nora sits far from the fire.

Review: 9w / 9w; 6w / 6w. Fronted-modifier reverse radiant-proximity diagnostic inferring close vs. far distance directly from noticed warmth.

### TH07e (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** One of two hot coffee mugs has a lid; Ana's stays hot while Ben's cools fast.

**Context2:** One of two hot coffee mugs has a lid; Ben's stays hot while Ana's cools fast.

**Target1:** Ana's mug has the lid.

**Target2:** Ben's mug has the lid.

Review: 16w / 16w; 5w / 5w. Semicolon exact word-bag swap reverse diagnostic uniquely isolating which mug has the lid from cooling speed.

### TH07f (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | medium=`liquid` | matched=`TH07e` | parent=`TH07e`)

**Context1:** One of two hot coffee mugs has a lid; Ben's cools fast while Ana's stays hot.

**Context2:** One of two hot coffee mugs has a lid; Ana's cools fast while Ben's stays hot.

**Target1:** Ana's mug has the lid.

**Target2:** Ben's mug has the lid.

Review: 16w / 16w; 5w / 5w. Matched clause-order twin of `TH07e`, preserving exact word bag while naming the queried lidded mug second.

### TH07g (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `broth_pot_cover_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH07a` | parent=`TH07a`)

**Context1:** A pot of hot broth sits on a cool counter. It holds its heat well.

**Context2:** A pot of hot broth sits on a cool counter. It loses its heat fast.

**Target1:** The pot is not open.

**Target2:** The pot is not covered.

Review: 15w / 15w; 5w / 5w. Matched negated-target twin of `TH07a`, holding contexts fixed with zero negation in the contexts.

### TH07h (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `chair_sun_shade_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | medium=`solid` | matched=`TH07b` | parent=`TH07b`)

**Context1:** A cool porch chair sat outdoors at noon. It grew hot to the touch.

**Context2:** A cool porch chair sat outdoors at noon. It stayed cool to the touch.

**Target1:** The chair sat in sunlight.

**Target2:** The chair sat in shade.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `TH07b`.

### TH08a (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `butter_hot_vs_cold_pan` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** A firm pat of butter sits inside a hot frying pan.

**Context2:** A firm pat of butter sits inside a cold frying pan.

**Target1:** The butter melts into a liquid.

**Target2:** The butter stays a firm solid.

Review: 11w / 11w; 6w / 6w. Everyday melting lexical baseline with 1-word temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 surface; parent for `TH08g`.

### TH08b (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `juice_freezing_vs_warm_night` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Nora leaves a shallow tray of apple juice outdoors all night in bitter cold.

**Context2:** Nora leaves a shallow tray of apple juice outdoors all night in warm weather.

**Target1:** The apple juice freezes solid.

**Target2:** The apple juice stays liquid.

Review: 14w / 14w; 5w / 5w. Contrast bitter cold and warm weather over a full night. See the passive version in `TH08f`.

### TH08c (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Eli sets a chunk of solid beeswax in a hot dish. He leaves it there.

**Context2:** Eli sets a chunk of solid beeswax in a cold dish. He leaves it there.

**Target1:** The beeswax softens and melts.

**Target2:** The beeswax stays hard and solid.

Review: 15w / 15w; 5w / 6w. Two-sentence non-water melting scene with purely reversible solid-liquid change; parent for past-tense `TH08h`.

### TH08d (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `pops_cold_hot_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** Two identical frozen pops start equally cold; the red sits in cold air and the blue sits in hot air.

**Context2:** Two identical frozen pops start equally cold; the blue sits in cold air and the red sits in hot air.

**Target1:** The blue pop melts first.

**Target2:** The red pop melts first.

Review: 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned frozen pop placed in hot air.

### TH08e (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `pops_cold_hot_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`primary_first` | medium=`solid` | matched=`TH08d` | parent=`TH08d`)

**Context1:** Two identical frozen pops start equally cold; the blue sits in hot air and the red sits in cold air.

**Context2:** Two identical frozen pops start equally cold; the red sits in hot air and the blue sits in cold air.

**Target1:** The blue pop melts first.

**Target2:** The red pop melts first.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH08d`, preserving every word while naming the queried hot-air pop first.

### TH08f (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `juice_freezing_vs_warm_night` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH08b` | parent=`TH08b`)

**Context1:** A shallow tray of apple juice is left outdoors all night in bitter cold by Nora.

**Context2:** A shallow tray of apple juice is left outdoors all night in warm weather by Nora.

**Target1:** The apple juice freezes solid.

**Target2:** The apple juice stays liquid.

Review: 16w / 16w; 5w / 5w. Matched passive-voice twin of `TH08b`, holding targets fixed.

### TH08g (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `butter_hot_vs_cold_pan` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`TH08a` | parent=`TH08a`)

**Context1:** A solid pat of butter rests inside a heated skillet.

**Context2:** A solid pat of butter rests inside a chilled skillet.

**Target1:** The butter melts into a liquid.

**Target2:** The butter stays a firm solid.

Review: 10w / 10w; 6w / 6w. Matched context-wording synonym twin of `TH08a` (`firm ... sits ... hot/cold frying pan` ↔ `solid ... rests ... heated/chilled skillet`), holding targets fixed.

### TH08h (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/6 | control=`tense` | tense=`past` | medium=`solid` | matched=`TH08c` | parent=`TH08c`)

**Context1:** Eli set a chunk of solid beeswax in a hot dish. He left it there.

**Context2:** Eli set a chunk of solid beeswax in a cold dish. He left it there.

**Target1:** The beeswax softened and melted.

**Target2:** The beeswax stayed hard and solid.

Review: 15w / 15w; 5w / 6w. Matched past-tense twin of `TH08c`.

### TH09a (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A wet linen shirt hangs indoors in a hot dry room.

**Context2:** A wet linen shirt hangs indoors in a cold dry room.

**Target1:** The shirt dries out quickly.

**Target2:** The shirt dries out slowly.

Review: 11w / 11w; 5w / 5w. Drying lexical baseline holding room dryness fixed while contrasting hot vs. cold air; paired with explicit `evaporates` wording in `TH09f`.

### TH09b (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A chilled glass pitcher of lemonade sits in warm humid air.

**Context2:** A warm glass pitcher of lemonade sits in warm humid air.

**Target1:** The outer glass turns damp with droplets.

**Target2:** The outer glass stays dry and clear.

Review: 11w / 11w; 7w / 7w. Everyday surface-condensation scene with 1-word temperature contrast (`chilled` ↔ `warm`); paired with explicit `condenses` wording in `TH09g`.

### TH09c (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `broth_hot_vs_cold_burner` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/17, T:7/6 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ana leaves an open pot of cool broth on a lit hot burner for a while.

**Context2:** Ana leaves an open pot of cool broth on a burner with no heat for a while.

**Target1:** The broth boils and sends up steam.

**Target2:** The broth stays calm and still.

Review: 16w / 17w; 7w / 6w. Boiling and vaporization scene using natural negative phrasing (`with no heat`) and non-water liquid (`broth`).

### TH09d (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control` | medium=`gas`)

**Context1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.

**Context2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.

**Target1:** Wet droplets form on the tan cup.

**Target2:** Wet droplets form on the gray cup.

Review: 19w / 19w; 7w / 7w. Exact word-bag `while`-clause swap isolating which cup condenses droplets from warm steamy air.

### TH09e (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH09d` | parent=`TH09d`)

**Context1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.

**Context2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.

**Target1:** The gray cup stays dry outside.

**Target2:** The tan cup stays dry outside.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `TH09d`, querying the warm cup that stays dry on identical contexts.

### TH09f (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH09a` | parent=`TH09a`)

**Context1:** A wet linen shirt hangs indoors in a hot dry room.

**Context2:** A wet linen shirt hangs indoors in a cold dry room.

**Target1:** Moisture evaporates from the shirt rapidly.

**Target2:** Moisture evaporates from the shirt slowly.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `TH09a`, pairing everyday `dries out` phrasing with explicit `evaporates` phrasing.

### TH09g (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`gas` | matched=`TH09b` | parent=`TH09b`)

**Context1:** A chilled glass pitcher of lemonade sits in warm humid air.

**Context2:** A warm glass pitcher of lemonade sits in warm humid air.

**Target1:** Air moisture condenses on the outer glass.

**Target2:** Air moisture stays vapor around the glass.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH09b`, pairing everyday droplet phrasing with explicit `condenses` / `vapor` phrasing.

### TH10a (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** Out in the cold, Maya rubs her bare palms briskly together.

**Context2:** Out in the cold, Maya holds her bare palms still together.

**Target1:** Maya's palms warm up.

**Target2:** Maya's palms stay cold.

Review: 11w / 11w; 4w / 4w. Fronted-modifier frictional-warming lexical baseline contrasting brisk rubbing against holding still; parent for negated-target `TH10g`.

### TH10b (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Leo rubs a flat wooden block briskly across a rough wooden board.

**Context2:** Leo rests a flat wooden block still on a rough wooden board.

**Target1:** The bottom of the block warms up.

**Target2:** The bottom of the block stays cool.

Review: 12w / 12w; 7w / 7w. Object-on-surface rubbing scene testing warming with matched wood-on-wood materials and zero mechanical drag outcome; parent for `TH10f`.

### TH10c (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `coin_rubbed_vs_still_pad` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/12, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Ben rubs a smooth coin rapidly against a felt pad.

**Context2:** Ben presses a smooth coin against a felt pad without rubbing it.

**Target1:** The coin grows warm.

**Target2:** The coin stays cool.

Review: 10w / 12w; 4w / 4w. Frictional-warming scene using natural negative phrasing (`without rubbing it`) with matched materials across contexts.

### TH10d (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `hands_rub_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`binding_control` | medium=`solid`)

**Context1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.

**Context2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.

**Target1:** Nora's hands warm up.

**Target2:** Ana's hands warm up.

Review: 15w / 15w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap querying the second-mentioned actor rubbing her hands.

### TH10e (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `hands_rub_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`TH10d` | parent=`TH10d`)

**Context1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.

**Context2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.

**Target1:** Ana's hands stay chilly.

**Target2:** Nora's hands stay chilly.

Review: 15w / 15w; 4w / 4w. Matched `target_polarity` twin of `TH10d`, querying the actor holding her hands still on identical contexts.

### TH10f (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`TH10b` | parent=`TH10b`)

**Context1:** Leo slides a flat wooden block rapidly over a coarse wooden board.

**Context2:** Leo leaves a flat wooden block motionless on a coarse wooden board.

**Target1:** The bottom of the block warms up.

**Target2:** The bottom of the block stays cool.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH10b` (`rubs ... briskly across / rests ... still ... rough` ↔ `slides ... rapidly over / leaves ... motionless ... coarse`), holding targets fixed.

### TH10g (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH10a` | parent=`TH10a`)

**Context1:** Out in the cold, Maya rubs her bare palms briskly together.

**Context2:** Out in the cold, Maya holds her bare palms still together.

**Target1:** Maya's palms do not stay cold.

**Target2:** Maya's palms do not warm up.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH10a`, holding contexts fixed with zero negation in the contexts.

### TH11a (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `chocolate_counter_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A square of firm chocolate rests on a counter and melts into a puddle.

**Context2:** A square of firm chocolate rests on a counter and stays firm and solid.

**Target1:** The counter is warm.

**Target2:** The counter is cool.

Review: 14w / 14w; 4w / 4w. Single-object reverse melting diagnostic with zero surface-temperature cues in context; parent for negated-target `TH11g`.

### TH11b (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `jar_steamy_kitchen_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Sitting in a steamy kitchen, a sealed glass jar gets covered in wet droplets.

**Context2:** Sitting in a steamy kitchen, a sealed glass jar stays dry on the outside.

**Target1:** The jar is cold.

**Target2:** The jar is warm.

Review: 14w / 14w; 4w / 4w. Fronted-modifier reverse condensation diagnostic inferring jar temperature purely from surface droplets vs. staying dry.

### TH11c (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `orange_juice_porch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A bowl of orange juice sits on a porch overnight and turns solid.

**Context2:** A bowl of orange juice sits on a porch overnight and stays liquid.

**Target1:** The porch air is freezing.

**Target2:** The porch air is warm.

Review: 13w / 13w; 5w / 5w. Single-object reverse freezing diagnostic with zero verbatim echo between outcome (`turns solid` / `stays liquid`) and target (`freezing` / `warm`); parent for `TH11h`.

### TH11d (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `scarf_attic_drying_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A wet wool scarf hangs inside a dry attic. It dries out very fast.

**Context2:** A wet wool scarf hangs inside a dry attic. It dries out very slowly.

**Target1:** The attic air is hot.

**Target2:** The attic air is cold.

Review: 14w / 14w; 5w / 5w. Two-sentence reverse evaporation diagnostic holding attic dryness fixed and inferring air temperature from drying speed.

### TH11e (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control` | medium=`solid`)

**Context1:** Two identical room-temperature wax blocks sit on separate trays: the green melts quickly, the yellow stays hard.

**Context2:** Two identical room-temperature wax blocks sit on separate trays: the yellow melts quickly, the green stays hard.

**Target1:** The green block's tray is hotter.

**Target2:** The yellow block's tray is hotter.

Review: 17w / 17w; 6w / 6w. Exact word-bag colon swap reverse diagnostic inferring the hotter tray from wax melting.

### TH11f (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | medium=`solid` | matched=`TH11e` | parent=`TH11e`)

**Context1:** Two identical room-temperature wax blocks sit on separate trays: the yellow stays hard, the green melts quickly.

**Context2:** Two identical room-temperature wax blocks sit on separate trays: the green stays hard, the yellow melts quickly.

**Target1:** The green block's tray is hotter.

**Target2:** The yellow block's tray is hotter.

Review: 17w / 17w; 6w / 6w. Matched clause-order twin of `TH11e`, preserving exact word bag while naming the queried hotter tray second.

### TH11g (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `chocolate_counter_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH11a` | parent=`TH11a`)

**Context1:** A square of firm chocolate rests on a counter and melts into a puddle.

**Context2:** A square of firm chocolate rests on a counter and stays firm and solid.

**Target1:** The counter is not cool.

**Target2:** The counter is not warm.

Review: 14w / 14w; 5w / 5w. Matched negated-target twin of `TH11a`, holding contexts fixed with zero negation in the contexts.

### TH11h (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `orange_juice_porch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH11c` | parent=`TH11c`)

**Context1:** A bowl of orange juice sat on a porch overnight and turned solid.

**Context2:** A bowl of orange juice sat on a porch overnight and stayed liquid.

**Target1:** The porch air was freezing.

**Target2:** The porch air was warm.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TH11c`.

### TH12a (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A mug of hot cider sits in freezing winter air.

**Context2:** A mug of hot cider sits in mild autumn air.

**Target1:** The cider cools down rapidly.

**Target2:** The cider cools down gradually.

Review: 10w / 10w; 5w / 5w. Cooling-rate lexical baseline where both environments are cooler than hot cider and only temperature gap varies; parent for `TH12g` and `TH12h`.

### TH12b (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Maya sets a cold ice cube in a hot frying pan.

**Context2:** Maya sets a cold ice cube in a lukewarm frying pan.

**Target1:** The ice cube melts rapidly.

**Target2:** The ice cube melts slowly.

Review: 11w / 11w; 5w / 5w. Melting-rate baseline where both pans are above freezing and only the temperature gap changes (`hot` ↔ `lukewarm`); active-voice parent for `TH12f`.

### TH12c (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `pitcher_sauna_vs_mild_room` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Nora brings a cold stone pitcher into a hot sauna. She checks it later.

**Context2:** Nora brings a cold stone pitcher into a mildly warm room. She checks it later.

**Target1:** The pitcher gains warmth rapidly.

**Target2:** The pitcher gains warmth slowly.

Review: 14w / 15w; 5w / 5w. Two-sentence warming-rate scene where both rooms are warmer than the cold pitcher and larger gap speeds warming.

### TH12d (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `soup_mild_icy_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Matching bowls of equally hot soup cool; the white sits in mild air and the black sits in icy air.

**Context2:** Matching bowls of equally hot soup cool; the black sits in mild air and the white sits in icy air.

**Target1:** The black bowl cools faster.

**Target2:** The white bowl cools faster.

Review: 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned bowl facing the larger temperature gap in icy air.

### TH12e (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `soup_mild_icy_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`primary_first` | medium=`liquid` | matched=`TH12d` | parent=`TH12d`)

**Context1:** Matching bowls of equally hot soup cool; the black sits in icy air and the white sits in mild air.

**Context2:** Matching bowls of equally hot soup cool; the white sits in icy air and the black sits in mild air.

**Target1:** The black bowl cools faster.

**Target2:** The white bowl cools faster.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH12d`, preserving every word while naming the queried icy-air bowl first.

### TH12f (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`context_voice` | context_voice=`passive` | medium=`solid` | matched=`TH12b` | parent=`TH12b`)

**Context1:** A cold ice cube is set in a hot frying pan by Maya.

**Context2:** A cold ice cube is set in a lukewarm frying pan by Maya.

**Target1:** The ice cube melts rapidly.

**Target2:** The ice cube melts slowly.

Review: 13w / 13w; 5w / 5w. Matched passive-voice twin of `TH12b`, holding targets fixed.

### TH12g (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH12a` | parent=`TH12a`)

**Context1:** A cup of steaming cider rests in frigid winter air.

**Context2:** A cup of steaming cider rests in cool autumn air.

**Target1:** The cider cools down rapidly.

**Target2:** The cider cools down gradually.

Review: 10w / 10w; 5w / 5w. Matched context-wording synonym twin of `TH12a` (`mug ... hot ... sits ... freezing/mild` ↔ `cup ... steaming ... rests ... frigid/cool`), holding targets fixed.

### TH12h (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH12a` | parent=`TH12a`)

**Context1:** A mug of hot cider sits in freezing winter air.

**Context2:** A mug of hot cider sits in mild autumn air.

**Target1:** Heat leaves the cider at a rapid rate.

**Target2:** Heat leaves the cider at a gentle rate.

Review: 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH12a`, pairing everyday cooling speed with explicit heat-loss rate phrasing.

### TH13a (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A tiny cup of hot broth sits in a cool kitchen.

**Context2:** A huge pot of hot broth sits in a cool kitchen.

**Target1:** The broth cools down quickly.

**Target2:** The broth cools down slowly.

Review: 11w / 11w; 5w / 5w. Volume-based cooling lexical baseline contrasting a tiny cup against a huge pot; parent for `TH13g` and negated-target `TH13i`.

### TH13b (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `ice_crushed_vs_solid_block` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.

**Context2:** Eli sets an ice block on a warm tray and leaves it in one piece.

**Target1:** The ice melts rapidly.

**Target2:** The ice melts slowly.

Review: 16w / 15w; 4w / 4w. Same-mass surface-area scene holding total ice amount fixed while contrasting crushed chips against one solid cube; parent for `TH13h`.

### TH13c (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `gravy_plate_vs_mug` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ana pours a ladle of hot gravy into a wide shallow plate. She leaves it to cool.

**Context2:** Ana pours a ladle of hot gravy into a tall narrow mug. She leaves it to cool.

**Target1:** The gravy cools down quickly.

**Target2:** The gravy cools down slowly.

Review: 17w / 17w; 5w / 5w. Two-sentence same-portion liquid surface-area scene holding volume fixed at one ladle; parent for past-tense `TH13j`.

### TH13d (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `radiator_tiny_room_vs_hall` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Set to steady heat, a warm radiator runs inside a tiny cold room.

**Context2:** Set to steady heat, a warm radiator runs inside a huge cold hall.

**Target1:** The air inside warms up quickly.

**Target2:** The air inside warms up slowly.

Review: 13w / 13w; 6w / 6w. Fronted-modifier gas-volume heating scene contrasting a tiny room against a huge hall under identical steady heat input.

### TH13e (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `milk_pots_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.

**Context2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.

**Target1:** The tan pot boils first.

**Target2:** The gray pot boils first.

Review: 20w / 20w; 5w / 5w. Only the amount of milk differs between pots heated over equal flames.

### TH13f (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `milk_pots_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`liquid` | matched=`TH13e` | parent=`TH13e`)

**Context1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.

**Context2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.

**Target1:** The gray pot boils later.

**Target2:** The tan pot boils later.

Review: 20w / 20w; 5w / 5w. Converse of `TH13e`. The pot with more milk boils later.

### TH13g (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH13a` | parent=`TH13a`)

**Context1:** A small mug of steaming broth rests in a chilly kitchen.

**Context2:** A large kettle of steaming broth rests in a chilly kitchen.

**Target1:** The broth cools down quickly.

**Target2:** The broth cools down slowly.

Review: 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH13a` (`tiny cup/huge pot ... hot ... sits ... cool` ↔ `small mug/large kettle ... steaming ... rests ... chilly`), holding targets fixed.

### TH13h (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `ice_crushed_vs_solid_block` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH13b` | parent=`TH13b`)

**Context1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.

**Context2:** Eli sets an ice block on a warm tray and leaves it in one piece.

**Target1:** The ice absorbs heat from the tray rapidly.

**Target2:** The ice absorbs heat from the tray slowly.

Review: 16w / 15w; 8w / 8w. Matched target-synonym twin of `TH13b`, pairing everyday melting speed with explicit heat-absorption rate phrasing.

### TH13i (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH13a` | parent=`TH13a`)

**Context1:** A tiny cup of hot broth sits in a cool kitchen.

**Context2:** A huge pot of hot broth sits in a cool kitchen.

**Target1:** The broth does not cool slowly.

**Target2:** The broth does not cool quickly.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH13a`, holding contexts fixed with zero negation in the contexts.

### TH13j (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `gravy_plate_vs_mug` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH13c` | parent=`TH13c`)

**Context1:** Ana poured a ladle of hot gravy into a wide shallow plate. She left it to cool.

**Context2:** Ana poured a ladle of hot gravy into a tall narrow mug. She left it to cool.

**Target1:** The gravy cooled down quickly.

**Target2:** The gravy cooled down slowly.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `TH13c`.

### TH14a (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:8/8 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Over a steady stove flame, a pot of cool broth heats to a boil quickly.

**Context2:** Over a steady stove flame, a pot of cool broth heats to a boil slowly.

**Target1:** The pot holds a small amount of broth.

**Target2:** The pot holds a large amount of broth.

Review: 15w / 15w; 8w / 8w. Fronted-modifier reverse volume diagnostic inferring portion size from heating speed under a steady flame; parent for past-tense `TH14h`.

### TH14b (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.

**Context2:** Left outdoors on a flat plate, a solid butter pat melts slowly.

**Target1:** The outdoor air is very hot.

**Target2:** The outdoor air is mildly warm.

Review: 12w / 12w; 6w / 6w. Fronted-modifier reverse temperature-gap diagnostic inferring very hot vs. mildly warm air from rapid vs. slow melting; parent for `TH14g`.

### TH14c (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `ice_portion_shape_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Ben sets a measured portion of ice on a warm counter. It melts down rapidly.

**Context2:** Ben sets a measured portion of ice on a warm counter. It melts down slowly.

**Target1:** The ice is crushed into small pieces.

**Target2:** The ice is one solid block.

Review: 15w / 15w; 7w / 6w. Two-sentence reverse surface-area diagnostic holding total ice portion fixed and inferring crushed pieces vs. one solid block from melt speed.

### TH14d (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.

**Target1:** Leo's bowl holds less soup.

**Target2:** Maya's bowl holds less soup.

Review: 18w / 18w; 5w / 5w. Exact word-bag colon swap reverse diagnostic querying the second-mentioned faster-cooling bowl that holds less soup.

### TH14e (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`clause_order` | clause_order=`primary_first` | medium=`liquid` | matched=`TH14d` | parent=`TH14d`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools fast, Maya's cools slowly.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools fast, Leo's cools slowly.

**Target1:** Leo's bowl holds less soup.

**Target2:** Maya's bowl holds less soup.

Review: 18w / 18w; 5w / 5w. Matched clause-order twin of `TH14d`, preserving exact word bag while naming the queried smaller bowl first.

### TH14f (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`liquid` | matched=`TH14d` | parent=`TH14d`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.

**Target1:** Maya's bowl holds more soup.

**Target2:** Leo's bowl holds more soup.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `TH14d`, querying the slower-cooling bowl that holds more soup on identical contexts.

### TH14g (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH14b` | parent=`TH14b`)

**Context1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.

**Context2:** Left outdoors on a flat plate, a solid butter pat melts slowly.

**Target1:** The outdoor air is not mildly warm.

**Target2:** The outdoor air is not very hot.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `TH14b`, holding contexts fixed with zero negation in the contexts.

### TH14h (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:8/8 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH14a` | parent=`TH14a`)

**Context1:** Over a steady stove flame, a pot of cool broth heated to a boil quickly.

**Context2:** Over a steady stove flame, a pot of cool broth heated to a boil slowly.

**Target1:** The pot held a small amount of broth.

**Target2:** The pot held a large amount of broth.

Review: 15w / 15w; 8w / 8w. Matched past-tense twin of `TH14a`.

### TH15a (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH15b`)

**Context1:** Two equally hot matching jugs sit in cold air; the green sits under a blanket and the yellow sits exposed.

**Context2:** Two equally hot matching jugs sit in cold air; the yellow sits under a blanket and the green sits exposed.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Aligned-cue baseline paired with `TH15b` on identical targets where wrapping a hot jug keeps it warmer in cold air; 2×2 grid cell (aligned, warmer first).

### TH15b (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH15a`)

**Context1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.

**Context2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. A blanket slows warming in warm air. Compare the exposed jug and the insulated jug after a few minutes.

### TH15c (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`solid`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** The ice block melts slowly.

**Target2:** The ice block melts quickly.

Review: 15w / 14w; 5w / 5w. Single-object conflicting dissociation defeating `winter coat → warms/melts`; parent for `TH15h` and `TH15i`.

### TH15d (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`liquid`)

**Context1:** Leo pours iced cider into a sealed insulated flask. He sets it in a hot room.

**Context2:** Leo pours iced cider into an open drink cup. He sets it in a hot room.

**Target1:** The cider gains warmth slowly.

**Target2:** The cider gains warmth quickly.

Review: 16w / 16w; 5w / 5w. Two-sentence conflicting dissociation showing a sealed insulated flask keeps a cold drink cold in hot air; parent for past-tense `TH15j`.

### TH15e (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH15a, TH15f` | parent=`TH15a`)

**Context1:** Two equally hot matching jugs sit in cold air; the yellow sits exposed and the green sits under a blanket.

**Context2:** Two equally hot matching jugs sit in cold air; the green sits exposed and the yellow sits under a blanket.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Strict mention-order twin of aligned `TH15a`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (aligned, warmer second).

### TH15f (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH15b, TH15e` | parent=`TH15b`)

**Context1:** Two equally cold matching jugs sit in warm air; the yellow sits under a blanket and the green sits exposed.

**Context2:** Two equally cold matching jugs sit in warm air; the green sits under a blanket and the yellow sits exposed.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Strict mention-order twin of conflicting `TH15b`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (conflicting, warmer second).

### TH15g (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | medium=`liquid` | matched=`TH15b` | parent=`TH15b`)

**Context1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.

**Context2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.

**Target1:** The yellow jug is colder after a few minutes.

**Target2:** The green jug is colder after a few minutes.

Review: 20w / 20w; 9w / 9w. Matched `target_polarity` twin of conflicting `TH15b`, querying the blanket-wrapped icy jug that stays colder on identical contexts.

### TH15h (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:7/7 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH15c` | parent=`TH15c`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** The ice block does not melt quickly.

**Target2:** The ice block does not melt slowly.

Review: 15w / 14w; 7w / 7w. Matched negated-target twin of `TH15c`, holding contexts fixed with zero negation in the contexts.

### TH15i (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH15c` | parent=`TH15c`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** Heat flows slowly into the ice block.

**Target2:** Heat flows quickly into the ice block.

Review: 15w / 14w; 7w / 7w. Matched target-synonym twin of `TH15c`, pairing everyday melt speed with explicit heat-flow rate phrasing.

### TH15j (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH15d` | parent=`TH15d`)

**Context1:** Leo poured iced cider into a sealed insulated flask. He set it in a hot room.

**Context2:** Leo poured iced cider into an open drink cup. He set it in a hot room.

**Target1:** The cider gained warmth slowly.

**Target2:** The cider gained warmth quickly.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `TH15d`.

### TH16a (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_bath_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH16b`)

**Context1:** Two lukewarm spoons sit in bowls; the tan sits in icy broth and the gray sits in scalding broth.

**Context2:** Two lukewarm spoons sit in bowls; the gray sits in icy broth and the tan sits in scalding broth.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH16b` on identical targets where the spoon paired with `icy` cools down.

### TH16b (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH16a`)

**Context1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.

**Context2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 17w / 17w; 5w / 5w. Conflicting-cue twin of `TH16a` on identical targets; inside the same lukewarm broth, the scalding spoon cools down while the icy spoon warms up.

### TH16c (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Sam dips a scalding hot ladle into a pot of lukewarm broth.

**Context2:** Sam dips an icy cold ladle into a pot of lukewarm broth.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 12w / 12w; 7w / 7w. Single-object relative-temperature dissociation showing the exact same lukewarm broth cools a scalding ladle and warms an icy ladle; parent for `TH16e` and `TH16g`.

### TH16d (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A steaming hot muffin sits in mild room air for hours.

**Context2:** A frozen cold muffin sits in mild room air for hours.

**Target1:** The muffin cools down to match the air.

**Target2:** The muffin warms up to match the air.

Review: 11w / 11w; 8w / 8w. Equilibrium-convergence dissociation in mild room air with inverted temperature cues (`hot → cools`, `cold → warms`); parent for past-tense `TH16h`.

### TH16e (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH16c` | parent=`TH16c`)

**Context1:** A scalding hot ladle is dipped into a pot of lukewarm broth by Sam.

**Context2:** An icy cold ladle is dipped into a pot of lukewarm broth by Sam.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH16c`, holding targets fixed.

### TH16f (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | medium=`liquid` | matched=`TH16b` | parent=`TH16b`)

**Context1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.

**Context2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.

**Target1:** The gray spoon warms up.

**Target2:** The tan spoon warms up.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `TH16b`, querying the icy spoon that warms up in lukewarm broth on identical contexts.

### TH16g (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH16c` | parent=`TH16c`)

**Context1:** Sam lowers a boiling hot ladle into a pan of tepid broth.

**Context2:** Sam lowers a freezing cold ladle into a pan of tepid broth.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH16c` (`dips ... scalding/icy ... pot ... lukewarm` ↔ `lowers ... boiling/freezing ... pan ... tepid`), holding targets fixed.

### TH16h (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | control=`tense` | tense=`past` | medium=`gas` | matched=`TH16d` | parent=`TH16d`)

**Context1:** A steaming hot muffin sat in mild room air for hours.

**Context2:** A frozen cold muffin sat in mild room air for hours.

**Target1:** The muffin cooled down to match the air.

**Target2:** The muffin warmed up to match the air.

Review: 11w / 11w; 8w / 8w. Matched past-tense twin of `TH16d`.

### TH16i (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_bath_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH16a, TH16j` | parent=`TH16a`)

**Context1:** Two lukewarm spoons sit in bowls; the gray sits in scalding broth and the tan sits in icy broth.

**Context2:** Two lukewarm spoons sit in bowls; the tan sits in scalding broth and the gray sits in icy broth.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH16a`. Both targets stay fixed.

### TH16j (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH16b, TH16i` | parent=`TH16b`)

**Context1:** Two spoons sit in lukewarm broth; the gray spoon is icy and the tan spoon is scalding.

**Context2:** Two spoons sit in lukewarm broth; the tan spoon is icy and the gray spoon is scalding.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 17w / 17w; 5w / 5w. Mention-order counterpart of `TH16b`. Both targets stay fixed.

### TH17a (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH17b`)

**Context1:** Over separate ice sheets, Maya pours a bucket of boiling broth and Eli pours a drop of warm broth.

**Context2:** Over separate ice sheets, Eli pours a bucket of boiling broth and Maya pours a drop of warm broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH17b` on identical targets where both large volume and boiling temperature favor the same pour.

### TH17b (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH17a`)

**Context1:** Over separate ice sheets, Maya pours a bucket of warm broth and Eli pours a drop of boiling broth.

**Context2:** Over separate ice sheets, Eli pours a bucket of warm broth and Maya pours a drop of boiling broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Conflicting-cue twin of `TH17a` on identical targets; a bucket of warm broth holds far more thermal energy and melts more ice than a boiling drop.

### TH17c (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`liquid`)

**Context1:** Ben pours a full pitcher of warm cider onto a pile of snow.

**Context2:** Ben pours a tiny spoonful of boiling cider onto a pile of snow.

**Target1:** A large amount of snow melts.

**Target2:** A tiny bit of snow melts.

Review: 13w / 13w; 6w / 6w. Single-actor conflicting dissociation contrasting a full warm pitcher against a tiny boiling spoonful on snow; parent for `TH17e`.

### TH17d (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`gas`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The air inside the box warms up noticeably.

**Target2:** The air inside the box stays nearly cold.

Review: 18w / 18w; 8w / 8w. Compare a large warm stone with a grain-sized scalding stone after several minutes in a closed box.

### TH17e (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH17c` | parent=`TH17c`)

**Context1:** Ben tips a big jug of warm cider onto a heap of snow.

**Context2:** Ben tips a small drop of scalding cider onto a heap of snow.

**Target1:** A large amount of snow melts.

**Target2:** A tiny bit of snow melts.

Review: 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `TH17c` (`pours ... full pitcher/tiny spoonful ... boiling ... pile` ↔ `tips ... big jug/small drop ... scalding ... heap`), holding targets fixed.

### TH17f (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | medium=`gas` | matched=`TH17d` | parent=`TH17d`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The stone releases substantial thermal energy into the air.

**Target2:** The stone releases minimal thermal energy into the air.

Review: 18w / 18w; 9w / 9w. Matched target-synonym twin of `TH17d`, pairing everyday air warming with explicit thermal-energy release phrasing.

### TH17g (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_form` | target_form=`negated` | medium=`gas` | matched=`TH17d` | parent=`TH17d`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The air inside the box does not stay cold.

**Target2:** The air inside the box does not warm much.

Review: 18w / 18w; 9w / 9w. Matched negated-target twin of `TH17d`, holding contexts fixed with zero negation in the contexts.

### TH17h (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH17a, TH17i` | parent=`TH17a`)

**Context1:** Over separate ice sheets, Eli pours a drop of warm broth and Maya pours a bucket of boiling broth.

**Context2:** Over separate ice sheets, Maya pours a drop of warm broth and Eli pours a bucket of boiling broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17a`. Both targets stay fixed.

### TH17i (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH17b, TH17h` | parent=`TH17b`)

**Context1:** Over separate ice sheets, Eli pours a drop of boiling broth and Maya pours a bucket of warm broth.

**Context2:** Over separate ice sheets, Maya pours a drop of boiling broth and Eli pours a bucket of warm broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17b`. Both targets stay fixed.
