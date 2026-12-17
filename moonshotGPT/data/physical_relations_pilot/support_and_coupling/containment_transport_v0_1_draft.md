# Containment and transport family draft — v0.1 (55 pairs)

Unscored design draft for `containment_transport`, the fourth equal-weight family in the `support_and_coupling` category (`gravity_support`, `stability_and_balance`, `attachment_and_contact`, `containment_transport`).

- **Weighting:** `category (support_and_coupling) → family (containment_transport, 1/4) → skill_id (1/3 each) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step enclosure-mediated transport, retention, and release—inside vs. outside transport, solid-bottom containers vs. bottomless tubes, inverted-cup lateral slide vs. vertical lift, lidded vs. open inversion, intact vs. breached bottom/wall, container-vs.-content motion asymmetry, and crossed-cue containment dissociations (enclosure vs. occlusion/proximity, depth vs. lid closure, container size vs. bottom integrity). Contents fit easily inside and are unattached to the container; zero fit/capacity comparisons; zero overhang/balance tipping; zero ambiguous bare `"loose"`; includes explicit context-negation and matched target-negation controls.
- **Length caps:** Contexts `<= 20` words (all authored items 14–20w, `|C1 - C2| <= 2`); targets `<= 12` words (all 4–11w, `|T1 - T2| <= 2`).
- **Inventory:** 3 skills, 9 balanced sub-scenarios (`subscenario_id`), 21 distinct everyday scenes, 55 minimal pairs (23 core + 32 linguistic/negation/target controls across `context_voice`, `clause_order`, `context_synonym`, `target_synonym`, `context_negation`, `target_negation`, `target_polarity`, `tense`, `target_contrast`, and `exact_target_swap`).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Sub-scenario share of skill | IDs | Pairs |
| --- | --- | ---: | --- | ---: |
| `enclosure_and_transport` | `inside_vs_outside_transport`, `solid_bottom_vs_open_tube`, `inverted_enclosure_slide_vs_lift` | 1/3 each | `C01a–C03d` | 20 |
| `retention_and_release` | `lidded_vs_open_inversion`, `intact_vs_open_bottom_or_wall`, `container_vs_content_motion` | 1/3 each | `C04a–C06d` | 19 |
| `containment_cue_dissociation` | `enclosure_vs_occlusion_proximity`, `depth_vs_lid_alignment`, `size_vs_bottom_alignment` | 1/3 each | `C07a–C09d` | 16 |
| **Total** | **9 sub-scenarios (21 distinct scenes)** | | | **55** |

---

## Skill 1: `enclosure_and_transport` (`C01a–C03d`, 3 sub-scenarios, 20 pairs)

### Sub-scenario 1.1: `inside_vs_outside_transport` (10 pairs)

### C01a (`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `target_form=affirmative` | `tense=present` | `matched=C01c,C01e,C01f,C01j`)
- **C1:** An apple rests inside a wicker basket. Mia carries the basket into the kitchen.
- **C2:** An apple rests beside a wicker basket. Mia carries the basket into the kitchen.
- **T1:** The apple comes along.
- **T2:** The apple stays behind.
- **Notes:** 14w / 14w; 4w / 4w. Clean 1-word contrast (`inside` vs. `beside`) isolating enclosure-mediated carrying; paired with `C01c`, `C01e`, `C01f`, and `C01j`.

### C01b (`inside_vs_outside_transport` | `tote_key_lift_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** Sam lifts an open tote bag off a desk. An unattached key rises with the bag.
- **C2:** Sam lifts an open tote bag off a desk. An unattached key stays on the desk.
- **T1:** The key sat inside the tote bag.
- **T2:** The key sat outside the tote bag.
- **Notes:** 16w / 16w; 7w / 7w. Reverse diagnostic; `open tote bag` + `unattached` rules out resting on top or fastening.

### C01c (`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=C01a`)
- **C1:** An apple rests inside a wicker basket. The basket is carried into the kitchen by Mia.
- **C2:** An apple rests beside a wicker basket. The basket is carried into the kitchen by Mia.
- **T1:** The apple comes along.
- **T2:** The apple stays behind.
- **Notes:** 16w / 16w; 4w / 4w. Matched passive-voice twin of `C01a`, holding targets fixed.

### C01d (`inside_vs_outside_transport` | `tote_key_lift_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** Sam lifts an open tote bag off a desk. An unattached key rises with the bag.
- **C2:** Sam lifts an open tote bag off a desk. An unattached key does not rise with it.
- **T1:** The key sat inside the tote bag.
- **T2:** The key sat outside the tote bag.
- **Notes:** 16w / 17w; 7w / 7w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).

### C01e (`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | `state_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=C01a`)
- **C1:** An apple rests inside a wicker basket. Mia carries the basket into the kitchen.
- **C2:** An apple rests beside a wicker basket. Mia carries the basket into the kitchen.
- **T1:** The apple comes along.
- **T2:** The apple does not come along.
- **Notes:** 14w / 14w; 4w / 6w. Matched `target_negation` twin of `C01a` (`does not come along` vs. `stays behind`), holding contexts fixed.

### C01f (`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_synonym` | `matched=C01a`)
- **C1:** An apple rests inside a wicker basket. Mia takes the basket into the kitchen.
- **C2:** An apple rests beside a wicker basket. Mia takes the basket into the kitchen.
- **T1:** The apple comes along.
- **T2:** The apple stays behind.
- **Notes:** 14w / 14w; 4w / 4w. Matched `context_synonym` twin of `C01a` isolating `takes` vs. `carries`, holding targets fixed.

### C01g (`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `target_polarity=moves` | `matched=C01h,C01i`)
- **C1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.
- **C2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.
- **T1:** The pear travels along.
- **T2:** The plum travels along.
- **Notes:** 17w / 17w; 4w / 4w. Exact context word-bag swap (`pear` ↔ `plum`); distractor-first baseline order; paired with `C01h` and `C01i`.

### C01h (`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=target_polarity` | `target_polarity=stays` | `matched=C01g`)
- **C1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.
- **C2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.
- **T1:** The plum stays behind.
- **T2:** The pear stays behind.
- **Notes:** 17w / 17w; 4w / 4w. Matched `target_polarity` twin of `C01g`, querying which fruit stays behind on identical contexts.

### C01i (`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=C01g`)
- **C1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.
- **C2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.
- **T1:** The pear travels along.
- **T2:** The pear stays behind.
- **Notes:** 17w / 17w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C01g`, holding `pear` fixed and flipping its outcome.

### C01j (`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=tense` | `tense=past` | `matched=C01a`)
- **C1:** An apple rested inside a wicker basket. Mia carried the basket into the kitchen.
- **C2:** An apple rested beside a wicker basket. Mia carried the basket into the kitchen.
- **T1:** The apple came along.
- **T2:** The apple stayed behind.
- **Notes:** 14w / 14w; 4w / 4w. Matched past-tense narrative twin of `C01a`.

### Sub-scenario 1.2: `solid_bottom_vs_open_tube` (6 pairs)

### C02a (`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=C02c,C02e`)
- **C1:** A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.
- **C2:** A marble sits in a bottomless tube on a table. Ana lifts the tube up.
- **T1:** The marble lifts up too.
- **T2:** The marble stays on the table.
- **Notes:** 15w / 15w; 5w / 6w. Classic Hespos/Baillargeon solid-bottom container vs. bottomless tube lift contrast; paired with `C02c` and `C02e`.

### C02b (`solid_bottom_vs_open_tube` | `table_tin_bottom_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.
- **C2:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt stays.
- **T1:** The tin has a solid bottom.
- **T2:** The tin has an open bottom.
- **Notes:** 17w / 17w; 6w / 6w. Reverse diagnostic inferring container bottom integrity from vertical transport.

### C02c (`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=C02a`)
- **C1:** A marble sits in a solid-bottom cup on a table. The cup is lifted up by Ana.
- **C2:** A marble sits in a bottomless tube on a table. The tube is lifted up by Ana.
- **T1:** The marble lifts up too.
- **T2:** The marble stays on the table.
- **Notes:** 17w / 17w; 5w / 6w. Matched passive-voice twin of `C02a`, holding targets fixed.

### C02d (`solid_bottom_vs_open_tube` | `table_tin_bottom_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.
- **C2:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt does not rise.
- **T1:** The tin has a solid bottom.
- **T2:** The tin has an open bottom.
- **Notes:** 17w / 19w; 6w / 6w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).

### C02e (`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=C02a`)
- **C1:** A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.
- **C2:** A marble sits in a bottomless tube on a table. Ana lifts the tube up.
- **T1:** The marble comes along.
- **T2:** The marble remains behind.
- **Notes:** 15w / 15w; 4w / 4w. Matched `target_synonym` twin of `C02a` (`comes along` / `remains behind` vs. `lifts up too` / `stays on the table`), holding contexts fixed.

### C02f (`solid_bottom_vs_open_tube` | `desk_sleeve_mug_button_bead_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first`)
- **C1:** On a desk, an open-ended sleeve surrounds the bead; a closed-bottom mug holds the button. Ana lifts both.
- **C2:** On a desk, an open-ended sleeve surrounds the button; a closed-bottom mug holds the bead. Ana lifts both.
- **T1:** The button rises while the bead stays down.
- **T2:** The bead rises while the button stays down.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag swap (`bead` ↔ `button`) in both contexts and 2-entity targets; distractor-first baseline order.

### Sub-scenario 1.3: `inverted_enclosure_slide_vs_lift` (4 pairs)

### C03a (`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | `action_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=C03c,C03d`)
- **C1:** An upside-down mug covers a coin on a table. Eva slides the mug across the table.
- **C2:** An upside-down mug covers a coin on a table. Eva lifts the mug straight up.
- **T1:** The coin moves along.
- **T2:** The coin stays put.
- **Notes:** 16w / 15w; 4w / 4w. Directional enclosure transport: inverted walls carry horizontally across a flat table, but lack a floor for vertical lift; paired with `C03c` and `C03d`.

### C03b (`inverted_enclosure_slide_vs_lift` | `inverted_bowl_marble_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble moves along.
- **C2:** An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble stays put.
- **T1:** Dan slid the bowl flat across the counter.
- **T2:** Dan lifted the bowl straight up.
- **Notes:** 17w / 17w; 8w / 6w. Reverse diagnostic inferring lateral slide vs. vertical lift from whether the covered marble moved.

### C03c (`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | `action_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=C03a`)
- **C1:** An upside-down mug covers a coin on a table. Eva slides the mug across the table.
- **C2:** An upside-down mug covers a coin on a table. Eva lifts the mug straight up.
- **T1:** The coin moves along.
- **T2:** The coin does not move.
- **Notes:** 16w / 15w; 4w / 5w. Matched `target_negation` twin of `C03a` (`does not move` vs. `stays put`), holding contexts fixed.

### C03d (`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | `action_swap__concept_swap` | `forward` | `physical_relation` | `control=context_synonym` | `matched=C03a`)
- **C1:** An upside-down mug covers a coin on a table. Eva pushes the mug across the table.
- **C2:** An upside-down mug covers a coin on a table. Eva raises the mug straight up.
- **T1:** The coin moves along.
- **T2:** The coin stays put.
- **Notes:** 16w / 15w; 4w / 4w. Matched `context_synonym` twin of `C03a` (`pushes` / `raises` vs. `slides` / `lifts`), holding targets fixed.

---

## Skill 2: `retention_and_release` (`C04a–C06d`, 3 sub-scenarios, 19 pairs)

### Sub-scenario 2.1: `lidded_vs_open_inversion` (9 pairs)

### C04a (`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `target_form=affirmative` | `matched=C04c,C04e`)
- **C1:** A jar holds beads, its lid screwed shut. Nia holds the jar upside down.
- **C2:** A jar holds beads, its lid taken off. Nia holds the jar upside down.
- **T1:** The beads stay inside.
- **T2:** The beads fall out.
- **Notes:** 14w / 14w; 4w / 4w. Unattached contents retained by closed lid vs. falling out when inverted in midair; paired with `C04c` and `C04e`.

### C04b (`lidded_vs_open_inversion` | `pouch_coins_zip_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** When Cora holds a coin pouch upside down in midair, the coins stay inside the pouch.
- **C2:** When Cora holds a coin pouch upside down in midair, the coins spill onto the floor.
- **T1:** The pouch is zipped shut.
- **T2:** The pouch is left unzipped.
- **Notes:** 16w / 16w; 5w / 5w. Reverse diagnostic on zipper/closure retention in a pocket/bag scene.

### C04c (`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=C04a`)
- **C1:** A jar holds beads, its lid screwed shut. The jar is held upside down by Nia.
- **C2:** A jar holds beads, its lid taken off. The jar is held upside down by Nia.
- **T1:** The beads stay inside.
- **T2:** The beads fall out.
- **Notes:** 16w / 16w; 4w / 4w. Matched passive-voice twin of `C04a`, holding targets fixed.

### C04d (`lidded_vs_open_inversion` | `pouch_coins_zip_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** When Cora holds a coin pouch upside down in midair, the coins spill out.
- **C2:** When Cora holds a coin pouch upside down in midair, the coins do not spill out.
- **T1:** The pouch is left unzipped.
- **T2:** The pouch is zipped shut.
- **Notes:** 14w / 16w; 5w / 5w. Reverse diagnostic with explicit context negation (`spill out` ↔ `do not spill out`).

### C04e (`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | `state_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=C04a`)
- **C1:** A jar holds beads, its lid screwed shut. Nia holds the jar upside down.
- **C2:** A jar holds beads, its lid taken off. Nia holds the jar upside down.
- **T1:** The beads do not fall out.
- **T2:** The beads fall out.
- **Notes:** 14w / 14w; 6w / 4w. Matched `target_negation` twin of `C04a` (`do not fall out` vs. `stay inside`), holding contexts fixed.

### C04f (`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `target_polarity=pours` | `matched=C04g,C04h,C04i`)
- **C1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.
- **C2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.
- **T1:** The tea pours out.
- **T2:** The soup pours out.
- **Notes:** 16w / 16w; 4w / 4w. Exact context word-bag swap (`soup` ↔ `tea`); distractor-first baseline order; paired with `C04g`, `C04h`, and `C04i`.

### C04g (`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=target_polarity` | `target_polarity=remains` | `matched=C04f`)
- **C1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.
- **C2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.
- **T1:** The soup remains inside.
- **T2:** The tea remains inside.
- **Notes:** 16w / 16w; 4w / 4w. Matched `target_polarity` twin of `C04f`, querying which liquid remains inside on identical contexts.

### C04h (`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | `role_swap__exact_target_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=C04f`)
- **C1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.
- **C2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.
- **T1:** The tea pours out while the soup remains inside.
- **T2:** The soup pours out while the tea remains inside.
- **Notes:** 16w / 16w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `C04f` (`soup` ↔ `tea`), holding contexts fixed.

### C04i (`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=C04f`)
- **C1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.
- **C2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.
- **T1:** The tea pours out.
- **T2:** The tea remains inside.
- **Notes:** 16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C04f`, holding `tea` fixed and flipping its outcome.

### Sub-scenario 2.2: `intact_vs_open_bottom_or_wall` (6 pairs)

### C05a (`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=C05d,C05e`)
- **C1:** Holding a solid metal cup in midair, Ben drops a small pebble into the cup.
- **C2:** Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.
- **T1:** The pebble stays inside.
- **T2:** The pebble falls through.
- **Notes:** 15w / 15w; 4w / 4w. Bottom integrity for catching/retaining dropped contents in midair; paired with `C05d` and `C05e`.

### C05b (`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `tense=present` | `matched=C05c,C05f`)
- **C1:** A crate holds cans, its side door latched shut. Lee tips the crate onto that side.
- **C2:** A crate holds cans, its side door wide open. Lee tips the crate onto that side.
- **T1:** The cans stay inside.
- **T2:** The cans spill out.
- **Notes:** 16w / 16w; 4w / 4w. Side-wall enclosure retention when tipped onto that side (`latched shut` closes the container wall, not the cans); paired with `C05c` and `C05f`.

### C05c (`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=C05b`)
- **C1:** A crate holds cans, its side door latched shut. The crate is tipped onto that side by Lee.
- **C2:** A crate holds cans, its side door wide open. The crate is tipped onto that side by Lee.
- **T1:** The cans stay inside.
- **T2:** The cans spill out.
- **Notes:** 18w / 18w; 4w / 4w. Matched passive-voice twin of `C05b`, holding targets fixed.

### C05d (`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_synonym` | `matched=C05a`)
- **C1:** Holding a solid metal cup in midair, Ben tosses a small pebble into the cup.
- **C2:** Holding an open-ended metal pipe in midair, Ben tosses a small pebble into the pipe.
- **T1:** The pebble stays inside.
- **T2:** The pebble falls through.
- **Notes:** 15w / 15w; 4w / 4w. Matched `context_synonym` twin of `C05a` isolating `tosses` vs. `drops`, holding targets fixed.

### C05e (`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=C05a`)
- **C1:** Holding a solid metal cup in midair, Ben drops a small pebble into the cup.
- **C2:** Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.
- **T1:** The pebble remains caught.
- **T2:** The pebble drops straight out.
- **Notes:** 15w / 15w; 4w / 5w. Matched `target_synonym` twin of `C05a` (`remains caught` / `drops straight out` vs. `stays inside` / `falls through`), holding contexts fixed.

### C05f (`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=tense` | `tense=past` | `matched=C05b`)
- **C1:** A crate held cans, its side door latched shut. Lee tipped the crate onto that side.
- **C2:** A crate held cans, its side door wide open. Lee tipped the crate onto that side.
- **T1:** The cans stayed inside.
- **T2:** The cans spilled out.
- **Notes:** 16w / 16w; 4w / 4w. Matched past-tense narrative twin of `C05b`.

### Sub-scenario 2.3: `container_vs_content_motion` (4 pairs)

### C06a (`container_vs_content_motion` | `bucket_stone_action_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `matched=C06d`)
- **C1:** An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.
- **C2:** An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.
- **T1:** Both the stone and bucket move.
- **T2:** The bucket stays on the porch.
- **Notes:** 16w / 17w; 6w / 6w. Container-content asymmetry: moving the container carries the stone, while lifting the stone leaves the bucket behind; paired with `C06d`.

### C06b (`container_vs_content_motion` | `pot_mug_lift_reverse` | `outcome_swap__variable_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, both rise together.
- **C2:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other stays down.
- **T1:** Mia lifted the pot.
- **T2:** Mia lifted the mug.
- **Notes:** 17w / 18w; 4w / 4w. Reverse diagnostic on container-vs.-content lifting asymmetry in a kitchen scene.

### C06c (`container_vs_content_motion` | `pot_mug_lift_reverse` | `outcome_negation__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other rises too.
- **C2:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other does not rise.
- **T1:** Mia lifted the pot.
- **T2:** Mia lifted the mug.
- **Notes:** 18w / 19w; 4w / 4w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`).

### C06d (`container_vs_content_motion` | `bucket_stone_action_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=C06a`)
- **C1:** An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.
- **C2:** An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.
- **T1:** Both the stone and bucket travel.
- **T2:** The bucket remains on the porch.
- **Notes:** 16w / 17w; 6w / 6w. Matched `target_synonym` twin of `C06a` (`travel` / `remains` vs. `move` / `stays`), holding contexts fixed.

---

## Skill 3: `containment_cue_dissociation` (`C07a–C09d`, 3 sub-scenarios, 16 pairs)

### Sub-scenario 3.1: `enclosure_vs_occlusion_proximity` (5 pairs)

### C07a (`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `matched=C07d`)
- **C1:** The steel coin sits hidden behind a box; the brass coin lies inside the box. Mia picks up the box.
- **C2:** The brass coin sits hidden behind a box; the steel coin lies inside the box. Mia picks up the box.
- **T1:** The brass coin rises while the steel coin is left behind.
- **T2:** The steel coin rises while the brass coin is left behind.
- **Notes:** 20w / 20w; 11w / 11w. Exact word-bag swap (`brass` ↔ `steel`) in both contexts and 2-entity targets; distractor-first (`hidden behind` vs. `inside`); paired with `C07d`.

### C07b (`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `target_polarity=moves` | `matched=C07c,C07e`)
- **C1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.
- **C2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.
- **T1:** The key travels along.
- **T2:** The ring travels along.
- **Notes:** 18w / 18w; 4w / 4w. Exact context word-bag swap (`ring` ↔ `key`); distractor-first dissociating outside contact from true enclosure; paired with `C07c` and `C07e`.

### C07c (`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `control=target_polarity` | `target_polarity=stays` | `matched=C07b`)
- **C1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.
- **C2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.
- **T1:** The ring stays behind.
- **T2:** The key stays behind.
- **Notes:** 18w / 18w; 4w / 4w. Matched `target_polarity` twin of `C07b`, querying which item stays behind on identical contexts.

### C07d (`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=competing_contact` | `control=clause_order` | `clause_order=inside_first` | `matched=C07a`)
- **C1:** The brass coin lies inside a box; the steel coin sits hidden behind the box. Mia picks up the box.
- **C2:** The steel coin lies inside a box; the brass coin sits hidden behind the box. Mia picks up the box.
- **T1:** The brass coin rises while the steel coin is left behind.
- **T2:** The steel coin rises while the brass coin is left behind.
- **Notes:** 20w / 20w; 11w / 11w. Matched `clause_order` (`inside_first`) twin of `C07a` with identical word bag and targets.

### C07e (`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | `role_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `matched=C07b`)
- **C1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.
- **C2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.
- **T1:** The key travels along.
- **T2:** The key stays behind.
- **Notes:** 18w / 18w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C07b`, holding `key` fixed and flipping its outcome.

### Sub-scenario 3.2: `depth_vs_lid_alignment` (7 pairs)

### C08a (`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=aligned` | `matched=C08b`)
- **C1:** A deep sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **C2:** A shallow open jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **T1:** The marbles stay inside.
- **T2:** The marbles fall out.
- **Notes:** 16w / 16w; 4w / 4w. Aligned half of matched 1-jar competing-cue pair (`deep` agrees with `sealed` / retention).

### C08b (`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `target_form=affirmative` | `matched=C08a,C08d,C08e`)
- **C1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **C2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **T1:** The marbles stay inside.
- **T2:** The marbles fall out.
- **Notes:** 16w / 16w; 4w / 4w. Conflicting twin of `C08a`: flips only `deep` ↔ `shallow` (`shallow sealed` retains; `deep open` spills); paired with `C08d` and `C08e`.

### C08c (`depth_vs_lid_alignment` | `tins_depth_lid_swap` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `clause_order=distractor_first` | `target_polarity=spills` | `matched=C08f,C08g`)
- **C1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.
- **C2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.
- **T1:** Nuts spill from the olive tin.
- **T2:** Nuts spill from the gold tin.
- **Notes:** 17w / 17w; 6w / 6w. Exact context word-bag swap (`olive` ↔ `gold`) crossing container depth against lid closure; paired with `C08f` and `C08g`.

### C08d (`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | `state_swap__target_negation` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=target_negation` | `target_form=negated` | `matched=C08b`)
- **C1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **C2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **T1:** The marbles do not fall out.
- **T2:** The marbles fall out.
- **Notes:** 16w / 16w; 6w / 4w. Matched `target_negation` twin of `C08b` (`do not fall out` vs. `stay inside`), holding contexts fixed.

### C08e (`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=target_synonym` | `matched=C08b`)
- **C1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **C2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.
- **T1:** The marbles remain inside.
- **T2:** The marbles spill out.
- **Notes:** 16w / 16w; 4w / 4w. Matched `target_synonym` twin of `C08b` (`remain inside` / `spill out` vs. `stay inside` / `fall out`), holding contexts fixed.

### C08f (`depth_vs_lid_alignment` | `tins_depth_lid_swap` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `clause_order=distractor_first` | `control=target_polarity` | `target_polarity=retains` | `matched=C08c`)
- **C1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.
- **C2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.
- **T1:** Nuts stay in the gold tin.
- **T2:** Nuts stay in the olive tin.
- **Notes:** 17w / 17w; 6w / 6w. Matched `target_polarity` twin of `C08c`, querying which tin retains nuts on identical contexts.

### C08g (`depth_vs_lid_alignment` | `tins_depth_lid_swap` | `role_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `clause_order=distractor_first` | `matched=C08c`)
- **C1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.
- **C2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.
- **T1:** Nuts spill from the olive tin.
- **T2:** Nuts stay in the olive tin.
- **Notes:** 17w / 17w; 6w / 6w. Matched `(ctx_wb, tgt_concept)` twin of `C08c`, holding `olive tin` fixed and flipping its outcome.

### Sub-scenario 3.3: `size_vs_bottom_alignment` (4 pairs)

### C09a (`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=aligned` | `matched=C09b`)
- **C1:** A ball sits inside a big solid-bottom bin on the floor. Leo lifts the bin straight up.
- **C2:** A ball sits inside a small bottomless bin on the floor. Leo lifts the bin straight up.
- **T1:** The ball rises too.
- **T2:** The ball stays down.
- **Notes:** 17w / 17w; 4w / 4w. Aligned half of matched 1-bin competing-cue pair (`big` agrees with `solid-bottom` / carrying).

### C09b (`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `matched=C09a,C09d`)
- **C1:** A ball sits inside a small solid-bottom bin on the floor. Leo lifts the bin straight up.
- **C2:** A ball sits inside a big bottomless bin on the floor. Leo lifts the bin straight up.
- **T1:** The ball rises too.
- **T2:** The ball stays down.
- **Notes:** 17w / 17w; 4w / 4w. Conflicting twin of `C09a`: flips only `big` ↔ `small` (`small solid-bottom` carries; `big bottomless` leaves behind); paired with `C09d`.

### C09c (`size_vs_bottom_alignment` | `desk_box_vs_bowl_apple` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions`)
- **C1:** An apple sits inside a small closed-bottom bowl on a desk. Mia lifts the bowl straight up.
- **C2:** An apple sits inside a big box missing its bottom on a desk. Mia lifts the box straight up.
- **T1:** The apple rises too.
- **T2:** The apple remains on the desk.
- **Notes:** 17w / 19w; 4w / 6w. Clean 1-object conflicting contrast in an office scene: the small closed-bottom bowl lifts the apple while the big box missing its bottom leaves it behind.

### C09d (`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=context_synonym` | `matched=C09b`)
- **C1:** A ball sits inside a small solid-bottom bin on the floor. Leo raises the bin straight up.
- **C2:** A ball sits inside a big open-bottom bin on the floor. Leo raises the bin straight up.
- **T1:** The ball rises too.
- **T2:** The ball stays down.
- **Notes:** 17w / 17w; 4w / 4w. Matched `context_synonym` twin of `C09b` (`raises` / `open-bottom` vs. `lifts` / `bottomless`), holding targets fixed.
