# Attachment and contact family draft — v0.1 (66 pairs)

Unscored design draft for `attachment_and_contact`, one of four planned families in the `support_and_coupling` category (`gravity_support`, `stability_and_balance`, `attachment_and_contact`, `containment_transport`).

- **Weighting:** `category (support_and_coupling) → family (attachment_and_contact, 1/4) → skill_id (1/3 each) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step mechanical cohesion and fastening vs. mere spatial contact/proximity across everyday rigid and flexible couplings, including hanging/hooks and crossed-cue contact dissociation (≤ 3 entities per scene; zero multi-hop chain transitivity; zero ambiguous bare `"loose"`; includes explicit context-negation and matched target-negation controls).
- **Length caps:** Contexts `<= 20` words (all authored items 12–20w, `|C1 - C2| <= 2`); targets `<= 12` words (all 4–12w, `|T1 - T2| <= 2`).
- **Inventory:** 3 skills, 12 balanced sub-scenarios (`subscenario_id`), 66 minimal pairs (32 core + 34 linguistic/negation/target-contrast controls across `context_voice`, `action_order`, `clause_order`, `target_polarity`, `synonym_predicate`, `context_synonym`, `target_synonym`, `context_negation`, `target_negation`, `tense`, `target_contrast`, and `exact_target_swap`).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Sub-scenario share of skill | IDs | Pairs |
| --- | --- | ---: | --- | ---: |
| `direct_attachment_vs_contact` | `surface_bond_vs_touch`, `clip_staple_vs_separate`, `rigid_connector_vs_separate`, `flexible_link_vs_untied` | 1/4 each | `A01a–A04e` | 26 |
| `attachment_against_gravity` | `inverted_surface`, `steeply_tilted_surface`, `underside_mount`, `vertical_wall_mount`, `hanging_suspension` | 1/5 each | `A05a–A09d` | 25 |
| `contact_vs_attachment_dissociation` | `side_touch_vs_fastener`, `side_touch_vs_flexible_link`, `proximity_vs_link_alignment` | 1/3 each | `A10a–A12e` | 15 |
| **Total** | **12 sub-scenarios** | | | **66** |

---

## Skill 1: `direct_attachment_vs_contact` (`A01a–A04e`, 4 sub-scenarios, 26 pairs)

### Sub-scenario 1.1: `surface_bond_vs_touch` (8 pairs)

### A01a (`surface_bond_vs_touch` | `tiles_glued_vs_touching` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=A01d,A01h`)
- **C1:** On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.
- **C2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.
- **T1:** The blue tile rises too.
- **T2:** The blue tile stays down.
- **Notes:** 20w / 19w; 5w / 5w. `edge to edge` prevents vertical stacking; vertical lift prevents horizontal pushing; paired with `A01d` and `A01h`.

### A01b (`surface_bond_vs_touch` | `poster_chart_taped_vs_touching` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=A01g`)
- **C1:** A poster and a chart lie flat, taped together along one edge. Sam drags the poster away.
- **C2:** A poster and a chart lie flat, merely touching along one edge. Sam drags the poster away.
- **T1:** The chart slides along.
- **T2:** The chart stays behind.
- **Notes:** 17w / 17w; 4w / 4w. Tape joins the poster to the chart in the first context. See `A01g` for the passive version.

### A01c (`surface_bond_vs_touch` | `adjacent_boxes_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** When Sam picks up one of two adjacent boxes, the other box rises with it.
- **C2:** When Sam picks up one of two adjacent boxes, the other box stays on the floor.
- **T1:** The two boxes are joined together.
- **T2:** The two boxes are separate.
- **Notes:** 15w / 16w; 6w / 5w. Reverse diagnostic; `When`-clause syntax; `adjacent` + `on the floor` rules out stacking.

### A01d (`surface_bond_vs_touch` | `tiles_glued_vs_touching` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=synonym_predicate` | `matched=A01a`)
- **C1:** On a table, the red and blue craft tiles are firmly bonded edge to edge. Mia lifts the red tile.
- **C2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.
- **T1:** The blue tile rises too.
- **T2:** The blue tile stays down.
- **Notes:** 20w / 19w; 5w / 5w. Matched `synonym_predicate` twin of `A01a` isolating `bonded` vs. `glued`.

### A01e (`surface_bond_vs_touch` | `adjacent_boxes_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** When Sam picks up one of two adjacent boxes, the other box rises with it.
- **C2:** When Sam picks up one of two adjacent boxes, the other box does not rise.
- **T1:** The two boxes are joined together.
- **T2:** The two boxes are separate.
- **Notes:** 15w / 15w; 6w / 5w. Reverse diagnostic with explicit context negation (`rises with it` ↔ `does not rise`) and affirmative targets.

### A01f (`surface_bond_vs_touch` | `mat_cards_taped_swap` | `role_swap__variable_swap` | `forward` | `physical_relation`)
- **C1:** The oak card is taped to a mat's edge; the pine card touches its other edge. Mia lifts the mat.
- **C2:** The pine card is taped to a mat's edge; the oak card touches its other edge. Mia lifts the mat.
- **T1:** The oak card rises while the pine card stays down.
- **T2:** The pine card rises while the oak card stays down.
- **Notes:** 20w / 20w; 10w / 10w. Exact word-bag swap (`oak` ↔ `pine`) in both contexts and 2-entity targets; closes the context word-bag gap in `surface_bond_vs_touch`.

### A01g (`surface_bond_vs_touch` | `poster_chart_taped_vs_touching` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=A01b`)
- **C1:** A poster and a chart lie flat, taped together along one edge. The poster is dragged away by Sam.
- **C2:** A poster and a chart lie flat, merely touching along one edge. The poster is dragged away by Sam.
- **T1:** The chart slides along.
- **T2:** The chart stays behind.
- **Notes:** 19w / 19w; 4w / 4w. Passive version of `A01b` with the same targets.

### A01h (`surface_bond_vs_touch` | `tiles_glued_vs_touching` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=A01a`)
- **C1:** On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.
- **C2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.
- **T1:** The blue tile lifts off too.
- **T2:** The blue tile stays on the table.
- **Notes:** 20w / 19w; 6w / 7w. Matched `target_synonym` twin of `A01a` (`lifts off too` / `stays on the table` vs. `rises too` / `stays down`), holding contexts fixed.

### Sub-scenario 1.2: `clip_staple_vs_separate` (7 pairs)

### A02a (`clip_staple_vs_separate` | `note_clipped_vs_unclipped` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=A02c`)
- **C1:** The note is clipped to the folder. Dan picks up the folder.
- **C2:** The note sits unclipped beside the folder. Dan picks up the folder.
- **T1:** The note rises too.
- **T2:** The note stays down.
- **Notes:** 12w / 12w; 4w / 4w. Ultra-short 1-on-1 contrast; `beside` rules out resting on top of the folder; active baseline paired with `A02c`.

### A02b (`clip_staple_vs_separate` | `receipt_stapled_vs_separate` | `state_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=A02d`)
- **C1:** The receipt is stapled to the envelope. Ana carries the envelope away.
- **C2:** The receipt lies unstapled beside the envelope. Ana carries the envelope away.
- **T1:** The receipt comes along.
- **T2:** The receipt stays behind.
- **Notes:** 12w / 12w; 4w / 4w. Everyday paper fastening (`stapled` vs. `unstapled`) + carrying action; affirmative-target baseline paired with `A02d`.

### A02c (`clip_staple_vs_separate` | `note_clipped_vs_unclipped` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=A02a`)
- **C1:** The note is clipped to the folder. The folder is picked up by Dan.
- **C2:** The note sits unclipped beside the folder. The folder is picked up by Dan.
- **T1:** The note rises too.
- **T2:** The note stays down.
- **Notes:** 14w / 14w; 4w / 4w. Matched passive-voice twin of `A02a`, holding targets fixed.

### A02d (`clip_staple_vs_separate` | `receipt_stapled_vs_separate` | `state_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=A02b`)
- **C1:** The receipt is stapled to the envelope. Ana carries the envelope away.
- **C2:** The receipt lies unstapled beside the envelope. Ana carries the envelope away.
- **T1:** The receipt comes along.
- **T2:** The receipt does not come along.
- **Notes:** 12w / 12w; 4w / 6w. Matched `target_negation` twin of `A02b` (`does not come along` vs. `stays behind`), holding contexts fixed.

### A02e (`clip_staple_vs_separate` | `binder_tickets_clipped_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first`)
- **C1:** The yellow ticket lies unclipped beside the binder; the green ticket is clipped to the binder. Dan lifts the binder.
- **C2:** The green ticket lies unclipped beside the binder; the yellow ticket is clipped to the binder. Dan lifts the binder.
- **T1:** The green ticket rises while the yellow ticket stays down.
- **T2:** The yellow ticket rises while the green ticket stays down.
- **Notes:** 20w / 20w; 10w / 10w. Exact word-bag swap (`green` ↔ `yellow`) in both contexts and 2-entity targets; distractor-first baseline order closing the word-bag gap in `clip_staple_vs_separate`.

### A02f (`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `tense=present` | `matched=A02g`)
- **C1:** The tan tag lies beside the suitcase; the navy tag is buckled to its handle. Cora wheels the suitcase away.
- **C2:** The navy tag lies beside the suitcase; the tan tag is buckled to its handle. Cora wheels the suitcase away.
- **T1:** The navy tag travels along while the tan tag is left behind.
- **T2:** The tan tag travels along while the navy tag is left behind.
- **Notes:** 20w / 20w; 12w / 12w. Exact word-bag swap (`tan` ↔ `navy`) in both contexts and 2-entity targets; fresh everyday fastener (`buckled`), action (`wheels`), and outcomes (`travels along` / `is left behind`); present-tense baseline paired with `A02g`.

### A02g (`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=tense` | `tense=past` | `matched=A02f`)
- **C1:** The tan tag lay beside the suitcase; the navy tag was buckled to its handle. Cora wheeled the suitcase away.
- **C2:** The navy tag lay beside the suitcase; the tan tag was buckled to its handle. Cora wheeled the suitcase away.
- **T1:** The navy tag traveled along while the tan tag was left behind.
- **T2:** The tan tag traveled along while the navy tag was left behind.
- **Notes:** 20w / 20w; 12w / 12w. Matched past-tense narrative twin of `A02f`, preserving exact word-bag swaps in contexts and 2-entity targets.

### Sub-scenario 1.3: `rigid_connector_vs_separate` (6 pairs)

### A03a (`rigid_connector_vs_separate` | `bike_trailer_tow_bar` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=A03d`)
- **C1:** A tow bar hitches the trailer behind the bike. Eva rides the bike forward.
- **C2:** The trailer stands unhitched right behind the bike. Eva rides the bike forward.
- **T1:** The trailer rolls forward.
- **T2:** The trailer stays still.
- **Notes:** 14w / 13w; 4w / 4w. Rigid zero-slack connector (`tow bar`); wheeled trailer avoids floor-friction ambiguity; paired with `A03d`.

### A03b (`rigid_connector_vs_separate` | `train_coupler_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `target_polarity=moves` | `matched=A03c,A03f`)
- **C1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.
- **C2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.
- **T1:** The boxcar rolls along.
- **T2:** The caboose rolls along.
- **Notes:** 16w / 16w; 4w / 4w. Exact word-bag entity swap in contexts (`boxcar` ↔ `caboose`); distractor-first baseline clause order; paired with `A03c` and `A03f`.

### A03c (`rigid_connector_vs_separate` | `train_coupler_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=A03b`)
- **C1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.
- **C2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.
- **T1:** The boxcar rolls along.
- **T2:** The boxcar stays still.
- **Notes:** 16w / 16w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A03b`, holding `boxcar` fixed and flipping its physical outcome.

### A03d (`rigid_connector_vs_separate` | `bike_trailer_tow_bar` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=A03a`)
- **C1:** A tow bar hitches the trailer behind the bike. Eva rides the bike forward.
- **C2:** The trailer stands unhitched right behind the bike. Eva rides the bike forward.
- **T1:** The trailer follows along.
- **T2:** The trailer remains stationary.
- **Notes:** 14w / 13w; 4w / 4w. Matched `target_synonym` twin of `A03a` (`follows along` / `remains stationary` vs. `rolls forward` / `stays still`), holding contexts fixed.

### A03e (`rigid_connector_vs_separate` | `wagon_hitch_negation` | `negation__concept_swap` | `forward` | `physical_relation` | `control=context_negation`)
- **C1:** A wagon stands behind a tractor with its tow bar latched on. Ben drives the tractor forward.
- **C2:** A wagon stands behind a tractor with its tow bar not latched on. Ben drives the tractor forward.
- **T1:** The wagon rolls forward.
- **T2:** The wagon stays behind.
- **Notes:** 17w / 18w; 4w / 4w. Explicit 1-word context negation (`latched on` ↔ `not latched on`) on a distinct farm-tractor scene.

### A03f (`rigid_connector_vs_separate` | `train_coupler_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=target_polarity` | `target_polarity=stays` | `matched=A03b`)
- **C1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.
- **C2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.
- **T1:** The caboose stays still.
- **T2:** The boxcar stays still.
- **Notes:** 16w / 16w; 4w / 4w. Matched `target_polarity` twin of `A03b`, querying which car stays behind on identical contexts.

### Sub-scenario 1.4: `flexible_link_vs_untied` (5 pairs)

### A04a (`flexible_link_vs_untied` | `boats_tight_rope` | `state_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=A04b,A04e`)
- **C1:** A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.
- **C2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.
- **T1:** The rowboat moves forward.
- **T2:** The rowboat stays behind.
- **Notes:** 14w / 14w; 4w / 4w. High-frequency `tight rope` baseline paired with `A04b` and `A04e`; `stays behind` avoids wake-bobbing ambiguity.

### A04b (`flexible_link_vs_untied` | `boats_tight_rope` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=synonym_predicate` | `matched=A04a`)
- **C1:** A taut rope links the rowboat behind the motorboat. Mia steers the motorboat forward.
- **C2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.
- **T1:** The rowboat moves forward.
- **T2:** The rowboat stays behind.
- **Notes:** 14w / 14w; 4w / 4w. Matched `synonym_predicate` twin of `A04a` isolating the single predicate `taut` vs. `tight`.

### A04c (`flexible_link_vs_untied` | `skier_strap_sled_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=A04d`)
- **C1:** The cobalt sled sits apart; a tight strap links the amber sled to Ben's pack. Ben skis forward.
- **C2:** The amber sled sits apart; a tight strap links the cobalt sled to Ben's pack. Ben skis forward.
- **T1:** The amber sled slides along.
- **T2:** The cobalt sled slides along.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and targets; distractor-first baseline clause order in an outdoor winter scene; paired with `A04d`.

### A04d (`flexible_link_vs_untied` | `skier_strap_sled_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=context_synonym` | `matched=A04c`)
- **C1:** The cobalt sled sits apart; a tight strap tethers the amber sled to Ben's pack. Ben skis forward.
- **C2:** The amber sled sits apart; a tight strap tethers the cobalt sled to Ben's pack. Ben skis forward.
- **T1:** The amber sled slides along.
- **T2:** The cobalt sled slides along.
- **Notes:** 18w / 18w; 5w / 5w. Matched `context_synonym` twin of `A04c` isolating `tethers` vs. `links`, holding targets fixed.

### A04e (`flexible_link_vs_untied` | `boats_tight_rope` | `state_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=A04a`)
- **C1:** A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.
- **C2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.
- **T1:** The rowboat moves forward.
- **T2:** The rowboat does not move.
- **Notes:** 14w / 14w; 4w / 5w. Matched `target_negation` twin of `A04a` (`does not move` vs. `stays behind`), holding contexts fixed.

---

## Skill 2: `attachment_against_gravity` (`A05a–A09d`, 5 sub-scenarios, 25 pairs)

### Sub-scenario 2.1: `inverted_surface` (7 pairs)

### A05a (`inverted_surface` | `craft_board_glued_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `matched=A05f,A05g`)
- **C1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.
- **C2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.
- **T1:** The bead falls off.
- **T2:** The button falls off.
- **Notes:** 15w / 15w; 4w / 4w. Exact word-bag entity swap in contexts; action-first syntax; paired with `A05f` and `A05g`.

### A05b (`inverted_surface` | `cutting_board_taped` | `state_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=A05e`)
- **C1:** A photo is taped to a cutting board. Ben lifts the board and turns it face down.
- **C2:** A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.
- **T1:** The photo stays on.
- **T2:** The photo falls off.
- **Notes:** 17w / 17w; 4w / 4w. Everyday `taped` vs. `untaped` contrast; `lifts the board` guarantees midair inversion so the untaped photo falls off; affirmative-target baseline paired with `A05e`.

### A05c (`inverted_surface` | `craft_board_reverse` | `outcome_swap__variable_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** When Ana flips the craft board over, the button stays on and the bead drops off.
- **C2:** When Ana flips the craft board over, the bead stays on and the button drops off.
- **T1:** The button is attached to the board.
- **T2:** The bead is attached to the board.
- **Notes:** 16w / 16w; 7w / 7w. Reverse diagnostic; exact word-bag swap in both contexts and targets.

### A05d (`inverted_surface` | `cutting_board_taped` | `negation__concept_swap` | `forward` | `physical_relation` | `control=context_negation`)
- **C1:** A photo lies on a cutting board and is taped down. Ben lifts and flips the board.
- **C2:** A photo lies on a cutting board and is not taped down. Ben lifts and flips the board.
- **T1:** The photo stays on.
- **T2:** The photo falls off.
- **Notes:** 17w / 18w; 4w / 4w. Explicit 1-word context negation (`is taped down` ↔ `is not taped down`) with affirmative targets.

### A05e (`inverted_surface` | `cutting_board_taped` | `state_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=A05b`)
- **C1:** A photo is taped to a cutting board. Ben lifts the board and turns it face down.
- **C2:** A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.
- **T1:** The photo does not fall off.
- **T2:** The photo falls off.
- **Notes:** 17w / 17w; 6w / 4w. Matched `target_negation` twin of `A05b` (`does not fall off` vs. `stays on`), holding contexts fixed.

### A05f (`inverted_surface` | `craft_board_glued_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `matched=A05a`)
- **C1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.
- **C2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.
- **T1:** The bead falls off.
- **T2:** The bead stays on.
- **Notes:** 15w / 15w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A05a`, holding `bead` fixed and flipping its outcome.

### A05g (`inverted_surface` | `craft_board_glued_swap` | `role_swap__exact_target_swap` | `forward` | `physical_relation` | `matched=A05a`)
- **C1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.
- **C2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.
- **T1:** The button stays on while the bead falls off.
- **T2:** The bead stays on while the button falls off.
- **Notes:** 15w / 15w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `A05a` (`button` ↔ `bead`), holding contexts fixed.

### Sub-scenario 2.2: `steeply_tilted_surface` (5 pairs)

### A06a (`steeply_tilted_surface` | `tray_clamped_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=unattached_first` | `target_polarity=slides` | `matched=A06e`)
- **C1:** Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.
- **C2:** Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.
- **T1:** The cup slides off.
- **T2:** The bowl slides off.
- **Notes:** 14w / 14w; 4w / 4w. Exact word-bag swap in both contexts and targets; unattached-first baseline clause order with unambiguous steep tilt; paired with `A06e`.

### A06b (`steeply_tilted_surface` | `sled_strapped_upright` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=A06c`)
- **C1:** A cooler is strapped tight to a smooth sled. Mia stands the sled on end.
- **C2:** A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.
- **T1:** The cooler stays put.
- **T2:** The cooler slides off.
- **Notes:** 15w / 14w; 4w / 4w. Everyday `strapped tight` vs. `unstrapped` when standing a smooth sled on end; paired with `A06c`.

### A06c (`steeply_tilted_surface` | `sled_strapped_upright` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=A06b`)
- **C1:** A cooler is strapped tight to a smooth sled. Mia stands the sled on end.
- **C2:** A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.
- **T1:** The cooler holds its place.
- **T2:** The cooler tumbles off.
- **Notes:** 15w / 14w; 5w / 4w. Matched `target_synonym` twin of `A06b` (`holds its place` / `tumbles off` vs. `stays put` / `slides off`), holding contexts fixed.

### A06d (`steeply_tilted_surface` | `bowl_tray_clamp_negation` | `negation__concept_swap` | `forward` | `physical_relation` | `control=context_negation`)
- **C1:** A steel bowl rests on a smooth tray and is clamped down. Leo tilts the tray steeply.
- **C2:** A steel bowl rests on a smooth tray and is not clamped down. Leo tilts the tray steeply.
- **T1:** The steel bowl stays put.
- **T2:** The steel bowl slides off.
- **Notes:** 17w / 18w; 5w / 5w. Explicit 1-word context negation (`is clamped down` ↔ `is not clamped down`) on a distinct kitchen scene.

### A06e (`steeply_tilted_surface` | `tray_clamped_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=unattached_first` | `control=target_polarity` | `target_polarity=stays` | `matched=A06a`)
- **C1:** Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.
- **C2:** Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.
- **T1:** The bowl stays on the tray.
- **T2:** The cup stays on the tray.
- **Notes:** 14w / 14w; 6w / 6w. Matched `target_polarity` twin of `A06a`, querying which item remains on the tray on identical contexts.

### Sub-scenario 2.3: `underside_mount` (3 pairs)

### A07a (`underside_mount` | `cabinet_lamp_bolted` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=A07c`)
- **C1:** Mia bolts a small lamp under a kitchen cabinet, then takes her hand off the lamp.
- **C2:** Mia presses a small lamp under a kitchen cabinet, then takes her hand off the lamp.
- **T1:** The lamp stays up.
- **T2:** The lamp drops down.
- **Notes:** 16w / 16w; 4w / 4w. Explicit active agent and released object (`the lamp`); 1-word contrast (`bolts` vs. `presses`); active baseline paired with `A07c`.

### A07b (`underside_mount` | `rack_tins_underside_reverse` | `outcome_swap__variable_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** Dan releases two spice tins under a high rack. The brass tin stays up; the copper tin drops down.
- **C2:** Dan releases two spice tins under a high rack. The copper tin stays up; the brass tin drops down.
- **T1:** The brass tin is fastened to the rack.
- **T2:** The copper tin is fastened to the rack.
- **Notes:** 19w / 19w; 8w / 8w. Reverse diagnostic on underside mounting; exact word-bag swap (`brass` ↔ `copper`) in both contexts and targets.

### A07c (`underside_mount` | `cabinet_lamp_bolted` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=A07a`)
- **C1:** A small lamp is bolted under a kitchen cabinet by Mia, then released from her hand.
- **C2:** A small lamp is pressed under a kitchen cabinet by Mia, then released from her hand.
- **T1:** The lamp stays up.
- **T2:** The lamp drops down.
- **Notes:** 16w / 16w; 4w / 4w. Matched passive-voice twin of `A07a`, holding targets fixed.

### Sub-scenario 2.4: `vertical_wall_mount` (6 pairs)

### A08a (`vertical_wall_mount` | `bathroom_mirror_screwed` | `state_swap__concept_swap` | `forward` | `physical_relation` | `tense=present` | `matched=A08f`)
- **C1:** Eva screws a mirror high on the bathroom wall and takes her hands off it.
- **C2:** Eva holds a mirror high against the bathroom wall and takes her hands off it.
- **T1:** The mirror stays on the wall.
- **T2:** The mirror falls to the floor.
- **Notes:** 15w / 15w; 6w / 6w. Everyday installation scene; `high on/against` rules out floor or counter base support; present-tense baseline paired with `A08f`.

### A08b (`vertical_wall_mount` | `wall_poster_map_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `action_order=attached_first` | `matched=A08c`)
- **C1:** Leo tapes the poster high on the wall and presses the map beside it, then releases both.
- **C2:** Leo tapes the map high on the wall and presses the poster beside it, then releases both.
- **T1:** The map drops to the floor.
- **T2:** The poster drops to the floor.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap in both contexts and targets; `high on the wall` rules out base support; `attached_first` baseline paired with `A08c`.

### A08c (`vertical_wall_mount` | `wall_poster_map_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `control=action_order` | `action_order=unattached_first` | `matched=A08b`)
- **C1:** Leo presses the map high on the wall and tapes the poster beside it, then releases both.
- **C2:** Leo presses the poster high on the wall and tapes the map beside it, then releases both.
- **T1:** The map drops to the floor.
- **T2:** The poster drops to the floor.
- **Notes:** 17w / 17w; 6w / 6w. Matched `action_order` (`unattached_first`) twin of `A08b` with identical word bag and targets.

### A08d (`vertical_wall_mount` | `corkboard_flyer_pinned` | `state_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=A08e`)
- **C1:** Nia pins a flyer high on the corkboard, then takes her hand off the flyer.
- **C2:** Nia presses a flyer high against the corkboard, then takes her hand off the flyer.
- **T1:** The flyer remains in place.
- **T2:** The flyer tumbles to the floor.
- **Notes:** 15w / 15w; 5w / 6w. Everyday office fastener (`pins` vs. `presses`) with fresh outcome verbs (`remains in place` / `tumbles to the floor`); active baseline paired with `A08e`.

### A08e (`vertical_wall_mount` | `corkboard_flyer_pinned` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=A08d`)
- **C1:** A flyer is pinned high on the corkboard by Nia, then released from her hand.
- **C2:** A flyer is pressed high against the corkboard by Nia, then released from her hand.
- **T1:** The flyer remains in place.
- **T2:** The flyer tumbles to the floor.
- **Notes:** 15w / 15w; 5w / 6w. Matched passive-voice twin of `A08d`, holding targets fixed on a distinct office scene.

### A08f (`vertical_wall_mount` | `bathroom_mirror_screwed` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=tense` | `tense=past` | `matched=A08a`)
- **C1:** Eva screwed a mirror high on the bathroom wall and took her hands off it.
- **C2:** Eva held a mirror high against the bathroom wall and took her hands off it.
- **T1:** The mirror stayed on the wall.
- **T2:** The mirror fell to the floor.
- **Notes:** 15w / 15w; 6w / 6w. Matched past-tense narrative twin of `A08a`.

### Sub-scenario 2.5: `hanging_suspension` (4 pairs)

### A09a (`hanging_suspension` | `wall_hook_coat_bag_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `action_order=unattached_first` | `target_polarity=falls` | `matched=A09c`)
- **C1:** Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.
- **C2:** Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.
- **T1:** The bag falls to the floor.
- **T2:** The coat falls to the floor.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap in both contexts and targets; unattached-first baseline action order; `high wall hook` rules out floor contact; paired with `A09c`.

### A09b (`hanging_suspension` | `high_peg_lantern` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=A09d`)
- **C1:** Mia hooks a lantern onto a high peg, then takes her hand off the lantern.
- **C2:** Mia holds a lantern beside a high peg, then takes her hand off the lantern.
- **T1:** The lantern stays hanging.
- **T2:** The lantern drops down.
- **Notes:** 15w / 15w; 4w / 4w. Explicit agent and released object (`the lantern`); 1-word contrast (`hooks ... onto` vs. `holds ... beside`); paired with `A09d`.

### A09c (`hanging_suspension` | `wall_hook_coat_bag_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `control=target_polarity` | `action_order=unattached_first` | `target_polarity=stays` | `matched=A09a`)
- **C1:** Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.
- **C2:** Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.
- **T1:** The coat stays on the hook.
- **T2:** The bag stays on the hook.
- **Notes:** 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `A09a`, querying which item stays hanging on identical contexts.

### A09d (`hanging_suspension` | `high_peg_lantern` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=A09b`)
- **C1:** Mia hooks a lantern onto a high peg, then takes her hand off the lantern.
- **C2:** Mia holds a lantern beside a high peg, then takes her hand off the lantern.
- **T1:** The lantern hangs steady.
- **T2:** The lantern tumbles down.
- **Notes:** 15w / 15w; 4w / 4w. Matched `target_synonym` twin of `A09b` (`hangs steady` / `tumbles down` vs. `stays hanging` / `drops down`), holding contexts fixed.

---

## Skill 3: `contact_vs_attachment_dissociation` (`A10a–A12e`, 3 sub-scenarios, 15 pairs)

### Sub-scenario 3.1: `side_touch_vs_fastener` (6 pairs)

### A10a (`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=attached_first` | `target_polarity=rises` | `matched=A10c,A10d,A10e,A10f`)
- **C1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.
- **C2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.
- **T1:** The red cube rises too.
- **T2:** The blue cube rises too.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); vertical lift rules out horizontal pushing, and side contact rules out resting on top; paired with `A10c`, `A10d`, `A10e`, and `A10f`.

### A10b (`side_touch_vs_fastener` | `toolbox_badges_touch_reverse` | `outcome_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact`)
- **C1:** Both badges touch a toolbox's side. When Sam lifts the toolbox, the gold badge rises and the silver badge stays.
- **C2:** Both badges touch a toolbox's side. When Sam lifts the toolbox, the silver badge rises and the gold badge stays.
- **T1:** The gold badge is fastened to the toolbox.
- **T2:** The silver badge is fastened to the toolbox.
- **Notes:** 20w / 20w; 8w / 8w. Reverse diagnostic in a workshop scene (`gold` ↔ `silver`); both badges touch the vertical side, so rising when lifted isolates mechanical fastening.

### A10c (`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `control=clause_order` | `clause_order=distractor_first` | `matched=A10a`)
- **C1:** The blue cube touches the box's side; a bar fastens the red cube to the box. Mia lifts the box.
- **C2:** The red cube touches the box's side; a bar fastens the blue cube to the box. Mia lifts the box.
- **T1:** The red cube rises too.
- **T2:** The blue cube rises too.
- **Notes:** 20w / 20w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `A10a` with identical word bag and targets.

### A10d (`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `control=synonym_predicate` | `matched=A10a`)
- **C1:** A bar secures the red cube to the box; the blue cube touches the box's side. Mia lifts the box.
- **C2:** A bar secures the blue cube to the box; the red cube touches the box's side. Mia lifts the box.
- **T1:** The red cube rises too.
- **T2:** The blue cube rises too.
- **Notes:** 20w / 20w; 5w / 5w. Matched `synonym_predicate` twin of `A10a` isolating `secures` vs. `fastens`.

### A10e (`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=attached_first` | `matched=A10a`)
- **C1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.
- **C2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.
- **T1:** The red cube rises too.
- **T2:** The red cube stays down.
- **Notes:** 20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` twin of `A10a`, holding `red cube` fixed and flipping its outcome.

### A10f (`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=attached_first` | `control=target_polarity` | `target_polarity=stays` | `matched=A10a`)
- **C1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.
- **C2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.
- **T1:** The blue cube stays down.
- **T2:** The red cube stays down.
- **Notes:** 20w / 20w; 5w / 5w. Matched `target_polarity` twin of `A10a`, querying which cube stays down on identical contexts.

### Sub-scenario 3.2: `side_touch_vs_flexible_link` (4 pairs)

### A11a (`side_touch_vs_flexible_link` | `kayak_rope_vs_side_touch_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `matched=A11c`)
- **C1:** The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.
- **C2:** The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.
- **T1:** The green kayak moves along.
- **T2:** The yellow kayak moves along.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`); distractor-first baseline clause order crossing direct side contact against a flexible rope link; paired with `A11c`.

### A11b (`side_touch_vs_flexible_link` | `sled_gap_cord_vs_touch` | `state_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `target_form=affirmative` | `matched=A11d`)
- **C1:** A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.
- **C2:** An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.
- **T1:** The sled moves forward.
- **T2:** The sled stays behind.
- **Notes:** 18w / 17w; 4w / 4w. Crosses wide gap + flexible link against zero-gap rear contact; driving forward away from the rear rules out pushing; affirmative-target baseline paired with `A11d`.

### A11c (`side_touch_vs_flexible_link` | `kayak_rope_vs_side_touch_swap` | `role_swap__exact_target_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `matched=A11a`)
- **C1:** The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.
- **C2:** The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.
- **T1:** The green kayak moves along while the yellow kayak stays behind.
- **T2:** The yellow kayak moves along while the green kayak stays behind.
- **Notes:** 20w / 20w; 11w / 11w. Matched 2-entity exact-word-bag target swap twin of `A11a` (`green` ↔ `yellow`), holding contexts fixed.

### A11d (`side_touch_vs_flexible_link` | `sled_gap_cord_vs_touch` | `state_swap__target_negation` | `forward` | `physical_relation` | `cue_design=competing_contact` | `control=target_negation` | `target_form=negated` | `matched=A11b`)
- **C1:** A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.
- **C2:** An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.
- **T1:** The sled moves forward.
- **T2:** The sled does not move.
- **Notes:** 18w / 17w; 4w / 5w. Matched `target_negation` twin of `A11b` (`does not move` vs. `stays behind`), holding contexts fixed.

### Sub-scenario 3.3: `proximity_vs_link_alignment` (5 pairs)

### A12a (`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=aligned` | `clause_order=attached_first` | `matched=A12b,A12d`)
- **C1:** A bar links the near tan wagon to the scooter; the far olive wagon sits aside, unlinked. Dan rides forward.
- **C2:** A bar links the near olive wagon to the scooter; the far tan wagon sits aside, unlinked. Dan rides forward.
- **T1:** The tan wagon rolls along.
- **T2:** The olive wagon rolls along.
- **Notes:** 20w / 20w; 5w / 5w. Aligned half of matched competing-cue pair (the nearer wagon is mechanically linked); `sits aside` keeps the unlinked wagon clear of the scooter's path.

### A12b (`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=conflicting` | `clause_order=attached_first` | `matched=A12a,A12c,A12e`)
- **C1:** A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.
- **C2:** A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.
- **T1:** The tan wagon rolls along.
- **T2:** The olive wagon rolls along.
- **Notes:** 20w / 20w; 5w / 5w. Conflicting twin of `A12a`: flips only `near` ↔ `far` across the identical word bag and targets; paired with `A12c`.

### A12c (`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=conflicting` | `matched=A12b`)
- **C1:** A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.
- **C2:** A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.
- **T1:** The tan wagon rolls along.
- **T2:** The tan wagon stays still.
- **Notes:** 20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` conflicting twin of `A12b`, holding `tan wagon` fixed and flipping its outcome (mirrors `S12j`/`S12k`).

### A12d (`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=aligned` | `control=clause_order` | `clause_order=distractor_first` | `matched=A12a,A12e`)
- **C1:** The far olive wagon sits aside, unlinked. A bar links the near tan wagon to the scooter. Dan rides forward.
- **C2:** The far tan wagon sits aside, unlinked. A bar links the near olive wagon to the scooter. Dan rides forward.
- **T1:** The tan wagon rolls along.
- **T2:** The olive wagon rolls along.
- **Notes:** 20w / 20w; 5w / 5w. The unlinked wagon comes first. The near wagon moves as in `A12a`. Compare `A12e` for the opposite distance cue.

### A12e (`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | `role_swap__variable_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=clause_order` | `clause_order=distractor_first` | `matched=A12b,A12d`)
- **C1:** The near olive wagon sits aside, unlinked. A bar links the far tan wagon to the scooter. Dan rides forward.
- **C2:** The near tan wagon sits aside, unlinked. A bar links the far olive wagon to the scooter. Dan rides forward.
- **T1:** The tan wagon rolls along.
- **T2:** The olive wagon rolls along.
- **Notes:** 20w / 20w; 5w / 5w. The unlinked wagon comes first. The far wagon moves as in `A12b`. Only near and far trade places relative to `A12d`.
