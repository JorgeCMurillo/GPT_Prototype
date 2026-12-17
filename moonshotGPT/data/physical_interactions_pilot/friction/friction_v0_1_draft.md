# Friction family draft — v0.3 (147 pairs: 72 core + 75 matched controls)

Source draft for `friction`, Family 3 of 5 families in the `physical_interactions_pilot` domain (`applied_forces`, `collisions_and_reciprocity`, `friction`, `thermal_interactions`, `attraction_and_repulsion`).

- **Weighting:** `domain (physical_interactions) → family (friction, 1/5) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step qualitative **static and kinetic friction** for everyday objects sliding, gripping, slipping, or rolling across surfaces (floors, ramps, roads, shoes/tires, kitchen jars/counters, ice/wet tiles, carpets, sandpaper, grass).
- **Explicit boundary exclusions:**
  - **No frictionless/uniform-surface push-magnitude or inertia contrasts** → covered in Family 1 (`applied_forces`).
  - **No two-body impacts, recoil, or impact-duration cushioning** → covered in Family 2 (`collisions_and_reciprocity`).
  - **No frictional heating / warming from rubbing** → deferred to Family 4 (`thermal_interactions`) so Family 3 stays purely mechanical (grip, slip, drag, stopping).
  - **No magnetic adhesion** → deferred to Family 5 (`attraction_and_repulsion`).
  - **No tipping/overhang geometry or support stability** → covered in `physical_relations_pilot`.
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`; directions are expressed directly relative to motion or the acting surface (`forward`, `backward`, `up`, `down`).
- **Scene minimalism & length caps:** The grip comparisons test one object on two successive surfaces. Other core baselines and `reverse_diagnostic`s use **1 object + 1 surface** (with at most 1 actor when pushing/flicking, never extra bystanders or side props); a 2nd object/surface is added only when structurally required for exact word-bag `variable_swap` binding controls or `cue_alignment` comparative dissociations. Contexts `<= 20` words (`|C1 - C2| <= 2`, aiming for uncluttered 8–14w contrasts); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas; natural negative context phrasing allowed where idiomatic (never paired with `target_form=negated` to avoid negation-matching shortcuts); 1-step; see the pair-level review labels.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with matched exact word-bag `variable_swap` binding controls, `reverse_diagnostic` pairs, and `cue_alignment` dissociation grids, mixing everyday friction language (`grips`, `slips`, `drags`, `skids`, `coasts`) with explicit friction wording paired via `target_synonym`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `kinetic_friction_and_stopping` | `surface_roughness_drag`, `lubrication_and_surface_films`, `reverse_sliding_surface_inference` | Drafted | `FR01a–FR03i` | 28 *(15 core + 13 ctrl)* |
| `static_friction_and_grip` | `starting_threshold_roughness`, `slope_slip_vs_hold`, `traction_and_hand_grip`, `reverse_grip_inference` | Drafted | `FR04a–FR07g` | 34 *(18 core + 16 ctrl)* |
| `load_and_rolling_vs_sliding` | `load_and_normal_force`, `rolling_vs_sliding`, `reverse_load_or_rolling_inference` | Drafted | `FR08a–FR10h` | 26 *(13 core + 13 ctrl)* |
| `friction_direction_and_opposition` | `opposing_sliding_motion`, `opposing_attempted_slip`, `braking_and_propulsion_traction`, `moving_surface_friction` | Drafted | `FR11a–FR13h`, `FR17a–d` | 29 *(13 core + 16 ctrl)* |
| `friction_dissociation` | `slope_slip_mass_invariance`, `contact_area_vs_load`, `traction_vs_drag_direction` | Drafted | `FR14a–FR16j` | 30 *(13 core + 17 ctrl)* |
| **Total** | **17 sub-scenarios** | | | **147 *(72 core + 75 ctrl)*** |

The additional mention-order controls are `FR15i`, `FR15j`, `FR16i`, `FR16j`. They share their parent scenes’ weights.

## Base matched linguistic & wording control slices (71 pairs, including 6 new comparisons)

- `FR04h–k` cross the starting surface with the wording of the grip comparison.
- `FR17a–d` cross travel direction with which speed is described first. The IDs preserve the original FR14–FR16 numbering.

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, or skill weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `slope_slip_mass_invariance`):**
  - Aligned, slipping block first: `FR14a` | Aligned, slipping block second: `FR14e`
  - Conflicting, slipping block first: `FR14b` | Conflicting, slipping block second: `FR14f`
- **`cue_alignment` (`aligned` ↔ `conflicting` on identical targets):** `FR15a↔FR15b` (`contact_area_vs_load`), `FR16a↔FR16b` (`traction_vs_drag_direction`)
- **`mention_order` / `clause_order` (10 matched pairs, 2 per skill):** `FR01e↔FR01f`, `FR03e↔FR03g`, `FR04d↔FR04e`, `FR07d↔FR07e`, `FR08d↔FR08e`, `FR10d↔FR10f`, `FR11d↔FR11e`, `FR13d↔FR13e`, `FR14a↔FR14e`, `FR14b↔FR14f`
- **`target_polarity` (`primary` ↔ `converse`, 10 matched pairs, 2 per skill):** `FR02e↔FR02g`, `FR03e↔FR03i`, `FR05e↔FR05f`, `FR06d↔FR06e`, `FR09e↔FR09g`, `FR10d↔FR10h`, `FR12d↔FR12h`, `FR13d↔FR13g`, `FR14b↔FR14g`, `FR15b↔FR15f`
- **`context_voice` (`active` ↔ `passive`, 5 matched pairs, 1 per skill):** `FR02a↔FR02f`, `FR06b↔FR06g`, `FR09a↔FR09f`, `FR12a↔FR12e`, `FR15c↔FR15e`
- **`synonym_predicate` (10 matched pairs, 2 per skill):** `FR01a↔FR01g`, `FR02a↔FR02h`, `FR04a↔FR04f`, `FR05b↔FR05g`, `FR08b↔FR08f`, `FR10b↔FR10g`, `FR11a↔FR11f`, `FR12b↔FR12g`, `FR15c↔FR15g`, `FR16c↔FR16e`
- **`target_synonym` (10 matched pairs, 2 per skill):** `FR01b↔FR01h`, `FR03a↔FR03h`, `FR04b↔FR04g`, `FR06a↔FR06f`, `FR08a↔FR08g`, `FR09d↔FR09h`, `FR11a↔FR11g`, `FR12a↔FR12f`, `FR14c↔FR14i`, `FR16d↔FR16f`
- **`target_form` (`affirmative` ↔ `negated`, 10 matched pairs, 2 per skill):** `FR01a↔FR01i`, `FR02c↔FR02i`, `FR05a↔FR05h`, `FR07a↔FR07f`, `FR08b↔FR08h`, `FR09d↔FR09i`, `FR11a↔FR11h`, `FR13a↔FR13h`, `FR14c↔FR14h`, `FR16c↔FR16g`
- **`tense` (`present` ↔ `past`, 10 matched pairs, 2 per skill):** `FR01c↔FR01j`, `FR03c↔FR03f`, `FR05d↔FR05i`, `FR07b↔FR07g`, `FR09c↔FR09j`, `FR10c↔FR10e`, `FR11b↔FR11i`, `FR13a↔FR13f`, `FR14d↔FR14j`, `FR15d↔FR15h`

---

## Skill 1: `kinetic_friction_and_stopping` (`FR01a–FR03i`, 3 sub-scenarios, 28 pairs)

*Plain definition: Tests whether the model understands sliding drag once an object is already moving—rough or dry surfaces slow a sliding object down and stop it quickly, whereas smooth or lubricated surfaces let it coast farther and take longer to stop.*

### Sub-scenario 1.1: `surface_roughness_drag` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Rough surfaces (carpet, sandpaper, pavement, woven rug, concrete) create strong sliding drag that stops a moving object quickly, while smooth surfaces (polished tile, glass, ice, hardwood, marble) let it glide much farther.*

### FR01a (`surface_roughness_drag` | `block_carpet_vs_tile` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A wooden block slides forward across thick rough carpet.
- **C2:** A wooden block slides forward across smooth polished tile.
- **T1:** The block slows down quickly.
- **T2:** The block coasts a long way.
- **Notes:** 9w / 9w; 5w / 6w. Plain everyday lexical baseline with grounded roughness cues (`rough` ↔ `smooth`) and strictly 1 object + 1 surface.

### FR01b (`surface_roughness_drag` | `coin_sandpaper_vs_glass` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.
- **C2:** Nora flicks a flat coin across smooth glass. The coin slides forward.
- **T1:** The coin slows down sharply.
- **T2:** The coin slows down gradually.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence direct scene testing sliding drag on sandpaper vs. glass; paired with explicit friction wording in `FR01h`.

### FR01c (`surface_roughness_drag` | `sled_pavement_vs_ice` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Moving fast, a wooden sled slides onto rough dry pavement.
- **C2:** Moving fast, a wooden sled slides onto smooth clear ice.
- **T1:** The sled drags to an abrupt halt.
- **T2:** The sled glides on for a long way.
- **Notes:** 10w / 10w; 7w / 8w. Non-human outdoor scene with fronted modifier opener and zero context-word leakage into targets.

### FR01d (`surface_roughness_drag` | `basket_rug_vs_hardwood` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo shoves a laundry basket across a coarse woven rug.
- **C2:** Leo shoves a laundry basket across a smooth hardwood floor.
- **T1:** The basket drags to a quick stop.
- **T2:** The basket slides a long way.
- **Notes:** 10w / 10w; 7w / 6w. Everyday household scene moving beyond rigid tabletop blocks/pucks.

### FR01e (`surface_roughness_drag` | `blocks_brick_marble_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two matching blocks start coasting equally fast; the green crosses gritty brick and the yellow crosses smooth marble.
- **C2:** Two matching blocks start coasting equally fast; the yellow crosses gritty brick and the green crosses smooth marble.
- **T1:** The green block stops sooner.
- **T2:** The yellow block stops sooner.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap in both contexts and targets isolating surface-to-block role binding.

### FR01f (`surface_roughness_drag` | `blocks_brick_marble_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FR01e`)
- **C1:** Two matching blocks start coasting equally fast; the yellow crosses smooth marble and the green crosses gritty brick.
- **C2:** Two matching blocks start coasting equally fast; the green crosses smooth marble and the yellow crosses gritty brick.
- **T1:** The green block stops sooner.
- **T2:** The yellow block stops sooner.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `FR01e`, preserving every word while naming the queried gritty-brick block second.

### FR01g (`surface_roughness_drag` | `block_carpet_vs_tile` | `surface_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR01a`)
- **C1:** A wooden block skids forward over coarse thick carpet.
- **C2:** A wooden block skids forward over slick glossy tile.
- **T1:** The block slows down quickly.
- **T2:** The block coasts a long way.
- **Notes:** 9w / 9w; 5w / 6w. Matched context-wording synonym twin of `FR01a` (`slides across thick rough / smooth polished` ↔ `skids over coarse thick / slick glossy`), holding targets fixed.

### FR01h (`surface_roughness_drag` | `coin_sandpaper_vs_glass` | `surface_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR01b`)
- **C1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.
- **C2:** Nora flicks a flat coin across smooth glass. The coin slides forward.
- **T1:** The coin feels strong sliding friction.
- **T2:** The coin feels weak sliding friction.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym twin of `FR01b`, pairing everyday deceleration phrasing with explicit `sliding friction` phrasing.

### FR01i (`surface_roughness_drag` | `block_carpet_vs_tile` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR01a`)
- **C1:** A wooden block slides forward across thick rough carpet.
- **C2:** A wooden block slides forward across smooth polished tile.
- **T1:** The block does not coast far.
- **T2:** The block does not stop quickly.
- **Notes:** 9w / 9w; 6w / 6w. Matched negated-target twin of `FR01a`, holding contexts fixed with zero negation in the contexts.

### FR01j (`surface_roughness_drag` | `sled_pavement_vs_ice` | `surface_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR01c`)
- **C1:** Moving fast, a wooden sled slid onto rough dry pavement.
- **C2:** Moving fast, a wooden sled slid onto smooth clear ice.
- **T1:** The sled dragged to an abrupt halt.
- **T2:** The sled glided on for a long way.
- **Notes:** 10w / 10w; 7w / 8w. Matched past-tense twin of `FR01c`.

---

### Sub-scenario 1.2: `lubrication_and_surface_films` (9 pairs: 5 core + 4 ctrl; covers liquid, semi-solid, and solid lubricants)
*Plain goal: Adding a lubricating film—liquid (oil, soap, water), semi-solid (grease), or solid (wax)—between sliding surfaces reduces kinetic drag so a moving object slows less and slides much farther than on a bare or dry surface.*

### FR02a (`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `lubricant=liquid`)
- **C1:** Maya sends a heavy skillet sliding across a dry steel counter.
- **C2:** Maya sends a heavy skillet sliding across an oiled steel counter.
- **T1:** The skillet drags and stops short.
- **T2:** The skillet glides and coasts far.
- **Notes:** 11w / 11w; 6w / 6w. Liquid-lubricant (oil) everyday kitchen lexical baseline with minimal 1-word surface contrast (`dry` ↔ `oiled`).

### FR02b (`lubrication_and_surface_films` | `weight_dry_vs_greased_rail` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `lubricant=semi_solid`)
- **C1:** Moving along a rail, a metal weight hits a stretch with no grease.
- **C2:** Moving along a rail, a metal weight hits a freshly greased stretch.
- **T1:** The weight loses speed quickly.
- **T2:** The weight keeps skimming along easily.
- **Notes:** 13w / 12w; 5w / 6w. Semi-solid lubricant (grease) non-human mechanical scene with natural negative context phrasing (`with no grease`) and strictly 1 object + 1 surface.

### FR02c (`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `lubricant=solid`)
- **C1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.
- **C2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.
- **T1:** The drawer stops after a short slide.
- **T2:** The drawer glides much farther.
- **Notes:** 14w / 14w; 7w / 5w. Solid-lubricant (wax) household furniture two-sentence baseline breaking any `wet → slippery` shortcut.

### FR02d (`lubrication_and_surface_films` | `dish_dry_vs_soapy_table` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `lubricant=liquid`)
- **C1:** A ceramic dish skims fast across a table without soap.
- **C2:** A ceramic dish skims fast across a table coated in soap.
- **T1:** The dish drags to a quick stop.
- **T2:** The dish skids a long way.
- **Notes:** 10w / 11w; 7w / 6w. Everyday soapy-film kitchen scene using natural negative context phrasing (`without soap`) and varied stopping target syntax.

### FR02e (`lubrication_and_surface_films` | `boards_dry_wet_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `lubricant=liquid`)
- **C1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.
- **C2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.
- **T1:** The blue board coasts farther.
- **T2:** The red board coasts farther.
- **Notes:** 18w / 18w; 5w / 5w. Two-sentence liquid-lubricant (water) exact word-bag swap querying the second-mentioned lubricated board.

### FR02f (`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | `surface_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FR02a` | `lubricant=liquid`)
- **C1:** A heavy skillet is sent sliding across a dry steel counter by Maya.
- **C2:** A heavy skillet is sent sliding across an oiled steel counter by Maya.
- **T1:** The skillet drags and stops short.
- **T2:** The skillet glides and coasts far.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR02a`, holding targets fixed.

### FR02g (`lubrication_and_surface_films` | `boards_dry_wet_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR02e` | `lubricant=liquid`)
- **C1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.
- **C2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.
- **T1:** The red board stops sooner.
- **T2:** The blue board stops sooner.
- **Notes:** 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `FR02e`, querying the dry-surface board that stops sooner on identical contexts.

### FR02h (`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | `surface_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR02a` | `lubricant=liquid`)
- **C1:** Maya pushes a heavy skillet skimming across a bare steel counter. She lets go.
- **C2:** Maya pushes a heavy skillet skimming across an oil-coated steel counter. She lets go.
- **T1:** The skillet drags and stops short.
- **T2:** The skillet glides and coasts far.
- **Notes:** 14w / 14w; 6w / 6w. Matched within-phase context-wording synonym twin of `FR02a` (`sends ... sliding ... dry/oiled` ↔ `pushes ... skimming ... bare/oil-coated`), holding targets fixed.

### FR02i (`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR02c` | `lubricant=solid`)
- **C1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.
- **C2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.
- **T1:** The drawer does not glide far.
- **T2:** The drawer does not stop quickly.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `FR02c`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 1.3: `reverse_sliding_surface_inference` (9 pairs: 5 core + 4 ctrl)
*Plain goal: Working backward—observing how quickly a sliding object stops or how far it coasts reveals whether the surface beneath it is rough vs. smooth, bare vs. waxed, or dry vs. oiled/wet.*

### FR03a (`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A fast wooden crate slides onto a floor and stops almost immediately.
- **C2:** A fast wooden crate slides onto a floor and coasts a long way.
- **T1:** The floor surface is rough.
- **T2:** The floor surface is smooth.
- **Notes:** 12w / 13w; 5w / 5w. Single-object roughness reverse diagnostic with zero roughness or friction words in the context.

### FR03b (`reverse_sliding_surface_inference` | `puck_lane_wax_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `lubricant=solid`)
- **C1:** Sam flicks a flat puck across a wooden lane. It halts within a short stretch.
- **C2:** Sam flicks a flat puck across a wooden lane. It glides across the whole lane.
- **T1:** The wooden lane is bare.
- **T2:** The wooden lane is waxed.
- **Notes:** 15w / 15w; 5w / 5w. Two-sentence solid-lubricant reverse diagnostic inferring bare vs. waxed wood from stopping distance.

### FR03c (`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `lubricant=liquid`)
- **C1:** After a firm shove, a brass block stops short on the steel bench.
- **C2:** After a firm shove, a brass block glides far on the steel bench.
- **T1:** The steel bench is dry.
- **T2:** The steel bench is oiled.
- **Notes:** 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic with minimal 2-word outcome contrast (`stops short` ↔ `glides far`) inferring dry vs. oiled steel.

### FR03d (`reverse_sliding_surface_inference` | `mat_tarp_wet_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `lubricant=liquid`)
- **C1:** A foam mat shoots onto a vinyl tarp and stops almost right away.
- **C2:** A foam mat shoots onto a vinyl tarp and glides clear across it.
- **T1:** The vinyl tarp is dry.
- **T2:** The vinyl tarp is wet.
- **Notes:** 13w / 13w; 5w / 5w. Single-object water-film reverse diagnostic inferring dry vs. wet vinyl directly from stopping distance.

### FR03e (`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.
- **C2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.
- **T1:** The white disk's track is rougher.
- **T2:** The black disk's track is rougher.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the rougher track from shorter stopping distance.

### FR03f (`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FR03c` | `lubricant=liquid`)
- **C1:** After a firm shove, a brass block stopped short on the steel bench.
- **C2:** After a firm shove, a brass block glided far on the steel bench.
- **T1:** The steel bench was dry.
- **T2:** The steel bench was oiled.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `FR03c`.

### FR03g (`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=FR03e`)
- **C1:** Identical disks start sliding equally fast on two tracks: the black coasts far, the white stops soon.
- **C2:** Identical disks start sliding equally fast on two tracks: the white coasts far, the black stops soon.
- **T1:** The white disk's track is rougher.
- **T2:** The black disk's track is rougher.
- **Notes:** 17w / 17w; 6w / 6w. Matched clause-order twin of `FR03e`, preserving exact word bag while naming the queried rougher track second.

### FR03h (`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR03a`)
- **C1:** A fast wooden crate slides onto a floor and stops almost immediately.
- **C2:** A fast wooden crate slides onto a floor and coasts a long way.
- **T1:** The floor creates strong sliding resistance.
- **T2:** The floor creates weak sliding resistance.
- **Notes:** 12w / 13w; 6w / 6w. Matched target-synonym twin of `FR03a`, pairing everyday `rough`/`smooth` phrasing with explicit `sliding resistance` phrasing.

### FR03i (`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FR03e`)
- **C1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.
- **C2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.
- **T1:** The black disk's track is smoother.
- **T2:** The white disk's track is smoother.
- **Notes:** 17w / 17w; 6w / 6w. Matched `target_polarity` twin of `FR03e`, querying the smoother track on identical contexts.

---

## Skill 2: `static_friction_and_grip` (`FR04a–FR07g`, 4 sub-scenarios, 34 pairs)

*Plain definition: Tests whether the model understands holding grip at rest (static friction)—rough, dry, or high-grip surfaces keep a resting object stuck in place until pushed harder or tilted steeper, whereas smooth, wet, oiled, or soapy surfaces let it budge or slip easily.*

### Sub-scenario 2.1: `starting_threshold_roughness` (11 pairs: 5 core + 6 ctrl)
*Plain goal: Compare how hard it is to start the same box sliding on two level surfaces. For the repeat trials, use the same horizontal push on the same box face, starting from rest each time.*

### FR04a (`starting_threshold_roughness` | `box_concrete_vs_ice_start` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Concrete grips the box better than ice. Maya tries to slide the box on concrete.
- **C2:** Concrete grips the box better than ice. Maya tries to slide the box on ice.
- **T1:** The box needs a harder push to start sliding.
- **T2:** The box needs a gentler push to start sliding.
- **Notes:** 15w / 15w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04b (`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.
- **C2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.
- **T1:** The dresser stays in place.
- **T2:** The dresser starts sliding right away.
- **Notes:** 19w / 19w; 5w / 6w. Household furniture two-sentence baseline; paired with explicit `static friction` phrasing in `FR04g`.

### FR04c (`starting_threshold_roughness` | `ladder_base_concrete_vs_ice` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leaned against a wall, a ladder's base stands on rough concrete.
- **C2:** Leaned against a wall, a ladder's base stands on smooth ice.
- **T1:** The ladder's base holds steady in place.
- **T2:** The ladder's base slips outward easily.
- **Notes:** 11w / 11w; 7w / 6w. Fronted-modifier everyday static-grip scene contrasting rough concrete vs. smooth ice holding a leaning ladder's base against outward slip.

### FR04d (`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Identical resting crates get steadily increasing pushes, the red on coarse carpet and the blue on waxed oak.
- **C2:** Identical resting crates get steadily increasing pushes, the blue on coarse carpet and the red on waxed oak.
- **T1:** The blue crate starts sliding more easily.
- **T2:** The red crate starts sliding more easily.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap querying the second-mentioned easier-to-budge crate.

### FR04e (`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=FR04d`)
- **C1:** Identical resting crates get steadily increasing pushes, the blue on waxed oak and the red on coarse carpet.
- **C2:** Identical resting crates get steadily increasing pushes, the red on waxed oak and the blue on coarse carpet.
- **T1:** The blue crate starts sliding more easily.
- **T2:** The red crate starts sliding more easily.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `FR04d`, preserving every word while naming the queried waxed-oak crate first.

### FR04f (`starting_threshold_roughness` | `box_concrete_vs_ice_start` | `surface_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR04a`)
- **C1:** The box has more grip on concrete than on ice. Maya tries to move it on concrete.
- **C2:** The box has more grip on concrete than on ice. Maya tries to move it on ice.
- **T1:** The box needs a harder push to start sliding.
- **T2:** The box needs a gentler push to start sliding.
- **Notes:** 17w / 17w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04g (`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | `surface_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR04b`)
- **C1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.
- **C2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.
- **T1:** Strong static friction holds the dresser still.
- **T2:** Weak static friction lets the dresser budge.
- **Notes:** 19w / 19w; 7w / 7w. Matched target-synonym twin of `FR04b`, pairing everyday start-to-move phrasing with explicit `static friction` phrasing.

### FR04h (`starting_threshold_roughness` | `box_repeat_starting_push` | `surface_swap__concept_swap` | `forward` | `grid=threshold_surface_by_comparison` | `row_factor=wood` | `column_factor=better` | `tier=simple_baseline`)
- **C1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips better.
- **C2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips better.
- **T1:** This time the box stays put.
- **T2:** This time the box starts sliding.
- **Notes:** 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04i (`starting_threshold_roughness` | `box_repeat_starting_push` | `surface_swap__concept_swap` | `forward` | `grid=threshold_surface_by_comparison` | `row_factor=wood` | `column_factor=worse` | `control=comparison_wording` | `matched=FR04h`)
- **C1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips worse.
- **C2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips worse.
- **T1:** This time the box stays put.
- **T2:** This time the box starts sliding.
- **Notes:** 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04j (`starting_threshold_roughness` | `box_repeat_starting_push` | `surface_swap__concept_swap` | `forward` | `grid=threshold_surface_by_comparison` | `row_factor=tile` | `column_factor=better` | `control=surface_order` | `matched=FR04h`)
- **C1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips better.
- **C2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips better.
- **T1:** This time the box stays put.
- **T2:** This time the box starts sliding.
- **Notes:** 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04k (`starting_threshold_roughness` | `box_repeat_starting_push` | `surface_swap__concept_swap` | `forward` | `grid=threshold_surface_by_comparison` | `row_factor=tile` | `column_factor=worse` | `control=grid_combination` | `matched=FR04h`)
- **C1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips worse.
- **C2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips worse.
- **T1:** This time the box stays put.
- **T2:** This time the box starts sliding.
- **Notes:** 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

---

### Sub-scenario 2.2: `slope_slip_vs_hold` (9 pairs: 5 core + 4 ctrl)
*Plain goal: On a sloped surface, high grip or gentle tilt keeps resting objects put and lets a climber's feet hold steady going uphill, while slippery surfaces or steep tilts cause downward slipping.*

### FR05a (`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A flat wooden block rests on a tilted dry rough ramp.
- **C2:** A flat wooden block rests on a tilted smooth icy ramp.
- **T1:** The block holds its spot.
- **T2:** The block slips down the ramp.
- **Notes:** 11w / 11w; 5w / 6w. Plain everyday ramp-grip lexical baseline using a flat low-profile block so tilting tests slip rather than tipping.

### FR05b (`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | `angle_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Nora sets a flat book on a barely tilted wooden board.
- **C2:** Nora sets a flat book on a steeply tilted wooden board.
- **T1:** The book stays put on the board.
- **T2:** The book slips down the board.
- **Notes:** 11w / 11w; 7w / 6w. Fixed-surface slope-angle contrast isolating the static friction angle threshold (`barely tilted` ↔ `steeply tilted`).

### FR05c (`slope_slip_vs_hold` | `tray_grit_vs_oiled_ramp` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Set on a tilted rough grit ramp, a flat metal tray is released.
- **C2:** Set on a tilted slick oiled ramp, a flat metal tray is released.
- **T1:** The tray stays still on the ramp.
- **T2:** The tray slides down the ramp.
- **Notes:** 13w / 13w; 7w / 6w. Non-human fronted-modifier ramp scene contrasting rough grit vs. oiled metal at identical tilt.

### FR05d (`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Eli climbs up a sloped dry concrete driveway.
- **C2:** Eli climbs up a sloped icy concrete driveway.
- **T1:** Eli's shoes grip and climb steadily.
- **T2:** Eli's shoes slip backward down the slope.
- **Notes:** 8w / 8w; 6w / 7w. Active-footing uphill contrast with minimal 1-word surface swap (`dry` ↔ `icy`) showing how static grip enables climbing without slipping back.

### FR05e (`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.
- **C2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.
- **T1:** The green block stays put on its ramp.
- **T2:** The yellow block stays put on its ramp.
- **Notes:** 17w / 17w; 8w / 8w. Exact word-bag swap isolating block-to-ramp grip binding at equal slope angle.

### FR05f (`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR05e`)
- **C1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.
- **C2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.
- **T1:** The yellow block slips down its ramp.
- **T2:** The green block slips down its ramp.
- **Notes:** 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `FR05e`, querying the slipping block on identical contexts.

### FR05g (`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | `angle_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR05b`)
- **C1:** Nora places a flat book on a gently slanted wooden board.
- **C2:** Nora places a flat book on a sharply slanted wooden board.
- **T1:** The book stays put on the board.
- **T2:** The book slips down the board.
- **Notes:** 11w / 11w; 7w / 6w. Matched context-wording synonym twin of `FR05b` (`sets ... barely/steeply tilted` ↔ `places ... gently/sharply slanted`), holding targets fixed.

### FR05h (`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR05a`)
- **C1:** A flat wooden block rests on a tilted dry rough ramp.
- **C2:** A flat wooden block rests on a tilted smooth icy ramp.
- **T1:** The block does not slip down.
- **T2:** The block does not stay put.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `FR05a`, holding contexts fixed with zero negation in the contexts.

### FR05i (`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | `surface_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR05d`)
- **C1:** Eli climbed up a sloped dry concrete driveway.
- **C2:** Eli climbed up a sloped icy concrete driveway.
- **T1:** Eli's shoes gripped and climbed steadily.
- **T2:** Eli's shoes slipped backward down the slope.
- **Notes:** 8w / 8w; 6w / 7w. Matched past-tense twin of `FR05d`.

---

### Sub-scenario 2.3: `traction_and_hand_grip` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Everyday gripping relies on static friction between hands or footwear and the contacted surface—dry, chalked, or treaded contact holds objects and feet steady, while soapy, oily, or slick contact lets them slip.*

### FR06a (`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Leo twists a tight glass jar lid with dry bare hands.
- **C2:** Leo twists a tight glass jar lid with soapy wet hands.
- **T1:** The lid turns cleanly in Leo's grasp.
- **T2:** The lid slips inside Leo's grasp.
- **Notes:** 11w / 11w; 7w / 6w. Everyday kitchen hand-grip lexical baseline framed from the lid's perspective; paired with explicit `static friction` wording in `FR06f`.

### FR06b (`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Nora lifts a heavy steel bar with dry chalked hands.
- **C2:** Nora lifts a heavy steel bar with oily wet hands.
- **T1:** The steel bar stays steady in Nora's hands.
- **T2:** The steel bar slips through Nora's hands.
- **Notes:** 10w / 10w; 8w / 7w. Object-first grip scene contrasting high-grip chalked hands vs. oily hands; active-voice parent for `FR06g`.

### FR06c (`traction_and_hand_grip` | `tile_boots_vs_socks` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sam stands braced on wet bathroom tile wearing treaded rubber boots.
- **C2:** Sam stands braced on wet bathroom tile without shoes, in smooth socks.
- **T1:** Sam's feet hold steady on the tile.
- **T2:** Sam's feet slip out on the tile.
- **Notes:** 11w / 12w; 7w / 7w. Everyday footwear traction scene using natural negative phrasing (`without shoes`) contrasting treaded rubber boots vs. smooth socks on wet tile.

### FR06d (`traction_and_hand_grip` | `bottles_dry_soapy_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.
- **C2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.
- **T1:** The blue bottle slips in Eli's hand.
- **T2:** The red bottle slips in Eli's hand.
- **Notes:** 14w / 14w; 7w / 7w. Object-first exact word-bag swap querying the soapy bottle that slips.

### FR06e (`traction_and_hand_grip` | `bottles_dry_soapy_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR06d`)
- **C1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.
- **C2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.
- **T1:** The red bottle stays secure in Eli's hand.
- **T2:** The blue bottle stays secure in Eli's hand.
- **Notes:** 14w / 14w; 8w / 8w. Matched `target_polarity` twin of `FR06d`, querying the dry bottle that stays secure on identical contexts.

### FR06f (`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | `surface_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR06a`)
- **C1:** Leo twists a tight glass jar lid with dry bare hands.
- **C2:** Leo twists a tight glass jar lid with soapy wet hands.
- **T1:** Strong static friction lets the lid turn.
- **T2:** Weak static friction makes the lid slip.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym twin of `FR06a`, pairing everyday lid motion with explicit `static friction` phrasing.

### FR06g (`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | `surface_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FR06b`)
- **C1:** A heavy steel bar is lifted by Nora with dry chalked hands.
- **C2:** A heavy steel bar is lifted by Nora with oily wet hands.
- **T1:** The steel bar stays steady in Nora's hands.
- **T2:** The steel bar slips through Nora's hands.
- **Notes:** 12w / 12w; 8w / 7w. Matched passive-voice twin of `FR06b`, holding object-first targets fixed.

---

### Sub-scenario 2.4: `reverse_grip_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—seeing whether a resting object stays put or slips under a gentle push, on a ramp, or in someone's grasp reveals whether the surface is rough/dry vs. smooth/soapy or whether the slope is gentle vs. steep.*

### FR07a (`reverse_grip_inference` | `crate_floor_start_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Ben gives a resting crate a gentle push. It stays firmly stuck.
- **C2:** Ben gives a resting crate a gentle push. It budges right away.
- **T1:** The floor beneath the crate is rough.
- **T2:** The floor beneath the crate is smooth.
- **Notes:** 12w / 12w; 7w / 7w. Two-sentence level reverse diagnostic with zero roughness cues in the context.

### FR07b (`reverse_grip_inference` | `book_ramp_tilt_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Placed on a tilted wooden board, a flat book stays completely still.
- **C2:** Placed on a tilted wooden board, a flat book immediately slips down.
- **T1:** The wooden board has a gentle slope.
- **T2:** The wooden board has a steep slope.
- **Notes:** 12w / 12w; 7w / 7w. Fronted-modifier reverse diagnostic inferring gentle vs. steep tilt from holding vs. slipping.

### FR07c (`reverse_grip_inference` | `jar_lid_grip_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Maya twists a tight jar lid. The lid catches firmly and turns.
- **C2:** Maya twists a tight jar lid. The lid slips right in her grip.
- **T1:** Maya's hands are dry.
- **T2:** Maya's hands are soapy.
- **Notes:** 12w / 13w; 4w / 4w. Two-sentence object-first reverse diagnostic inferring dry vs. soapy hands from whether the lid turns or slips.

### FR07d (`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Identical blocks sit on equally tilted ramps. The blue stays put while the red slips down.
- **C2:** Identical blocks sit on equally tilted ramps. The red stays put while the blue slips down.
- **T1:** The blue block's ramp has stronger grip.
- **T2:** The red block's ramp has stronger grip.
- **Notes:** 16w / 16w; 7w / 7w. Two-sentence exact word-bag swap reverse diagnostic inferring stronger ramp grip from holding vs. slipping.

### FR07e (`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=FR07d`)
- **C1:** Identical blocks sit on equally tilted ramps. While the red slips down, the blue stays put.
- **C2:** Identical blocks sit on equally tilted ramps. While the blue slips down, the red stays put.
- **T1:** The blue block's ramp has stronger grip.
- **T2:** The red block's ramp has stronger grip.
- **Notes:** 16w / 16w; 7w / 7w. Matched clause-order twin of `FR07d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR07f (`reverse_grip_inference` | `crate_floor_start_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=FR07a`)
- **C1:** Ben gives a resting crate a gentle push. It stays firmly stuck.
- **C2:** Ben gives a resting crate a gentle push. It budges right away.
- **T1:** The floor beneath the crate is not smooth.
- **T2:** The floor beneath the crate is not rough.
- **Notes:** 12w / 12w; 8w / 8w. Matched negated-target twin of `FR07a`, holding contexts fixed with zero negation in the contexts.

### FR07g (`reverse_grip_inference` | `book_ramp_tilt_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FR07b`)
- **C1:** Placed on a tilted wooden board, a flat book stayed completely still.
- **C2:** Placed on a tilted wooden board, a flat book immediately slipped down.
- **T1:** The wooden board had a gentle slope.
- **T2:** The wooden board had a steep slope.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense twin of `FR07b`.

---

## Skill 3: `load_and_rolling_vs_sliding` (`FR08a–FR10h`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests what changes friction even when the surface materials stay the same—pressing surfaces together harder increases friction grip and drag (normal force), while rolling on wheels or rollers creates far less resistance than dragging flat or skidding with locked wheels.*

### Sub-scenario 3.1: `load_and_normal_force` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Holding surface materials and object mass fixed, pressing two surfaces together harder (pushing down, pressing against a wall, or resting heavy weight on top) increases friction grip and sliding drag.*

### FR08a (`load_and_normal_force` | `bike_brake_squeeze_force` | `force_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.
- **C2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.
- **T1:** The wheel slows down sharply.
- **T2:** The wheel barely slows down.
- **Notes:** 13w / 13w; 5w / 5w. Everyday normal-force lexical baseline (`firmly, clamping` ↔ `lightly, brushing`) holding wheel mass and materials fixed; paired with explicit `sliding friction` in `FR08g`.

### FR08b (`load_and_normal_force` | `book_wall_press_hold` | `force_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo presses a flat book firmly against a painted wall.
- **C2:** Leo presses a flat book lightly against a painted wall.
- **T1:** The book stays pinned against the wall.
- **T2:** The book slips straight down the wall.
- **Notes:** 10w / 10w; 7w / 7w. Pure vertical normal-force baseline ($f_s \le \mu_s N$) with zero inertia confound.

### FR08c (`load_and_normal_force` | `paper_pinned_under_load` | `load_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A loose sheet of paper sits under a heavy brick. Nora tugs it sideways.
- **C2:** A loose sheet of paper sits under an empty cup. Nora tugs it sideways.
- **T1:** The sheet stays trapped in place.
- **T2:** The sheet slides right out.
- **Notes:** 14w / 14w; 6w / 5w. Two-sentence normal-force scene where the pulled sheet's own mass is identical and only the downward load changes.

### FR08d (`load_and_normal_force` | `sponges_press_drag_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Sliding identical sponges across glass, Sam presses the red down hard and the blue lightly.
- **C2:** Sliding identical sponges across glass, Sam presses the blue down hard and the red lightly.
- **T1:** The red sponge drags more heavily.
- **T2:** The blue sponge drags more heavily.
- **Notes:** 15w / 15w; 6w / 6w. Fronted-modifier exact word-bag swap isolating downward pressing load to sponge-drag role binding.

### FR08e (`load_and_normal_force` | `sponges_press_drag_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FR08d`)
- **C1:** Sliding identical sponges across glass, Sam presses the blue lightly and the red down hard.
- **C2:** Sliding identical sponges across glass, Sam presses the red lightly and the blue down hard.
- **T1:** The red sponge drags more heavily.
- **T2:** The blue sponge drags more heavily.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `FR08d`, preserving every word while naming the queried hard-pressed sponge second.

### FR08f (`load_and_normal_force` | `book_wall_press_hold` | `force_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR08b`)
- **C1:** Leo pushes a flat book hard against a painted wall.
- **C2:** Leo pushes a flat book softly against a painted wall.
- **T1:** The book stays pinned against the wall.
- **T2:** The book slips straight down the wall.
- **Notes:** 10w / 10w; 7w / 7w. Matched context-wording synonym twin of `FR08b` (`presses ... firmly/lightly` ↔ `pushes ... hard/softly`), holding targets fixed.

### FR08g (`load_and_normal_force` | `bike_brake_squeeze_force` | `force_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR08a`)
- **C1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.
- **C2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.
- **T1:** The brake pads create strong sliding friction.
- **T2:** The brake pads create weak sliding friction.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR08a`, pairing everyday wheel resistance phrasing with explicit `sliding friction` phrasing.

### FR08h (`load_and_normal_force` | `book_wall_press_hold` | `force_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR08b`)
- **C1:** Leo presses a flat book firmly against a painted wall.
- **C2:** Leo presses a flat book lightly against a painted wall.
- **T1:** The book does not slip down.
- **T2:** The book does not stay pinned.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `FR08b`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 3.2: `rolling_vs_sliding` (10 pairs: 5 core + 5 ctrl)
*Plain goal: On the same rigid flat floor and at the same weight, rolling on wheels or round rollers faces far less resistance—and coasts much farther—than dragging flat on a base or skidding on locked wheels.*

### FR09a (`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | `contact_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Nora pushes a heavy trunk fitted with rolling wheels across concrete.
- **C2:** Nora pushes a heavy trunk resting flat on its base across concrete.
- **T1:** The trunk moves across the concrete easily.
- **T2:** The trunk drags across the concrete heavily.
- **Notes:** 11w / 12w; 7w / 7w. Plain everyday wheels-vs.-flat-base lexical baseline on rigid concrete; active-voice parent for `FR09f`.

### FR09b (`rolling_vs_sliding` | `crate_wooden_rollers_vs_flat` | `contact_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** On a stone floor, a heavy crate sits over round wooden rollers.
- **C2:** On a stone floor, a heavy crate sits flat on its underside.
- **T1:** Pushing the crate forward takes little effort.
- **T2:** Pushing the crate forward takes heavy effort.
- **Notes:** 12w / 12w; 7w / 7w. Fronted-modifier classic rollers-vs.-flat lexical baseline with zero `wheels` token on the same stone floor.

### FR09c (`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Eli pulls a heavy suitcase across tile. It stands upright on its wheels.
- **C2:** Eli pulls a heavy suitcase across tile. It lies flat on its side.
- **T1:** The suitcase follows behind Eli easily.
- **T2:** The suitcase drags behind Eli heavily.
- **Notes:** 13w / 13w; 6w / 6w. Two-sentence everyday travel scene using the exact same wheeled suitcase upright vs. flat on its side.

### FR09d (`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.
- **C2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.
- **T1:** The cart travels a long distance.
- **T2:** The cart skids to a quick halt.
- **Notes:** 11w / 11w; 6w / 7w. Anti-shortcut scene where `wheels` appears in both contexts, isolating rolling vs. locked-wheel sliding; paired with explicit `rolling resistance` in `FR09h`.

### FR09e (`rolling_vs_sliding` | `carts_free_locked_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.
- **C2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.
- **T1:** The blue cart coasts much farther.
- **T2:** The red cart coasts much farther.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap isolating free-rolling vs. locked-wheel sliding binding on rigid tile.

### FR09f (`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | `contact_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FR09a`)
- **C1:** A heavy trunk fitted with rolling wheels is pushed across concrete by Nora.
- **C2:** A heavy trunk resting flat on its base is pushed across concrete by Nora.
- **T1:** The trunk moves across the concrete easily.
- **T2:** The trunk drags across the concrete heavily.
- **Notes:** 13w / 14w; 7w / 7w. Matched passive-voice twin of `FR09a`, holding targets fixed.

### FR09g (`rolling_vs_sliding` | `carts_free_locked_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR09e`)
- **C1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.
- **C2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.
- **T1:** The red cart stops much sooner.
- **T2:** The blue cart stops much sooner.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `FR09e`, querying the locked-wheel cart that stops sooner on identical contexts.

### FR09h (`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | `contact_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR09d`)
- **C1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.
- **C2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.
- **T1:** The cart meets low rolling resistance.
- **T2:** The cart meets strong sliding friction.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym twin of `FR09d`, pairing everyday coasting/skidding phrasing with explicit `rolling resistance` vs. `sliding friction`.

### FR09i (`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | `contact_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR09d`)
- **C1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.
- **C2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.
- **T1:** The cart does not skid to a halt.
- **T2:** The cart does not travel far.
- **Notes:** 11w / 11w; 8w / 6w. Matched negated-target twin of `FR09d`, holding contexts fixed with zero negation in the contexts.

### FR09j (`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | `contact_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR09c`)
- **C1:** Eli pulled a heavy suitcase across tile. It stood upright on its wheels.
- **C2:** Eli pulled a heavy suitcase across tile. It lay flat on its side.
- **T1:** The suitcase followed behind Eli easily.
- **T2:** The suitcase dragged behind Eli heavily.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense twin of `FR09c`.

---

### Sub-scenario 3.3: `reverse_load_or_rolling_inference` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Working backward—observing whether an object holds/drags heavily or slides/coasts easily on the same surface reveals whether it is pressed down firmly vs. lightly, or rolling on free wheels vs. skidding on locked wheels.*

### FR10a (`reverse_load_or_rolling_inference` | `paper_box_load_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Sam tugs a loose sheet of paper from beneath a box. The sheet stays trapped.
- **C2:** Sam tugs a loose sheet of paper from beneath a box. The sheet slips right out.
- **T1:** The box is pressing down heavily.
- **T2:** The box is pressing down lightly.
- **Notes:** 15w / 16w; 6w / 6w. Two-sentence reverse diagnostic inferring downward normal load from whether the sheet stays trapped or slips out.

### FR10b (`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Maya holds a flat notebook against a painted wall, and it stays pinned.
- **C2:** Maya holds a flat notebook against a painted wall, and it slips down.
- **T1:** Maya presses the notebook firmly.
- **T2:** Maya presses the notebook lightly.
- **Notes:** 13w / 13w; 5w / 5w. Single-object reverse diagnostic inferring normal pressing force from wall hold vs. slip with zero pressure words in the context.

### FR10c (`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Shoved across the warehouse floor, a heavy trolley glides easily and coasts far.
- **C2:** Shoved across the warehouse floor, a heavy trolley drags heavily and stops short.
- **T1:** The trolley's wheels spin freely.
- **T2:** The trolley's wheels are locked.
- **Notes:** 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic inferring free vs. locked wheels from coasting distance with zero wheel cues in the context.

### FR10d (`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.
- **C2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.
- **T1:** Ana's trolley has freely spinning wheels.
- **T2:** Ben's trolley has freely spinning wheels.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring which trolley has freely spinning wheels.

### FR10e (`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FR10c`)
- **C1:** Shoved across the warehouse floor, a heavy trolley glided easily and coasted far.
- **C2:** Shoved across the warehouse floor, a heavy trolley dragged heavily and stopped short.
- **T1:** The trolley's wheels spun freely.
- **T2:** The trolley's wheels were locked.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `FR10c`.

### FR10f (`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=FR10d`)
- **C1:** Two matching trolleys start coasting equally fast on stone; Ben's stops short, Ana's coasts far.
- **C2:** Two matching trolleys start coasting equally fast on stone; Ana's stops short, Ben's coasts far.
- **T1:** Ana's trolley has freely spinning wheels.
- **T2:** Ben's trolley has freely spinning wheels.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order twin of `FR10d`, preserving exact word bag while naming the queried free-rolling trolley second.

### FR10g (`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR10b`)
- **C1:** Maya braces a flat notebook against a painted wall, and it keeps its spot.
- **C2:** Maya braces a flat notebook against a painted wall, and it slides down.
- **T1:** Maya presses the notebook firmly.
- **T2:** Maya presses the notebook lightly.
- **Notes:** 14w / 13w; 5w / 5w. Matched context-wording synonym twin of `FR10b` (`holds ... stays pinned/slips` ↔ `braces ... keeps its spot/slides`), holding targets fixed.

### FR10h (`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FR10d`)
- **C1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.
- **C2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.
- **T1:** Ben's trolley has locked wheels.
- **T2:** Ana's trolley has locked wheels.
- **Notes:** 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `FR10d`, querying the locked-wheel trolley on identical contexts.

---

## Skill 4: `friction_direction_and_opposition` (`FR11a–FR13h`, `FR17a–d`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands the direction of friction—surface resistance and pull always oppose relative sliding or attempted slip, stopping a braking vehicle and letting gripping shoes or tires push a runner or vehicle forward.*

### Sub-scenario 4.1: `opposing_sliding_motion` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Friction acts against the direction of sliding. For example, friction acts down the ramp when a block slides up it.*

### FR11a (`opposing_sliding_motion` | `crate_floor_slide_direction` | `direction_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A wooden crate slides forward across a rough concrete floor.
- **C2:** A wooden crate slides backward across a rough concrete floor.
- **T1:** Resistance from the floor acts backward on the crate.
- **T2:** Resistance from the floor acts forward on the crate.
- **Notes:** 10w / 10w; 9w / 9w. Object-first everyday lexical baseline with opposite context/target direction words; paired with explicit `kinetic friction` wording in `FR11g`.

### FR11b (`opposing_sliding_motion` | `block_ramp_slide_direction` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Shoved from below, a flat block slides up a coarse timber ramp.
- **C2:** Released at the top, a flat block slides down a coarse timber ramp.
- **T1:** Friction acts down the ramp.
- **T2:** Friction acts up the ramp.
- **Notes:** 12w / 13w; 5w / 5w. The frictional force along the ramp opposes sliding.

### FR11c (`opposing_sliding_motion` | `bin_carpet_toward_away` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Nora faces a heavy bin on shaggy carpet. The bin slides away from her.
- **C2:** Nora faces a heavy bin on shaggy carpet. The bin slides toward her.
- **T1:** The frictional force on the bin points toward Nora.
- **T2:** The frictional force on the bin points away from Nora.
- **Notes:** 14w / 13w; 9w / 10w. Two-sentence actor-relative direction scene with anti-correlated context/target direction words (`away ↔ toward`).

### FR11d (`opposing_sliding_motion` | `pucks_slide_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two pucks cross coarse turf; the white slides forward while the black slides backward.
- **C2:** Two pucks cross coarse turf; the black slides forward while the white slides backward.
- **T1:** Friction acts backward on the white puck.
- **T2:** Friction acts backward on the black puck.
- **Notes:** 14w / 14w; 7w / 7w. Exact word-bag swap isolating the direction of friction on each puck.

### FR11e (`opposing_sliding_motion` | `pucks_slide_direction_swap` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=FR11d`)
- **C1:** Two pucks cross coarse turf; while the black slides backward, the white slides forward.
- **C2:** Two pucks cross coarse turf; while the white slides backward, the black slides forward.
- **T1:** Friction acts backward on the white puck.
- **T2:** Friction acts backward on the black puck.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order twin of `FR11d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR11f (`opposing_sliding_motion` | `crate_floor_slide_direction` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR11a`)
- **C1:** A wooden crate skids forward over a coarse concrete floor.
- **C2:** A wooden crate skids backward over a coarse concrete floor.
- **T1:** Resistance from the floor acts backward on the crate.
- **T2:** Resistance from the floor acts forward on the crate.
- **Notes:** 10w / 10w; 9w / 9w. Matched context-wording synonym twin of `FR11a` (`slides across rough` ↔ `skids over coarse`), holding targets fixed.

### FR11g (`opposing_sliding_motion` | `crate_floor_slide_direction` | `direction_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR11a`)
- **C1:** A wooden crate slides forward across a rough concrete floor.
- **C2:** A wooden crate slides backward across a rough concrete floor.
- **T1:** Kinetic friction acts backward on the crate.
- **T2:** Kinetic friction acts forward on the crate.
- **Notes:** 10w / 10w; 7w / 7w. Matched target-synonym twin of `FR11a`, pairing natural `feels resistance` phrasing with explicit `kinetic friction` wording.

### FR11h (`opposing_sliding_motion` | `crate_floor_slide_direction` | `direction_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR11a`)
- **C1:** A wooden crate slides forward across a rough concrete floor.
- **C2:** A wooden crate slides backward across a rough concrete floor.
- **T1:** Resistance from the floor does not act forward on the crate.
- **T2:** Resistance from the floor does not act backward on the crate.
- **Notes:** 10w / 10w; 11w / 11w. Matched negated-target twin of `FR11a`, holding contexts fixed with zero negation in the contexts.

### FR11i (`opposing_sliding_motion` | `block_ramp_slide_direction` | `direction_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR11b`)
- **C1:** Shoved from below, a flat block slid up a coarse timber ramp.
- **C2:** Released at the top, a flat block slid down a coarse timber ramp.
- **T1:** Friction acted down the ramp.
- **T2:** Friction acted up the ramp.
- **Notes:** 12w / 13w; 5w / 5w. Matched past-tense twin of `FR11b`.

---

### Sub-scenario 4.2: `opposing_attempted_slip` (8 pairs: 4 core + 4 ctrl)
*Plain goal: When an object stays put under a horizontal push or pull, static friction acts against the attempted motion.*

### FR12a (`opposing_attempted_slip` | `crate_stuck_push_pull` | `action_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.
- **C2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.
- **T1:** Resistance from the concrete acts backward on the crate.
- **T2:** Resistance from the concrete acts forward on the crate.
- **Notes:** 13w / 13w; 9w / 9w. Object-first horizontal stuck-crate lexical baseline; active-voice parent for `FR12e` and paired with explicit `static friction` in `FR12f`.

### FR12b (`opposing_attempted_slip` | `drawer_stuck_inward_outward` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Ben pushes a stuck wooden drawer inward but it stays put.
- **C2:** Ben pulls a stuck wooden drawer outward but it stays put.
- **T1:** Resistance from the rails acts outward on the drawer.
- **T2:** Resistance from the rails acts inward on the drawer.
- **Notes:** 11w / 11w; 9w / 9w. Everyday household stuck-drawer scene testing opposite resistance (`inward` ↔ `outward`) with zero gravity confound.

### FR12c (`opposing_attempted_slip` | `dresser_stuck_away_toward` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Eli tries to push a heavy dresser away from him. It stays put on the thick rug.
- **C2:** Eli tries to pull a heavy dresser toward him. It stays put on the thick rug.
- **T1:** The frictional force from the rug points toward Eli.
- **T2:** The frictional force from the rug points away from Eli.
- **Notes:** 17w / 16w; 9w / 10w. The targets describe the direction of friction on the stationary dresser.

### FR12d (`opposing_attempted_slip` | `boxes_stuck_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.
- **C2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.
- **T1:** Friction acts backward on the red box.
- **T2:** Friction acts backward on the blue box.
- **Notes:** 18w / 18w; 7w / 7w. Identify the box on which friction acts backward. See `FR12h` for the converse.

### FR12e (`opposing_attempted_slip` | `crate_stuck_push_pull` | `action_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FR12a`)
- **C1:** A stuck heavy crate is pushed forward on rough concrete by Maya. It stays put.
- **C2:** A stuck heavy crate is pulled backward on rough concrete by Maya. It stays put.
- **T1:** Resistance from the concrete acts backward on the crate.
- **T2:** Resistance from the concrete acts forward on the crate.
- **Notes:** 15w / 15w; 9w / 9w. Matched passive-voice twin of `FR12a`, holding targets fixed.

### FR12f (`opposing_attempted_slip` | `crate_stuck_push_pull` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR12a`)
- **C1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.
- **C2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.
- **T1:** Static friction acts backward on the crate.
- **T2:** Static friction acts forward on the crate.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR12a`, pairing `resistance from the concrete` phrasing with explicit `static friction` wording.

### FR12g (`opposing_attempted_slip` | `drawer_stuck_inward_outward` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR12b`)
- **C1:** Ben presses a jammed wooden drawer inward but it stays put.
- **C2:** Ben tugs a jammed wooden drawer outward but it stays put.
- **T1:** Resistance from the rails acts outward on the drawer.
- **T2:** Resistance from the rails acts inward on the drawer.
- **Notes:** 11w / 11w; 9w / 9w. Matched context-wording synonym twin of `FR12b` (`pushes/pulls ... stuck` ↔ `presses/tugs ... jammed`), holding targets fixed.

### FR12h (`opposing_attempted_slip` | `boxes_stuck_direction_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR12d`)
- **C1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.
- **C2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.
- **T1:** Friction acts forward on the blue box.
- **T2:** Friction acts forward on the red box.
- **Notes:** 18w / 18w; 7w / 7w. Converse of `FR12d`. Identify the box on which friction acts forward.

---

### Sub-scenario 4.3: `braking_and_propulsion_traction` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Braking relies on ground friction to slow a moving vehicle without skidding, while launching forward on foot or under engine drive relies on ground friction gripping shoes or tires so they push forward rather than spinning or slipping in place.*

### FR13a (`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Moving at steady speed, a car brakes hard on dry rough asphalt.
- **C2:** Moving at steady speed, a car brakes hard on smooth glare ice.
- **T1:** The car stops in a short stretch.
- **T2:** The car skids forward a long way.
- **Notes:** 12w / 12w; 7w / 7w. Fronted-modifier everyday road-braking lexical baseline contrasting dry asphalt vs. glare ice.

### FR13b (`braking_and_propulsion_traction` | `jogger_stop_dry_vs_soapy_gym` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A jogger runs fast across a dry gym floor. She plants her feet to stop.
- **C2:** A jogger runs fast across a soapy gym floor. She plants her feet to stop.
- **T1:** Her shoes grip and halt her quickly.
- **T2:** Her shoes skid forward across the floor.
- **Notes:** 15w / 15w; 7w / 7w. Two-sentence athletic stopping scene contrasting dry vs. soapy floor traction when planting feet to brake.

### FR13c (`braking_and_propulsion_traction` | `truck_tires_asphalt_vs_ice` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo hits the gas in a stopped truck on dry rough asphalt.
- **C2:** Leo hits the gas in a stopped truck on smooth icy asphalt.
- **T1:** The tires grip and drive the truck forward.
- **T2:** The tires spin with little forward movement.
- **Notes:** 12w / 12w; 8w / 7w. Everyday vehicle-propulsion scene showing how tire traction converts wheel spin into forward acceleration.

### FR13d (`braking_and_propulsion_traction` | `runners_launch_traction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.
- **C2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.
- **T1:** Maya surges forward cleanly.
- **T2:** Eli surges forward cleanly.
- **Notes:** 13w / 13w; 4w / 4w. Exact word-bag swap isolating surface-traction-to-runner propulsion binding.

### FR13e (`braking_and_propulsion_traction` | `runners_launch_traction_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FR13d`)
- **C1:** Two sprinters launch from rest: Eli on slick ice, Maya on gritty track.
- **C2:** Two sprinters launch from rest: Maya on slick ice, Eli on gritty track.
- **T1:** Maya surges forward cleanly.
- **T2:** Eli surges forward cleanly.
- **Notes:** 13w / 13w; 4w / 4w. Strict mention-order twin of `FR13d`, preserving every word while naming the queried gritty-track sprinter second.

### FR13f (`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | `surface_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR13a`)
- **C1:** Moving at steady speed, a car braked hard on dry rough asphalt.
- **C2:** Moving at steady speed, a car braked hard on smooth glare ice.
- **T1:** The car stopped in a short stretch.
- **T2:** The car skidded forward a long way.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense twin of `FR13a`.

### FR13g (`braking_and_propulsion_traction` | `runners_launch_traction_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FR13d`)
- **C1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.
- **C2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.
- **T1:** Eli slips backward in place.
- **T2:** Maya slips backward in place.
- **Notes:** 13w / 13w; 5w / 5w. Matched `target_polarity` twin of `FR13d`, querying the slipping ice-track sprinter on identical contexts.

### FR13h (`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR13a`)
- **C1:** Moving at steady speed, a car brakes hard on dry rough asphalt.
- **C2:** Moving at steady speed, a car brakes hard on smooth glare ice.
- **T1:** The car does not skid far forward.
- **T2:** The car does not stop quickly.
- **Notes:** 12w / 12w; 7w / 6w. Matched negated-target twin of `FR13a`, holding contexts fixed with zero negation in the contexts.

### Sub-scenario 4.4: `moving_surface_friction` (4 pairs: 1 core + 3 ctrl)
*Plain goal: The belt tugs a sliding box along when it overtakes the box and slows it down when the box overtakes it. Assume a level belt, direct contact and straight travel.*

### FR17a (`moving_surface_friction` | `box_conveyor_relative_speed` | `speed_swap__concept_swap` | `forward` | `grid=belt_direction_by_subject` | `row_factor=forward` | `column_factor=box` | `tier=simple_baseline`)
- **C1:** A box and the conveyor belt beneath it move forward. The box moves faster than the belt.
- **C2:** A box and the conveyor belt beneath it move forward. The box moves slower than the belt.
- **T1:** The belt tugs the box backward.
- **T2:** The belt tugs the box forward.
- **Notes:** 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17b (`moving_surface_friction` | `box_conveyor_relative_speed` | `speed_swap__concept_swap` | `forward` | `grid=belt_direction_by_subject` | `row_factor=forward` | `column_factor=belt` | `control=comparison_subject` | `matched=FR17a`)
- **C1:** A box and the conveyor belt beneath it move forward. The belt moves slower than the box.
- **C2:** A box and the conveyor belt beneath it move forward. The belt moves faster than the box.
- **T1:** The belt tugs the box backward.
- **T2:** The belt tugs the box forward.
- **Notes:** 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17c (`moving_surface_friction` | `box_conveyor_relative_speed` | `speed_swap__concept_swap` | `forward` | `grid=belt_direction_by_subject` | `row_factor=backward` | `column_factor=box` | `control=travel_direction` | `matched=FR17a`)
- **C1:** A box and the conveyor belt beneath it move backward. The box moves faster than the belt.
- **C2:** A box and the conveyor belt beneath it move backward. The box moves slower than the belt.
- **T1:** The belt tugs the box forward.
- **T2:** The belt tugs the box backward.
- **Notes:** 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17d (`moving_surface_friction` | `box_conveyor_relative_speed` | `speed_swap__concept_swap` | `forward` | `grid=belt_direction_by_subject` | `row_factor=backward` | `column_factor=belt` | `control=grid_combination` | `matched=FR17a`)
- **C1:** A box and the conveyor belt beneath it move backward. The belt moves slower than the box.
- **C2:** A box and the conveyor belt beneath it move backward. The belt moves faster than the box.
- **T1:** The belt tugs the box forward.
- **T2:** The belt tugs the box backward.
- **Notes:** 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

---

## Skill 5: `friction_dissociation` (`FR14a–FR16j`, 3 sub-scenarios, 30 pairs)

*Plain definition: Tests whether the model applies genuine mechanical friction principles instead of surface shortcuts (with zero unstated material-property lookups)—knowing that ramp slipping depends on surface grip rather than block weight, that dry rigid sliding resistance depends on load rather than wide vs. narrow contact area, and that high friction speeds up propulsion even while slowing sliding.*

### Sub-scenario 5.1: `slope_slip_mass_invariance` (10 pairs: 4 core + 6 ctrl)
*Plain goal: On equally tilted ramps, whether a flat dry block starts slipping depends on surface grip—not whether the block is heavy or light, since both downhill gravity pull and normal-force grip scale together with weight.*

### FR14a (`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FR14b` | `grid=FR14` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** On equal ramps, flat blocks are released: light red on slick ice, heavy blue on rough wood.
- **C2:** On equal ramps, flat blocks are released: light blue on slick ice, heavy red on rough wood.
- **T1:** The red block slips down.
- **T2:** The blue block slips down.
- **Notes:** 17w / 17w; 5w / 5w. Aligned-cue baseline paired with `FR14b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `FR14b`, `FR14e`, `FR14f`.

### FR14b (`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FR14a` | `grid=FR14` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.
- **C2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.
- **T1:** The red block slips down.
- **T2:** The blue block slips down.
- **Notes:** 17w / 17w; 5w / 5w. Conflicting-cue twin of `FR14a` on identical targets; heavy block on slick ice slips while light block on rough wood holds, defeating `heavy → stays put`.

### FR14c (`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | `surface_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting`)
- **C1:** A heavy flat crate sits on a tilted slick icy ramp.
- **C2:** A light flat crate sits on a tilted dry rough ramp.
- **T1:** The crate slips down the ramp.
- **T2:** The crate stays put on the ramp.
- **Notes:** 11w / 11w; 6w / 7w. Single-object conflicting dissociation contrasting heavy-on-slick vs. light-on-rough on a tilted ramp.

### FR14d (`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | `surface_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting`)
- **C1:** Nora sets a loaded heavy tray on a tilted oiled board. She lets go.
- **C2:** Nora sets an empty light tray on a tilted rough board. She lets go.
- **T1:** The tray slides down the board.
- **T2:** The tray holds its spot.
- **Notes:** 14w / 14w; 6w / 5w. Two-sentence conflicting ramp dissociation using grounded loaded/empty and oiled/rough cues.

### FR14e (`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=aligned` | `mention_order=secondary_first` | `matched=FR14a,FR14f` | `grid=FR14` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** On equal ramps, flat blocks are released: heavy blue on rough wood, light red on slick ice.
- **C2:** On equal ramps, flat blocks are released: heavy red on rough wood, light blue on slick ice.
- **T1:** The red block slips down.
- **T2:** The blue block slips down.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14a` (aligned, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14f`.

### FR14f (`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=conflicting` | `mention_order=secondary_first` | `matched=FR14b,FR14e` | `grid=FR14` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** On equal ramps, flat blocks are released: light blue on rough wood, heavy red on slick ice.
- **C2:** On equal ramps, flat blocks are released: light red on rough wood, heavy blue on slick ice.
- **T1:** The red block slips down.
- **T2:** The blue block slips down.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14b` (conflicting, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14e`.

### FR14g (`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FR14b`)
- **C1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.
- **C2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.
- **T1:** The blue block stays put.
- **T2:** The red block stays put.
- **Notes:** 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `FR14b`, querying the light holding block on identical contexts.

### FR14h (`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | `surface_mass_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR14c`)
- **C1:** A heavy flat crate sits on a tilted slick icy ramp.
- **C2:** A light flat crate sits on a tilted dry rough ramp.
- **T1:** The crate does not stay put.
- **T2:** The crate does not slip down.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `FR14c`, holding contexts fixed with zero negation in the contexts.

### FR14i (`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | `surface_mass_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR14c`)
- **C1:** A heavy flat crate sits on a tilted slick icy ramp.
- **C2:** A light flat crate sits on a tilted dry rough ramp.
- **T1:** The crate slides down the ramp.
- **T2:** The crate remains still on the ramp.
- **Notes:** 11w / 11w; 6w / 7w. Matched target-synonym twin of `FR14c`, paraphrasing the motion outcome (`slips down`/`stays put` ↔ `slides down`/`remains still`) without leaking surface-grip cues into the target.

### FR14j (`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | `surface_mass_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR14d`)
- **C1:** Nora set a loaded heavy tray on a tilted oiled board. She let go.
- **C2:** Nora set an empty light tray on a tilted rough board. She let go.
- **T1:** The tray slid down the board.
- **T2:** The tray held its spot.
- **Notes:** 14w / 14w; 6w / 5w. Matched past-tense twin of `FR14d`.

---

### Sub-scenario 5.2: `contact_area_vs_load` (10 pairs: 4 core + 6 ctrl)
*Plain goal: For dry rigid blocks or bricks sliding on a flat rigid floor (never soft mud or snow), total load—not whether the block rests on its wide face vs. narrow edge—governs sliding resistance.*

### FR15a (`contact_area_vs_load` | `bricks_area_load_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FR15b` | `grid=FR15` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two dry bricks cross concrete; the heavy tan slides wide-side down and the light gray narrow-side down.
- **C2:** Two dry bricks cross concrete; the heavy gray slides wide-side down and the light tan narrow-side down.
- **T1:** The tan brick is harder to slide.
- **T2:** The gray brick is harder to slide.
- **Notes:** 17w / 17w; 7w / 7w. Aligned-cue baseline paired with `FR15b` on identical targets where load and contact area point the same way.

### FR15b (`contact_area_vs_load` | `bricks_area_load_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FR15a` | `grid=FR15` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.
- **C2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.
- **T1:** The tan brick is harder to slide.
- **T2:** The gray brick is harder to slide.
- **Notes:** 17w / 17w; 7w / 7w. Conflicting-cue twin of `FR15a` on identical targets; heavier narrow-side brick is harder to slide than lighter wide-side brick on dry rigid concrete.

### FR15c (`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | `load_area_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting`)
- **C1:** Maya pushes a heavy narrow-faced rigid block across dry flat concrete.
- **C2:** Maya pushes a light wide-faced rigid block across dry flat concrete.
- **T1:** The block meets strong sliding resistance.
- **T2:** The block meets weak sliding resistance.
- **Notes:** 11w / 11w; 6w / 6w. Single-object conflicting dissociation on dry rigid concrete; active-voice parent for `FR15e`.

### FR15d (`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | `load_area_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting`)
- **C1:** Sam turns a rigid wooden block onto its narrow side. He presses down hard while sliding it.
- **C2:** Sam turns a rigid wooden block onto its wide side. He presses down lightly while sliding it.
- **T1:** The block moves with heavy drag.
- **T2:** The block moves with light drag.
- **Notes:** 17w / 17w; 6w / 6w. Two-sentence same-block dissociation holding mass identical so normal pressing load cleanly overrides contact area.

### FR15e (`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | `load_area_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FR15c`)
- **C1:** A heavy narrow-faced rigid block is pushed across dry flat concrete by Maya.
- **C2:** A light wide-faced rigid block is pushed across dry flat concrete by Maya.
- **T1:** The block meets strong sliding resistance.
- **T2:** The block meets weak sliding resistance.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR15c`, holding targets fixed.

### FR15f (`contact_area_vs_load` | `bricks_area_load_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FR15b`)
- **C1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.
- **C2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.
- **T1:** The gray brick is easier to slide.
- **T2:** The tan brick is easier to slide.
- **Notes:** 17w / 17w; 7w / 7w. Matched `target_polarity` twin of conflicting `FR15b`, querying the lighter wide-side brick on identical contexts.

### FR15g (`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | `load_area_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR15c`)
- **C1:** Maya shoves a hefty narrow-faced rigid block over dry flat concrete.
- **C2:** Maya shoves a lightweight wide-faced rigid block over dry flat concrete.
- **T1:** The block meets strong sliding resistance.
- **T2:** The block meets weak sliding resistance.
- **Notes:** 11w / 11w; 6w / 6w. Matched context-wording synonym twin of `FR15c` (`pushes ... heavy/light across` ↔ `shoves ... hefty/lightweight over`), holding targets fixed.

### FR15h (`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | `load_area_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FR15d`)
- **C1:** Sam turned a rigid wooden block onto its narrow side. He pressed down hard while sliding it.
- **C2:** Sam turned a rigid wooden block onto its wide side. He pressed down lightly while sliding it.
- **T1:** The block moved with heavy drag.
- **T2:** The block moved with light drag.
- **Notes:** 17w / 17w; 6w / 6w. Matched past-tense twin of `FR15d`.

### FR15i (`contact_area_vs_load` | `bricks_area_load_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FR15a,FR15j` | `control=mention_order` | `mention_order=secondary_first` | `grid=FR15` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two dry bricks cross concrete; the light gray slides narrow-side down and the heavy tan wide-side down.
- **C2:** Two dry bricks cross concrete; the light tan slides narrow-side down and the heavy gray wide-side down.
- **T1:** The tan brick is harder to slide.
- **T2:** The gray brick is harder to slide.
- **Notes:** 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15a`. Both targets stay fixed.

### FR15j (`contact_area_vs_load` | `bricks_area_load_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FR15b,FR15i` | `control=mention_order` | `mention_order=secondary_first` | `grid=FR15` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two dry bricks cross concrete; the light gray slides wide-side down and the heavy tan narrow-side down.
- **C2:** Two dry bricks cross concrete; the light tan slides wide-side down and the heavy gray narrow-side down.
- **T1:** The tan brick is harder to slide.
- **T2:** The gray brick is harder to slide.
- **Notes:** 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15b`. Both targets stay fixed.

---

### Sub-scenario 5.3: `traction_vs_drag_direction` (10 pairs: 5 core + 5 ctrl)
*Plain goal: High surface friction slows a freely sliding or braking object backward, yet high surface friction helps a runner or vehicle accelerate forward—defeating the `high friction → always slower` shortcut.*

### FR16a (`traction_vs_drag_direction` | `cars_skid_surface_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FR16b` | `grid=FR16` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two identical cars start skidding equally fast with brakes locked, blue on smooth ice and red on rough asphalt.
- **C2:** Two identical cars start skidding equally fast with brakes locked, red on smooth ice and blue on rough asphalt.
- **T1:** A moment later, the blue car moves faster.
- **T2:** A moment later, the red car moves faster.
- **Notes:** 19w / 19w; 8w / 8w. Aligned-cue baseline paired with `FR16b` on identical targets where skidding on smooth ice keeps speed higher than rough asphalt.

### FR16b (`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FR16a` | `grid=FR16` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two identical cars launch from rest at full throttle, blue on rough asphalt and red on smooth ice.
- **C2:** Two identical cars launch from rest at full throttle, red on rough asphalt and blue on smooth ice.
- **T1:** A moment later, the blue car moves faster.
- **T2:** A moment later, the red car moves faster.
- **Notes:** 18w / 18w; 8w / 8w. Conflicting-cue twin of `FR16a` on identical targets; launching on rough asphalt moves faster than spinning on smooth ice, defeating `high friction → always slower`.

### FR16c (`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya glides freely on a sled across a flat outdoor lane.
- **C2:** Maya sprints from a standstill across a flat outdoor lane.
- **T1:** Smooth ice helps Maya cross faster.
- **T2:** Rough concrete helps Maya cross faster.
- **Notes:** 11w / 10w; 6w / 6w. Same actor and identical target predicate (`helps Maya cross faster`) so the model cannot cheat from `slows`/`speeds up` cues and must match coasting to low friction vs. sprinting to high friction.

### FR16d (`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.
- **C2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.
- **T1:** Smooth ice makes climbing the ramp easier.
- **T2:** Rough wood makes climbing the ramp easier.
- **Notes:** 16w / 15w; 7w / 7w. Two-sentence slope-climbing dissociation with identical target predicate (`makes climbing the ramp easier`); hauling a sled favors low friction while climbing on foot favors high friction; paired with explicit `surface friction` in `FR16f`.

### FR16e (`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FR16c`)
- **C1:** Maya coasts freely on a sled over a flat outdoor lane.
- **C2:** Maya dashes from a standstill over a flat outdoor lane.
- **T1:** Smooth ice helps Maya cross faster.
- **T2:** Rough concrete helps Maya cross faster.
- **Notes:** 11w / 10w; 6w / 6w. Matched context-wording synonym twin of `FR16c` (`glides/sprints across` ↔ `coasts/dashes over`), holding targets fixed.

### FR16f (`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FR16d`)
- **C1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.
- **C2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.
- **T1:** Low surface friction makes climbing the ramp easier.
- **T2:** High surface friction makes climbing the ramp easier.
- **Notes:** 16w / 15w; 8w / 8w. Matched target-synonym twin of `FR16d`, pairing `smooth ice`/`rough wood` phrasing with explicit `low`/`high surface friction`.

### FR16g (`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FR16c`)
- **C1:** Maya glides freely on a sled across a flat outdoor lane.
- **C2:** Maya sprints from a standstill across a flat outdoor lane.
- **T1:** Rough concrete does not help Maya cross faster.
- **T2:** Smooth ice does not help Maya cross faster.
- **Notes:** 11w / 10w; 8w / 8w. Matched negated-target twin of `FR16c`, holding contexts fixed with zero negation in the contexts.

### FR16h (`traction_vs_drag_direction` | `winch_chest_vs_tug_of_war` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Across a flat gym floor, a wall winch drags a heavy chest by a rope.
- **C2:** On a flat gym floor, a player plants both feet to pull in tug-of-war.
- **T1:** A slick waxed floor makes the task easier.
- **T2:** A rough rubber floor makes the task easier.
- **Notes:** 15w / 14w; 8w / 8w. Flat-floor dissociation with identical target predicate (`makes the task easier`); wall-mounted winch dragging a chest favors low floor friction while bracing feet in tug-of-war favors high floor friction.

### FR16i (`traction_vs_drag_direction` | `cars_skid_surface_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FR16a,FR16j` | `control=mention_order` | `mention_order=secondary_first` | `grid=FR16` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two identical cars start skidding equally fast with brakes locked, red on rough asphalt and blue on smooth ice.
- **C2:** Two identical cars start skidding equally fast with brakes locked, blue on rough asphalt and red on smooth ice.
- **T1:** A moment later, the blue car moves faster.
- **T2:** A moment later, the red car moves faster.
- **Notes:** 19w / 19w; 8w / 8w. Mention-order counterpart of `FR16a`. Both targets stay fixed.

### FR16j (`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FR16b,FR16i` | `control=mention_order` | `mention_order=secondary_first` | `grid=FR16` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two identical cars launch from rest at full throttle, red on smooth ice and blue on rough asphalt.
- **C2:** Two identical cars launch from rest at full throttle, blue on smooth ice and red on rough asphalt.
- **T1:** A moment later, the blue car moves faster.
- **T2:** A moment later, the red car moves faster.
- **Notes:** 18w / 18w; 8w / 8w. Mention-order counterpart of `FR16b`. Both targets stay fixed.
