# Physical relations — qualitative size (181 minimal pairs)

Tests whether a model tracks **qualitative linear extent, 2D surface area, and 3D volume/capacity** from physical observables and geometric relations without digits, unit conversions, or area/volume multiplication.

Currently implements **3 principles (`family`)**, **12 skills**, **54 sub-scenarios**, and **78 scenes (`scenario_group_id`)**, with 1–8 wording/contrast variants per scenario.
Constraints: contexts <= 20 words (|C1-C2| <= 2), targets <= 12 words (|T1-T2| <= 2), qualitative only (no digits).

Context1 supports Target1; Context2 supports Target2. Human wording review is pending.
See the [annotation guide](../../ANNOTATIONS.md) for the provisional reasoning, support and cue labels.

## Active principles (3)

| Principle (`family`) | What it tests | Scenarios | Pairs |
| --- | --- | ---: | ---: |
| `1d_extent` | Qualitative one-dimensional linear span (length, width, height, thickness, diameter): crossed axes and converse, physical alignment, rigid-motion invariance vs. material/height change, and circular/spherical 1D coupling. | 29 | 49 |
| `area` | Qualitative two-dimensional surface extent: flat 2D covering, single-axis rectangular and round surface scaling, thickness-vs.-top-area dissociation, and non-overlapping tiling/cutting conservation. | 18 | 63 |
| `volume` | Qualitative three-dimensional occupied space and interior capacity: controlled prism/cylinder/similar-shape scaling, pouring and unit-filling capacity observables, liquid/clay/slicing/cube conservation, and dissociations from wall thickness, surface area, container height, weight, and fill fraction. | 31 | 69 |

## Skill weighting

Equal family weights, then equal skills within each family, then equal sub-scenarios within each skill, then equal everyday scenes within each sub-scenario, then equal contrast designs within each scene, then equal paired variants within each design. Both directional judgments receive equal weight; ties are incorrect.

| Family | Skill | What it tests | Sub-scenarios | Scenes | Pairs | Share of size score |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `1d_extent` | `axis_comparison` | Track comparative relations along the queried axis. | 5 | 5 | 6 | 8.33% |
| `1d_extent` | `alignment` | Infer linear extent from endpoints aligned to a shared reference. | 5 | 5 | 11 | 8.33% |
| `1d_extent` | `length_invariance` | Track changes and conservation of length, width, height and overall size. | 7 | 15 | 26 | 8.33% |
| `1d_extent` | `circular_extent_relations` | Relate radius, diameter, and circumference qualitatively. | 4 | 4 | 6 | 8.33% |
| `area` | `covering_area` | Infer area from complete covering and predict covering for similar shapes. | 4 | 4 | 17 | 8.33% |
| `area` | `dimension_area` | Relate in-plane dimensions to area with other dimensions controlled. | 6 | 6 | 15 | 8.33% |
| `area` | `thickness_area_dissociation` | Separate thickness changes from changes to surface area. | 4 | 4 | 10 | 8.33% |
| `area` | `area_conservation` | Track area under tiling, rearrangement, cutting, and removal. | 4 | 4 | 21 | 8.33% |
| `volume` | `dimension_volume` | Relate 3D dimensions and similar shapes to volume with other axes controlled. | 3 | 10 | 18 | 8.33% |
| `volume` | `capacity_and_transfer` | Infer capacity and liquid depth from pouring, overflow, cross-section, and unit filling. | 3 | 8 | 16 | 8.33% |
| `volume` | `volume_conservation` | Track volume under liquid transfer, reshaping, slicing, and cube restacking. | 4 | 7 | 17 | 8.33% |
| `volume` | `volume_dissociation` | Separate volume from wall thickness, surface area, container height, weight, and fill fraction. | 5 | 6 | 18 | 8.33% |

## Family: `1d_extent` (29 scenarios, 49 pairs)

### S01a (skill=`axis_comparison` | `plank_length_width` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9)

**Context1:** The oak plank is longer than the pine plank, while the pine plank is wider than the oak plank.

**Context2:** The pine plank is longer than the oak plank, while the oak plank is wider than the pine plank.

**Target1:** The pine plank is shorter than the oak plank.

**Target2:** The oak plank is shorter than the pine plank.

Review: Crossed length/width to length converse; exact word-bag swap in both contexts and targets, with shorter absent from contexts.

**Diagnostics** · `relational_inference` · `entailed` · `crossed_dimensions` — Track the queried axis. The other comparison points the opposite way in at least one context.

### S01b (skill=`axis_comparison` | `shelf_width` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:15/15, T:9/9)

**Context1:** The cedar shelf is shorter than the maple shelf, and wider than the maple shelf.

**Context2:** The cedar shelf is shorter than the maple shelf, and narrower than the maple shelf.

**Target1:** The maple shelf is narrower than the cedar shelf.

**Target2:** The maple shelf is wider than the cedar shelf.

Review: Crossed length/width querying width with reversed target subject (maple shelf), flipping wider/narrower polarity.

**Diagnostics** · `relational_inference` · `entailed` · `crossed_dimensions` — Track the queried axis. The other comparison points the opposite way in at least one context.

### S01c (skill=`axis_comparison` | `board_length_thickness` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9)

**Context1:** The walnut board is longer than the birch board, while the birch board is thicker than the walnut board.

**Context2:** The birch board is longer than the walnut board, while the walnut board is thicker than the birch board.

**Target1:** The walnut board is thinner than the birch board.

**Target2:** The birch board is thinner than the walnut board.

Review: Crossed length/thickness to thickness converse; exact word-bag swap in both contexts and targets, with thinner absent from contexts.

**Diagnostics** · `relational_inference` · `entailed` · `crossed_dimensions` — Track the queried axis. The other comparison points the opposite way in at least one context.

### S01d (skill=`axis_comparison` | `tile_width` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/9, T:9/9)

**Context1:** The slate tile is narrower than the clay tile.

**Context2:** The slate tile is wider than the clay tile.

**Target1:** The clay tile is wider than the slate tile.

**Target2:** The clay tile is narrower than the slate tile.

Review: Distractor-free width converse baseline with reversed target subject.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — Reversing the subjects converts wider to narrower and vice versa.

### S01e (skill=`axis_comparison` | `book_thickness_transfer` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:16/17, T:9/10)

**Context1:** The red book is as thick as the blue book, and thicker than the green book.

**Context2:** The red book is as thick as the blue book, and not thicker than the green book.

**Target1:** The blue book is thicker than the green book.

**Target2:** The blue book is no thicker than the green book.

Review: Boundary-safe thickness negation via equality transfer (no thicker than includes equality).

**Diagnostics** · `relational_inference` · `entailed` · `none` — Transfer the thickness comparison through equality, including the non-strict case.

### S02a (skill=`alignment` | `nail_key_endpoints` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:17/17, T:8/8)

**Context1:** Lined up side by side at one end, the straight nail sticks out past the brass key.

**Context2:** Lined up side by side at one end, the straight nail stops short of the brass key.

**Target1:** The brass key is shorter than the nail.

**Target2:** The brass key is longer than the nail.

Review: Aligned endpoint overhang diagnoses length; reversed target subject (brass key) flips polarity.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02b (skill=`alignment` | `pencil_endpoints` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:15/15, T:7/7)

**Context1:** Lined up side by side at one end, Sam's pencil is shorter than Maya's pencil.

**Context2:** Lined up side by side at one end, Maya's pencil is shorter than Sam's pencil.

**Target1:** Sam's pencil stops short of Maya's pencil.

**Target2:** Sam's pencil sticks out past Maya's pencil.

Review: Reverse observable prediction from comparative length to aligned endpoint overhang; exact word-bag swap with negative cue shorter.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02f (skill=`alignment` | `pencil_endpoints` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:15/15, T:7/7)

**Context1:** Lined up side by side at one end, Sam's pencil is shorter than Maya's pencil.

**Context2:** Lined up side by side at one end, Maya's pencil is shorter than Sam's pencil.

**Target1:** Maya's pencil sticks out past Sam's pencil.

**Target2:** Maya's pencil stops short of Sam's pencil.

Review: Matched B_A target-subject twin of S02b (Maya's pencil first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02c (skill=`alignment` | `vase_tops` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:11/11)

**Context1:** Both vases stand upright on the same flat floor. The green vase is shorter than the white vase.

**Context2:** Both vases stand upright on the same flat floor. The white vase is shorter than the green vase.

**Target1:** The green vase's top sits lower than the white vase's top.

**Target2:** The green vase's top sits higher than the white vase's top.

Review: Reverse observable prediction on a shared flat floor from height to top position; exact word-bag swap with negative cue shorter.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02g (skill=`alignment` | `vase_tops` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:11/11)

**Context1:** Both vases stand upright on the same flat floor. The green vase is shorter than the white vase.

**Context2:** Both vases stand upright on the same flat floor. The white vase is shorter than the green vase.

**Target1:** The white vase's top sits higher than the green vase's top.

**Target2:** The white vase's top sits lower than the green vase's top.

Review: Matched B_A target-subject twin of S02c (white vase first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02d (skill=`alignment` | `book_tops` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:19/19, T:9/9)

**Context1:** Both closed books lie flat on the same table. The brown book's top sits higher than the gray book's.

**Context2:** Both closed books lie flat on the same table. The brown book's top sits lower than the gray book's.

**Target1:** The gray book is thinner than the brown book.

**Target2:** The gray book is thicker than the brown book.

Review: Flat-table height observable diagnoses book thickness; reversed target subject flips higher/lower to thinner/thicker.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02e (skill=`alignment` | `board_edges` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | reference_edge=`left` | matched=`S02i`)

**Context1:** Stacked straight with left edges lined up, the bamboo board extends past the maple board's right edge.

**Context2:** Stacked straight with left edges lined up, the maple board extends past the bamboo board's right edge.

**Target1:** The maple board is narrower than the bamboo board.

**Target2:** The maple board is wider than the bamboo board.

Review: Aligned left-edge overhang diagnoses width; exact word-bag swap with maple board as fixed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02h (skill=`alignment` | `board_edges` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | reference_edge=`left` | matched=`S02j`)

**Context1:** Stacked straight with left edges lined up, the bamboo board extends past the maple board's right edge.

**Context2:** Stacked straight with left edges lined up, the maple board extends past the bamboo board's right edge.

**Target1:** The bamboo board is wider than the maple board.

**Target2:** The bamboo board is narrower than the maple board.

Review: Matched A_B target-subject twin of S02e (bamboo board first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02i (skill=`alignment` | `board_edges` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | reference_edge=`right` | matched=`S02e`)

**Context1:** Stacked straight with right edges lined up, the bamboo board extends past the maple board's left edge.

**Context2:** Stacked straight with right edges lined up, the maple board extends past the bamboo board's left edge.

**Target1:** The maple board is narrower than the bamboo board.

**Target2:** The maple board is wider than the bamboo board.

Review: Align the right edges instead of the left. The board extending farther left is wider.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S02j (skill=`alignment` | `board_edges` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | reference_edge=`right` | matched=`S02h`)

**Context1:** Stacked straight with right edges lined up, the bamboo board extends past the maple board's left edge.

**Context2:** Stacked straight with right edges lined up, the maple board extends past the bamboo board's left edge.

**Target1:** The bamboo board is wider than the maple board.

**Target2:** The bamboo board is narrower than the maple board.

Review: Align the right edges instead of the left. The board extending farther left is wider.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A common reference lets the endpoint order determine relative extent or vice versa.

### S03a (skill=`length_invariance` | `pencil_rotation_tip` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:15/17, T:11/10)

**Context1:** The red pencil and blue pencil have equal length. Alex turns the red pencil sideways.

**Context2:** The red pencil and blue pencil have equal length. Alex breaks the tip off the red pencil.

**Target1:** The red pencil is still as long as the blue pencil.

**Target2:** The red pencil is now shorter than the blue pencil.

Review: Rigid rotation preserves pencil length, whereas breaking off the tip shortens it.

**Diagnostics** · `conservation` · `entailed` · `none` — Rigid motion preserves the queried length. Removing material along that axis reduces it.

### S03b (skill=`length_invariance` | `pencil_length_height` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:16/16, T:5/4)

**Context1:** Sam lays a standing pencil flat on the desk, then checks its length tip to eraser.

**Context2:** Sam lays a standing pencil flat on the desk, then checks its height above the desk.

**Target1:** That distance stays the same.

**Target2:** That distance becomes smaller.

Review: Same rotation action in both contexts; dissociates intrinsic tip-to-eraser length (preserved) from height above desk (decreases).

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — The same rotation preserves tip-to-eraser length and reduces vertical height.

### S03c (skill=`length_invariance` | `block_flip_sanding` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:16/16, T:11/10)

**Context1:** The pine block and oak block have equal thickness. Nora flips the pine block upside down.

**Context2:** The pine block and oak block have equal thickness. Nora sands the pine block's top down.

**Target1:** The pine block is still as thick as the oak block.

**Target2:** The pine block is now thinner than the oak block.

Review: Flipping a block upside down preserves thickness, whereas sanding its top down makes it thinner.

**Diagnostics** · `conservation` · `entailed` · `none` — Rigid motion preserves the queried length. Removing material along that axis reduces it.

### S03d (skill=`length_invariance` | `board_turn_sawing` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:18/19, T:11/10)

**Context1:** The gray board and white board have equal width. Leo turns the gray board around on the table.

**Context2:** The gray board and white board have equal width. Leo saws a strip off the gray board's long side.

**Target1:** The gray board is still as wide as the white board.

**Target2:** The gray board is now narrower than the white board.

Review: Turning a flat board around preserves width, whereas sawing a strip off its long side narrows it.

**Diagnostics** · `conservation` · `entailed` · `none` — Rigid motion preserves the queried length. Removing material along that axis reduces it.

### S04a (skill=`circular_extent_relations` | `ball_circumference_diameter` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11)

**Context1:** Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.

**Context2:** Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.

**Target1:** The red ball has a smaller diameter than the blue ball.

**Target2:** The red ball has a larger diameter than the blue ball.

Review: Sphere circumference to diameter coupling; exact word-bag swap using negative cue smaller.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Radius, diameter and circumference vary together for the stated shapes.

### S04e (skill=`circular_extent_relations` | `ball_circumference_diameter` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11)

**Context1:** Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.

**Context2:** Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.

**Target1:** The blue ball has a larger diameter than the red ball.

**Target2:** The blue ball has a smaller diameter than the red ball.

Review: Matched B_A target-subject twin of S04a (blue ball first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Radius, diameter and circumference vary together for the stated shapes.

### S04b (skill=`circular_extent_relations` | `plate_diameter_perimeter` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:16/16, T:12/12)

**Context1:** Both plates are flat circles. The green plate has a larger diameter than the yellow plate.

**Context2:** Both plates are flat circles. The green plate has a smaller diameter than the yellow plate.

**Target1:** The distance around the yellow plate is shorter than the green plate's.

**Target2:** The distance around the yellow plate is longer than the green plate's.

Review: Diameter to plain-English circumference (distance around); reversed target subject flips larger/smaller to shorter/longer.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Radius, diameter and circumference vary together for the stated shapes.

### S04c (skill=`circular_extent_relations` | `coaster_radius_equality` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:14/16, T:10/9)

**Context1:** Both coasters are flat circles. The red coaster and blue coaster have equal radii.

**Context2:** Both coasters are flat circles. The red coaster and blue coaster do not have equal radii.

**Target1:** The two coasters have the same span across the center.

**Target2:** The two coasters have different spans across the center.

Review: Boundary-safe negation on circle radii mapped to plain-English diameter (span across the center).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Radius, diameter and circumference vary together for the stated shapes.

### S04d (skill=`circular_extent_relations` | `hoop_radius_diameter` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:14/14, T:10/10)

**Context1:** Both hoops are flat circles. Mia's hoop has a shorter radius than Ben's hoop.

**Context2:** Both hoops are flat circles. Mia's hoop has a longer radius than Ben's hoop.

**Target1:** Ben's hoop is wider across the center than Mia's hoop.

**Target2:** Ben's hoop is narrower across the center than Mia's hoop.

Review: Circle radius to plain-English diameter (wider/narrower across the center) with reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Radius, diameter and circumference vary together for the stated shapes.

### S01f (skill=`axis_comparison` | `tile_width` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:9/9, T:9/9 | source=`S01d`)

**Context1:** The slate tile is narrower than the clay tile.

**Context2:** The clay tile is narrower than the slate tile.

**Target1:** The clay tile is wider than the slate tile.

**Target2:** The clay tile is narrower than the slate tile.

Review: Role-swap counterpart to S01d: narrower stays fixed while the tile roles switch.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — The tile roles switch while narrower stays fixed; the target is the converse relation.

### S02k (skill=`alignment` | `nail_key_endpoints` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:8/8 | source=`S02a`)

**Context1:** Lined up side by side at one end, the straight nail sticks out past the brass key.

**Context2:** Lined up side by side at one end, the brass key sticks out past the straight nail.

**Target1:** The brass key is shorter than the nail.

**Target2:** The brass key is longer than the nail.

Review: Role-swap counterpart to S02a: the shared reference and sticks-out-past observable stay fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S04f (skill=`circular_extent_relations` | `plate_diameter_perimeter` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:12/12 | source=`S04b`)

**Context1:** Both plates are flat circles. The green plate has a larger diameter than the yellow plate.

**Context2:** Both plates are flat circles. The yellow plate has a larger diameter than the green plate.

**Target1:** The distance around the yellow plate is shorter than the green plate's.

**Target2:** The distance around the yellow plate is longer than the green plate's.

Review: Role-swap counterpart to S04b; retains its circumference targets and reverse-diagnostic direction.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S03e (skill=`length_invariance` | `pencil_rotation_tip` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:18/18, T:9/9 | source=`S03a`)

**Context1:** Both pencils start equally long. Alex turns the red pencil sideways and breaks off the blue pencil's tip.

**Context2:** Both pencils start equally long. Alex turns the blue pencil sideways and breaks off the red pencil's tip.

**Target1:** The red pencil is longer than the blue pencil.

**Target2:** The blue pencil is longer than the red pencil.

Review: Both contexts contain rotation and tip removal; swap the affected pencils. Rotation preserves length, tip loss reduces it.

**Diagnostics** · `conservation` · `entailed` · `none` — Both contexts contain a preserving and a reducing action; bind each action to its affected object.

### S03f (skill=`length_invariance` | sub=`size_change_against_fixed_reference` | `snowball_jar_opening` | design=`outcome_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:14/15, T:4/4 | time_order=`earlier_first` | matched=`S03g`)

**Context1:** The round snowball used to fit through the jar opening. Now it's too wide.

**Context2:** The round snowball used to be too wide for the jar opening. Now it fits.

**Target1:** The snowball got bigger.

**Target2:** The snowball got smaller.

Review: Use the same opening and a round snowball tested without squeezing.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A change in passage through a fixed opening implies a change in diameter for a round object.

### S03g (skill=`length_invariance` | sub=`size_change_against_fixed_reference` | `snowball_jar_opening` | design=`outcome_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:15/15, T:4/4 | time_order=`later_first` | matched=`S03f`)

**Context1:** The round snowball is too wide for the jar opening now. It used to fit.

**Context2:** The round snowball fits through the jar opening now. It used to be too wide.

**Target1:** The snowball got bigger.

**Target2:** The snowball got smaller.

Review: Report the same fit changes in reverse chronological order.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A change in passage through a fixed opening implies a change in diameter for a round object.

### S03h (skill=`length_invariance` | sub=`size_change_against_fixed_reference` | `doll_sweater_width` | design=`outcome_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:12/12, T:7/7)

**Context1:** The sweater now fits more tightly around the same plastic doll's waist.

**Context2:** The sweater now fits more loosely around the same plastic doll's waist.

**Target1:** The sweater got narrower at the waist.

**Target2:** The sweater got wider at the waist.

Review: Assume the sweater's stretch and the layers underneath stay the same.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The direction of fit depends on unchanged stretch and layers around the same doll.

### S03i (skill=`length_invariance` | sub=`size_change_against_fixed_reference` | `doll_sweater_width` | design=`dimension_change__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:16/16, T:5/5)

**Context1:** The sweater got narrower at the waist. Mia puts it back on the same plastic doll.

**Context2:** The sweater got wider at the waist. Mia puts it back on the same plastic doll.

**Target1:** It fits more tightly now.

**Target2:** It fits more loosely now.

Review: Reverse the question in S03h with the same assumptions about stretch and layers.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The direction of fit depends on unchanged stretch and layers around the same doll.

### S03j (skill=`length_invariance` | sub=`size_change_against_fixed_reference` | `doll_skirt_length` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:4/4)

**Context1:** The skirt sits at the doll's waist. It used to reach her knees. Now it reaches her ankles.

**Context2:** The skirt sits at the doll's waist. It used to reach her ankles. Now it reaches her knees.

**Target1:** The skirt got longer.

**Target2:** The skirt got shorter.

Review: Hold the waistband at the same height and swap the earlier and later hem positions.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The ankles are farther from the waist than the knees on the same doll.

### S03k (skill=`length_invariance` | sub=`temporal_size_comparison` | `balloon_fruit_sizes` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:3/3 | time_order=`earlier_first` | matched=`S03l`)

**Context1:** Earlier the balloon was the size of a grape. Now it's the size of a melon.

**Context2:** Earlier the balloon was the size of a melon. Now it's the size of a grape.

**Target1:** The balloon grew.

**Target2:** The balloon shrank.

Review: Compare the same object's two sizes. Only the assignment to earlier and later changes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03l (skill=`length_invariance` | sub=`temporal_size_comparison` | `balloon_fruit_sizes` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:3/3 | time_order=`later_first` | matched=`S03k`)

**Context1:** Now the balloon is the size of a melon. Earlier it was the size of a grape.

**Context2:** Now the balloon is the size of a grape. Earlier it was the size of a melon.

**Target1:** The balloon grew.

**Target2:** The balloon shrank.

Review: Mention the later size first while preserving both observations and outcomes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03m (skill=`length_invariance` | sub=`temporal_size_comparison` | `toy_train_bridge` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | time_order=`earlier_first` | matched=`S03n`)

**Context1:** At first the toy train was longer than the bridge. Now it's shorter than the bridge.

**Context2:** At first the toy train was shorter than the bridge. Now it's longer than the bridge.

**Target1:** The train got shorter.

**Target2:** The train got longer.

Review: Compare the same object's two sizes. Only the assignment to earlier and later changes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03n (skill=`length_invariance` | sub=`temporal_size_comparison` | `toy_train_bridge` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | time_order=`later_first` | matched=`S03m`)

**Context1:** Now the toy train is shorter than the bridge. At first it was longer than the bridge.

**Context2:** Now the toy train is longer than the bridge. At first it was shorter than the bridge.

**Target1:** The train got shorter.

**Target2:** The train got longer.

Review: Mention the later size first while preserving both observations and outcomes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03o (skill=`length_invariance` | sub=`temporal_size_comparison` | `book_stack_lamp` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | time_order=`earlier_first` | matched=`S03p`)

**Context1:** Yesterday the stack of books was shorter than the lamp. Today it's taller than the lamp.

**Context2:** Yesterday the stack of books was taller than the lamp. Today it's shorter than the lamp.

**Target1:** The stack got taller.

**Target2:** The stack got shorter.

Review: Compare the same object's two sizes. Only the assignment to earlier and later changes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03p (skill=`length_invariance` | sub=`temporal_size_comparison` | `book_stack_lamp` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | time_order=`later_first` | matched=`S03o`)

**Context1:** Today the stack of books is taller than the lamp. Yesterday it was shorter than the lamp.

**Context2:** Today the stack of books is shorter than the lamp. Yesterday it was taller than the lamp.

**Target1:** The stack got taller.

**Target2:** The stack got shorter.

Review: Mention the later size first while preserving both observations and outcomes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03q (skill=`length_invariance` | sub=`temporal_size_comparison` | `puddle_bench_width` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:4/4 | time_order=`earlier_first` | matched=`S03r`)

**Context1:** This morning the puddle was wider than the bench. Now it's narrower than the bench.

**Context2:** This morning the puddle was narrower than the bench. Now it's wider than the bench.

**Target1:** The puddle got narrower.

**Target2:** The puddle got wider.

Review: Compare the same object's two sizes. Only the assignment to earlier and later changes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03r (skill=`length_invariance` | sub=`temporal_size_comparison` | `puddle_bench_width` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | time_order=`later_first` | matched=`S03q`)

**Context1:** Now the puddle is narrower than the bench. This morning it was wider than the bench.

**Context2:** Now the puddle is wider than the bench. This morning it was narrower than the bench.

**Target1:** The puddle got narrower.

**Target2:** The puddle got wider.

Review: Mention the later size first while preserving both observations and outcomes.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The direction of change follows from the earlier and later sizes against fixed references.

### S03s (skill=`length_invariance` | sub=`addition_and_removal` | `snowball_outer_layer` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:9/9, T:4/4 | synonym_predicate=`base` | matched=`S03t`)

**Context1:** Maya adds a layer of snow to the snowball.

**Context2:** Maya removes a layer of snow from the snowball.

**Target1:** The snowball gets bigger.

**Target2:** The snowball gets smaller.

Review: Adding or removing an outer layer changes the snowball's diameter.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Adding an outer layer increases diameter and removing one decreases it.

### S03t (skill=`length_invariance` | sub=`addition_and_removal` | `snowball_outer_layer` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:9/9, T:4/4 | synonym_predicate=`synonym` | matched=`S03s`)

**Context1:** Maya puts a layer of snow on the snowball.

**Context2:** Maya takes a layer of snow off the snowball.

**Target1:** The snowball gets bigger.

**Target2:** The snowball gets smaller.

Review: Change the action wording. Adding or removing an outer layer changes the snowball's diameter.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Adding an outer layer increases diameter and removing one decreases it.

### S03u (skill=`length_invariance` | sub=`addition_and_removal` | `party_balloon_air` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:9/8, T:4/4 | synonym_predicate=`base` | matched=`S03v`)

**Context1:** Leo lets air out of a partly filled balloon.

**Context2:** Leo blows air into a partly filled balloon.

**Target1:** The balloon gets smaller.

**Target2:** The balloon gets bigger.

Review: Assume a stretchy party balloon with room to expand.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

### S03v (skill=`length_invariance` | sub=`addition_and_removal` | `party_balloon_air` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:8/8, T:4/4 | synonym_predicate=`synonym` | matched=`S03u`)

**Context1:** Leo releases air from a partly filled balloon.

**Context2:** Leo pumps air into a partly filled balloon.

**Target1:** The balloon gets smaller.

**Target2:** The balloon gets bigger.

Review: Change the action wording. Assume a stretchy party balloon with room to expand.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

### S03w (skill=`length_invariance` | sub=`addition_and_removal` | `leaf_pile_raking` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:6/6, T:4/4 | synonym_predicate=`base` | matched=`S03x`)

**Context1:** Mia rakes leaves onto the pile.

**Context2:** Mia rakes leaves off the pile.

**Target1:** The pile gets bigger.

**Target2:** The pile gets smaller.

Review: Assume loose leaves without packing down the pile.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

### S03x (skill=`length_invariance` | sub=`addition_and_removal` | `leaf_pile_raking` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:6/6, T:4/4 | synonym_predicate=`synonym` | matched=`S03w`)

**Context1:** Mia puts leaves on the pile.

**Context2:** Mia takes leaves off the pile.

**Target1:** The pile gets bigger.

**Target2:** The pile gets smaller.

Review: Change the action wording. Assume loose leaves without packing down the pile.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

### S03y (skill=`length_invariance` | sub=`addition_and_removal` | `yarn_ball_winding` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:9/9, T:6/6 | synonym_predicate=`base` | matched=`S03z`)

**Context1:** Ben unwinds a layer from his ball of yarn.

**Context2:** Ben winds a layer onto his ball of yarn.

**Target1:** The ball of yarn gets smaller.

**Target2:** The ball of yarn gets bigger.

Review: Assume a roughly round ball with each layer wound equally tightly.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

### S03z (skill=`length_invariance` | sub=`addition_and_removal` | `yarn_ball_winding` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:9/9, T:6/6 | synonym_predicate=`synonym` | matched=`S03y`)

**Context1:** Ben takes a layer off his ball of yarn.

**Context2:** Ben wraps a layer around his ball of yarn.

**Target1:** The ball of yarn gets smaller.

**Target2:** The ball of yarn gets bigger.

Review: Change the action wording. Assume a roughly round ball with each layer wound equally tightly.

**Diagnostics** · `physical_relation` · `plausible` · `none` — The expected size change depends on ordinary elasticity or packing conditions.

## Family: `area` (18 scenarios, 63 pairs)

### S05a (skill=`covering_area` | `towel_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:12/12 | context_voice=`active` | matched=`S05f`)

**Context1:** Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.

**Target1:** The blue towel has a smaller surface area than the red towel.

**Target2:** The blue towel has a larger surface area than the red towel.

Review: Flat unfolded covering with overhang diagnoses 2D surface area; exact word-bag swap with reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05e (skill=`covering_area` | `towel_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:12/12 | context_voice=`active` | matched=`S05g`)

**Context1:** Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.

**Target1:** The red towel has a larger surface area than the blue towel.

**Target2:** The red towel has a smaller surface area than the blue towel.

Review: Matched A_B target-subject twin of S05a (red towel first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05b (skill=`covering_area` | `rug_overhang_equality` | design=`outcome_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`forward` | words=C:18/18, T:11/11)

**Context1:** Laid flat on the floor, the green rug covers the tan rug with extra rug past every edge.

**Context2:** Laid flat on the floor, the green rug matches the tan rug edge for edge with no overhang.

**Target1:** The green rug has a larger area than the tan rug.

**Target2:** The green rug has the same area as the tan rug.

Review: Contrasts complete overhang against exact edge-for-edge alignment (larger vs. equal area).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05c (skill=`covering_area` | `square_napkin_covering` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The white napkin has a smaller area than the yellow napkin.

**Target1:** Laid flat, the white napkin can completely cover the yellow napkin.

**Target2:** Laid flat, the white napkin cannot completely cover the yellow napkin.

Review: Reverse covering prediction restricted to similar shapes (flat squares), where larger area strictly implies covering.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05d (skill=`covering_area` | `centered_coaster_covering` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:16/18, T:11/10 | context_voice=`active` | matched=`S05m`)

**Context1:** Both coasters are flat circles. Centered on top, the oak coaster hides the pine coaster completely.

**Context2:** Both coasters are flat circles. Centered on top, the oak coaster does not hide the pine coaster completely.

**Target1:** The oak coaster's area is no smaller than the pine coaster's.

**Target2:** The oak coaster's area is smaller than the pine coaster's.

Review: Boundary-safe negation on centered flat circles (hiding completely implies >= area; not hiding implies < area).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05f (skill=`covering_area` | `towel_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:12/12 | context_voice=`passive` | matched=`S05a`)

**Context1:** Laid flat without folding, the blue towel is completely covered by the red towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the red towel is completely covered by the blue towel with extra cloth sticking out.

**Target1:** The blue towel has a smaller surface area than the red towel.

**Target2:** The blue towel has a larger surface area than the red towel.

Review: In the passive covering clause the smaller towel is the grammatical subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05g (skill=`covering_area` | `towel_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:12/12 | context_voice=`passive` | matched=`S05e`)

**Context1:** Laid flat without folding, the blue towel is completely covered by the red towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the red towel is completely covered by the blue towel with extra cloth sticking out.

**Target1:** The red towel has a larger surface area than the blue towel.

**Target2:** The red towel has a smaller surface area than the blue towel.

Review: In the passive covering clause the smaller towel is the grammatical subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S06a (skill=`dimension_area` | `rug_width_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | width_comparative=`wider` | matched=`S06j`)

**Context1:** Both rectangular rugs have equal length. The red rug is wider than the blue rug.

**Context2:** Both rectangular rugs have equal length. The blue rug is wider than the red rug.

**Target1:** The blue rug covers less floor area than the red rug.

**Target2:** The blue rug covers more floor area than the red rug.

Review: Single-axis rectangular scaling (fixed length, varied width); exact word-bag swap with reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06g (skill=`dimension_area` | `rug_width_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | width_comparative=`wider` | matched=`S06k`)

**Context1:** Both rectangular rugs have equal length. The red rug is wider than the blue rug.

**Context2:** Both rectangular rugs have equal length. The blue rug is wider than the red rug.

**Target1:** The red rug covers more floor area than the blue rug.

**Target2:** The red rug covers less floor area than the blue rug.

Review: Matched A_B target-subject twin of S06a (red rug first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06b (skill=`dimension_area` | `tabletop_length_area` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:10/10)

**Context1:** Both rectangular tabletops have equal width. Maya's tabletop is shorter than Leo's tabletop.

**Context2:** Both rectangular tabletops have equal width. Maya's tabletop is longer than Leo's tabletop.

**Target1:** Leo's tabletop has a larger top area than Maya's tabletop.

**Target2:** Leo's tabletop has a smaller top area than Maya's tabletop.

Review: Single-axis rectangular scaling (fixed width, varied length) with reversed target subject flipping shorter/longer to larger/smaller.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06c (skill=`dimension_area` | `poster_width_area` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:13/13, T:9/9)

**Context1:** Both rectangular posters have equal length. Sam's poster is narrower than Nia's poster.

**Context2:** Both rectangular posters have equal length. Nia's poster is narrower than Sam's poster.

**Target1:** Nia's poster has a larger area than Sam's poster.

**Target2:** Sam's poster has a larger area than Nia's poster.

Review: Exact word-bag swap in both contexts and targets; negative cue narrower maps to larger area on the other poster.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06d (skill=`dimension_area` | `mat_area_width` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9)

**Context1:** Both rectangular mats have equal length. The gray mat has a smaller area than the tan mat.

**Context2:** Both rectangular mats have equal length. The gray mat has a larger area than the tan mat.

**Target1:** The gray mat is narrower than the tan mat.

**Target2:** The gray mat is wider than the tan mat.

Review: Reverse diagnosis: equal rectangular length plus comparative area determines comparative width.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06e (skill=`dimension_area` | `round_tabletop_paint` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12)

**Context1:** Both flat circular tabletops get the same thickness of paint. Ana's tabletop is wider than Ben's.

**Context2:** Both flat circular tabletops get the same thickness of paint. Ben's tabletop is wider than Ana's.

**Target1:** Ben's tabletop needs less paint for one even coat than Ana's tabletop.

**Target2:** Ben's tabletop needs more paint for one even coat than Ana's tabletop.

Review: Circular area scaling with explicitly equal paint thickness on both tops; exact word-bag swap with reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The stated equal paint thickness makes paint needed for a coat track the circular top area in the intended idealized setting.

### S06h (skill=`dimension_area` | `round_tabletop_paint` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12)

**Context1:** Both flat circular tabletops get the same thickness of paint. Ana's tabletop is wider than Ben's.

**Context2:** Both flat circular tabletops get the same thickness of paint. Ben's tabletop is wider than Ana's.

**Target1:** Ana's tabletop needs more paint for one even coat than Ben's tabletop.

**Target2:** Ana's tabletop needs less paint for one even coat than Ben's tabletop.

Review: Matched A_B target-subject twin of S06e (Ana's tabletop first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The stated equal paint thickness makes paint needed for a coat track the circular top area in the intended idealized setting.

### S06f (skill=`dimension_area` | `garden_bed_ground_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11)

**Context1:** Both flat garden beds are rectangles of equal width. Sam's bed is longer than Maya's bed.

**Context2:** Both flat garden beds are rectangles of equal width. Maya's bed is longer than Sam's bed.

**Target1:** Sam's bed has more ground space to plant flowers than Maya's.

**Target2:** Sam's bed has less ground space to plant flowers than Maya's.

Review: Functional everyday area consequence (ground space to plant flowers avoids discrete packing and vertical stacking loopholes); exact word-bag swap.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06i (skill=`dimension_area` | `garden_bed_ground_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11)

**Context1:** Both flat garden beds are rectangles of equal width. Sam's bed is longer than Maya's bed.

**Context2:** Both flat garden beds are rectangles of equal width. Maya's bed is longer than Sam's bed.

**Target1:** Maya's bed has less ground space to plant flowers than Sam's.

**Target2:** Maya's bed has more ground space to plant flowers than Sam's.

Review: Matched B_A target-subject twin of S06f (Maya's bed first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06j (skill=`dimension_area` | `rug_width_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | width_comparative=`narrower` | matched=`S06a`)

**Context1:** Both rectangular rugs have equal length. The blue rug is narrower than the red rug.

**Context2:** Both rectangular rugs have equal length. The red rug is narrower than the blue rug.

**Target1:** The blue rug covers less floor area than the red rug.

**Target2:** The blue rug covers more floor area than the red rug.

Review: Reverse the subjects and use narrower to preserve the width ordering and the area targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06k (skill=`dimension_area` | `rug_width_area` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | width_comparative=`narrower` | matched=`S06g`)

**Context1:** Both rectangular rugs have equal length. The blue rug is narrower than the red rug.

**Context2:** Both rectangular rugs have equal length. The red rug is narrower than the blue rug.

**Target1:** The red rug covers more floor area than the blue rug.

**Target2:** The red rug covers less floor area than the blue rug.

Review: Reverse the subjects and use narrower to preserve the width ordering and the area targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S07a (skill=`thickness_area_dissociation` | `board_thickness_top_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:19/19, T:8/9 | clause_order=`equality_first` | matched=`S07e`)

**Context1:** Two flat rectangular boards match in length and width, but the oak board is thicker than the pine board.

**Context2:** Two flat rectangular boards match in length and thickness, but the oak board is wider than the pine board.

**Target1:** Both boards have the same top surface area.

**Target2:** The oak board has a larger top surface area.

Review: Thickness dissociation: both contexts use positive comparatives (thicker vs. wider), but only width increases top surface area.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S07b (skill=`thickness_area_dissociation` | `book_thickness_cover_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:8/9 | clause_order=`equality_first` | matched=`S07f`)

**Context1:** Two rectangular books match in length and width, while the green book is thinner than the red book.

**Context2:** Two rectangular books match in width and thickness, while the green book is shorter than the red book.

**Target1:** Both books have the same front cover area.

**Target2:** The green book has a smaller front cover area.

Review: Negative-comparative thickness dissociation (thinner vs. shorter) on everyday front cover area.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S07c (skill=`thickness_area_dissociation` | `tile_sanding_top_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:16/17, T:8/7 | context_voice=`active` | matched=`S07h`)

**Context1:** Two identical rectangular tiles lie flat. Mia sands the clay tile's bottom to make it thinner.

**Context2:** Two identical rectangular tiles lie flat. Mia sands the clay tile's side edge to make it narrower.

**Target1:** The clay tile's top area stays the same.

**Target2:** The clay tile's top area becomes smaller.

Review: Same verb (sands) in both contexts; reducing thickness preserves top area whereas reducing width shrinks it.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S07d (skill=`thickness_area_dissociation` | `tray_thickness_usable_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:20/20, T:8/8)

**Context1:** Both trays have rectangular inside bottoms of equal length and width. The blue tray is thicker than the gray tray.

**Context2:** Both trays have rectangular inside bottoms of equal length. The blue tray's inside bottom is narrower than the gray tray's.

**Target1:** Both trays have the same inside bottom area.

**Target2:** The blue tray has less inside bottom area.

Review: Inside-bottom dimensions determine the queried area; tray thickness is irrelevant and no cup-packing inference is required.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — The context specifies rectangular inside-bottom dimensions, so exterior rims and cup packing do not affect the queried area.

### S07e (skill=`thickness_area_dissociation` | `board_thickness_top_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:19/19, T:8/9 | clause_order=`comparison_first` | matched=`S07a`)

**Context1:** The oak board is thicker than the pine board, but both flat rectangular boards match in length and width.

**Context2:** The oak board is wider than the pine board, but both flat rectangular boards match in length and thickness.

**Target1:** Both boards have the same top surface area.

**Target2:** The oak board has a larger top surface area.

Review: Move the comparative before but and the equal dimensions after it. Keep the board targets fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S07f (skill=`thickness_area_dissociation` | `book_thickness_cover_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:8/9 | clause_order=`comparison_first` | matched=`S07b`)

**Context1:** The green book is thinner than the red book, while both rectangular books match in length and width.

**Context2:** The green book is shorter than the red book, while both rectangular books match in width and thickness.

**Target1:** Both books have the same front cover area.

**Target2:** The green book has a smaller front cover area.

Review: Move the comparative before while and the equal dimensions after it. Keep the book targets fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S08a (skill=`area_conservation` | `tile_rearrangement` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/18, T:7/6 | context_voice=`active` | matched=`S08o`)

**Context1:** Keeping matching square tiles flat with no overlap, Sam moves them all from a long row into a square.

**Context2:** Keeping matching square tiles flat with no overlap, Sam lays them in a long row, then removes one.

**Target1:** The total covered area stays the same.

**Target2:** The total covered area becomes smaller.

Review: Rearranging identical flat non-overlapping tiles preserves total area, whereas removing a tile reduces it.

**Diagnostics** · `conservation` · `entailed` · `none` — Keeping all the material without overlap preserves total area. Removal reduces it.

### S08b (skill=`area_conservation` | `tile_rearrangement` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:19/19, T:5/4 | context_voice=`active` | matched=`S08p`)

**Context1:** Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the covered area.

**Context2:** Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the overall length.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes smaller.

Review: Same rearrangement action in both contexts; dissociates covered area (preserved) from overall layout length (decreases).

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Matching square tiles stay flat with no overlap; rearrangement preserves covered area while shortening the row's overall span.

### S08c (skill=`area_conservation` | `paper_cutting` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/18, T:8/7)

**Context1:** Leo cuts a flat sheet of paper in half and lays both pieces flat side by side without overlap.

**Context2:** Leo cuts a flat sheet of paper in half and throws one piece away into the trash bin.

**Target1:** The remaining paper's total area stays the same.

**Target2:** The remaining paper's total area becomes smaller.

Review: Both contexts include cutting the paper in half (blocking a cut->smaller shortcut); keeping both pieces flat vs. discarding one drives the contrast.

**Diagnostics** · `conservation` · `entailed` · `none` — Keeping all the material without overlap preserves total area. Removal reduces it.

### S08d (skill=`area_conservation` | `patio_tiling` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | tile_count_basis=`used` | matched=`S08f`)

**Context1:** Using identical flat tiles with no gaps or overlap, Ana's patio uses fewer tiles than Ben's patio.

**Context2:** Using identical flat tiles with no gaps or overlap, Ben's patio uses fewer tiles than Ana's patio.

**Target1:** Ana's patio has a smaller area than Ben's patio.

**Target2:** Ana's patio has a larger area than Ben's patio.

Review: Qualitative tiling comparison with no gaps or overlap; exact word-bag swap using negative cue fewer.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — With equal tiles and no gaps or overlaps, tile count orders covered area.

### S08e (skill=`area_conservation` | `patio_tiling` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | tile_count_basis=`used` | matched=`S08g`)

**Context1:** Using identical flat tiles with no gaps or overlap, Ana's patio uses fewer tiles than Ben's patio.

**Context2:** Using identical flat tiles with no gaps or overlap, Ben's patio uses fewer tiles than Ana's patio.

**Target1:** Ben's patio has a larger area than Ana's patio.

**Target2:** Ben's patio has a smaller area than Ana's patio.

Review: Matched B_A target-subject twin of S08d (Ben's patio first in targets) on the same variable-swap contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — With equal tiles and no gaps or overlaps, tile count orders covered area.

### S08f (skill=`area_conservation` | `patio_tiling` | design=`role_swap__concept_swap__remaining_tiles` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:9/9 | tile_count_basis=`remaining` | matched=`S08d`)

**Context1:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ben has fewer left than Ana.

**Context2:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ana has fewer left than Ben.

**Target1:** Ana's patio has a smaller area than Ben's patio.

**Target2:** Ana's patio has a larger area than Ben's patio.

Review: Fewer tiles left means more tiles laid, given equal starting packs and no waste.

**Diagnostics** · `relational_inference` · `entailed` · `none` — With equal stocks and no waste, fewer tiles left means a larger covered area.

### S08g (skill=`area_conservation` | `patio_tiling` | design=`role_swap__concept_swap__remaining_tiles` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:9/9 | tile_count_basis=`remaining` | matched=`S08e`)

**Context1:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ben has fewer left than Ana.

**Context2:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ana has fewer left than Ben.

**Target1:** Ben's patio has a larger area than Ana's patio.

**Target2:** Ben's patio has a smaller area than Ana's patio.

Review: Fewer tiles left means more tiles laid, given equal starting packs and no waste.

**Diagnostics** · `relational_inference` · `entailed` · `none` — With equal stocks and no waste, fewer tiles left means a larger covered area.

### S05h (skill=`covering_area` | `square_napkin_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11 | source=`S05c`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The yellow napkin has a larger area than the white napkin.

**Target1:** Laid flat, the white napkin can completely cover the yellow napkin.

**Target2:** Laid flat, the white napkin cannot completely cover the yellow napkin.

Review: Role-swap counterpart to S05c; similar square shapes make the covering inference determinate.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S06l (skill=`dimension_area` | `rug_width_area` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | source=`S06a`)

**Context1:** Both rectangular rugs have equal length. The red rug is wider than the blue rug.

**Context2:** Both rectangular rugs have equal length. The blue rug is wider than the red rug.

**Target1:** The blue rug covers less floor area than the red rug.

**Target2:** The red rug covers less floor area than the blue rug.

Review: Target entity-swap counterpart to S06a/g; retains the rug-width contexts and less-floor-area predicate.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S07g (skill=`thickness_area_dissociation` | `tile_sanding_top_area` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:16/16, T:12/12 | context_voice=`active` | matched=`S07i` | source=`S07c` | action_order=`preserving_first`)

**Context1:** Identical rectangular tiles lie flat. Mia sands the red tile thinner and the blue tile narrower.

**Context2:** Identical rectangular tiles lie flat. Mia sands the blue tile thinner and the red tile narrower.

**Target1:** The red tile has a larger top area than the blue tile.

**Target2:** The blue tile has a larger top area than the red tile.

Review: Assign thinning and narrowing to opposite tiles. Thickness reduction preserves top area; width reduction shrinks it.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Track which tile is thinned and which is narrowed; only the in-plane change reduces top area.

### S08h (skill=`area_conservation` | `paper_cutting` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:18/18, T:11/11 | source=`S08c` | action_order=`preserving_first`)

**Context1:** Sam cuts identical red and blue sheets in half, keeps both red halves, and discards one blue half.

**Context2:** Sam cuts identical red and blue sheets in half, keeps both blue halves, and discards one red half.

**Target1:** The remaining red paper has more area than the blue paper.

**Target2:** The remaining blue paper has more area than the red paper.

Review: Both sheets are cut; swap which retains both halves. Compare remaining material area, independent of arrangement.

**Diagnostics** · `conservation` · `entailed` · `none` — Both contexts contain a preserving and a reducing action; bind each action to its affected object.

### S05i (skill=`covering_area` | `towel_covering` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:12/12 | context_voice=`active` | matched=`S05j` | source=`S05a`)

**Context1:** Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.

**Target1:** The blue towel has a smaller surface area than the red towel.

**Target2:** The red towel has a smaller surface area than the blue towel.

Review: Target entity-swap counterpart to S05a; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05j (skill=`covering_area` | `towel_covering` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:12/12 | context_voice=`passive` | matched=`S05i` | source=`S05f`)

**Context1:** Laid flat without folding, the blue towel is completely covered by the red towel with extra cloth sticking out.

**Context2:** Laid flat without folding, the red towel is completely covered by the blue towel with extra cloth sticking out.

**Target1:** The blue towel has a smaller surface area than the red towel.

**Target2:** The red towel has a smaller surface area than the blue towel.

Review: Target entity-swap counterpart to S05f; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05k (skill=`covering_area` | `square_napkin_covering` | design=`polarity_flip__variable_swap` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11 | source=`S05c`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The white napkin has a smaller area than the yellow napkin.

**Target1:** Laid flat, the white napkin can completely cover the yellow napkin.

**Target2:** Laid flat, the yellow napkin can completely cover the white napkin.

Review: Target entity-swap counterpart to S05c; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05l (skill=`covering_area` | `square_napkin_covering` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11 | source=`S05h`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The yellow napkin has a larger area than the white napkin.

**Target1:** Laid flat, the white napkin can completely cover the yellow napkin.

**Target2:** Laid flat, the yellow napkin can completely cover the white napkin.

Review: Target entity-swap counterpart to S05h; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S06m (skill=`dimension_area` | `tabletop_length_area` | design=`polarity_flip__variable_swap` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:10/10 | source=`S06b`)

**Context1:** Both rectangular tabletops have equal width. Maya's tabletop is shorter than Leo's tabletop.

**Context2:** Both rectangular tabletops have equal width. Maya's tabletop is longer than Leo's tabletop.

**Target1:** Leo's tabletop has a larger top area than Maya's tabletop.

**Target2:** Maya's tabletop has a larger top area than Leo's tabletop.

Review: Target entity-swap counterpart to S06b; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06n (skill=`dimension_area` | `mat_area_width` | design=`polarity_flip__variable_swap` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9 | source=`S06d`)

**Context1:** Both rectangular mats have equal length. The gray mat has a smaller area than the tan mat.

**Context2:** Both rectangular mats have equal length. The gray mat has a larger area than the tan mat.

**Target1:** The gray mat is narrower than the tan mat.

**Target2:** The tan mat is narrower than the gray mat.

Review: Target entity-swap counterpart to S06d; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S06o (skill=`dimension_area` | `garden_bed_ground_area` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11 | source=`S06f`)

**Context1:** Both flat garden beds are rectangles of equal width. Sam's bed is longer than Maya's bed.

**Context2:** Both flat garden beds are rectangles of equal width. Maya's bed is longer than Sam's bed.

**Target1:** Sam's bed has more ground space to plant flowers than Maya's.

**Target2:** Maya's bed has more ground space to plant flowers than Sam's.

Review: Target entity-swap counterpart to S06f; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For rectangles with one equal axis, the other axis orders the areas.

### S08i (skill=`area_conservation` | `patio_tiling` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | source=`S08d`)

**Context1:** Using identical flat tiles with no gaps or overlap, Ana's patio uses fewer tiles than Ben's patio.

**Context2:** Using identical flat tiles with no gaps or overlap, Ben's patio uses fewer tiles than Ana's patio.

**Target1:** Ana's patio has a smaller area than Ben's patio.

**Target2:** Ben's patio has a smaller area than Ana's patio.

Review: Target entity-swap counterpart to S08d; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — With equal tiles and no gaps or overlaps, tile count orders covered area.

### S08j (skill=`area_conservation` | `patio_tiling` | design=`role_swap__variable_swap__remaining_tiles` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:9/9 | source=`S08f`)

**Context1:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ben has fewer left than Ana.

**Context2:** Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ana has fewer left than Ben.

**Target1:** Ana's patio has a smaller area than Ben's patio.

**Target2:** Ben's patio has a smaller area than Ana's patio.

Review: Target entity-swap counterpart to S08f; preserve the contexts and geometric or inventory inference.

**Diagnostics** · `relational_inference` · `entailed` · `none` — With equal stocks and no waste, fewer tiles left means a larger covered area.

### S07h (skill=`thickness_area_dissociation` | `tile_sanding_top_area` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/19, T:8/7 | context_voice=`passive` | matched=`S07c`)

**Context1:** Two identical rectangular tiles lie flat. The clay tile's bottom is sanded by Mia to make it thinner.

**Context2:** Two identical rectangular tiles lie flat. The clay tile's side edge is sanded by Mia to make it narrower.

**Target1:** The clay tile's top area stays the same.

**Target2:** The clay tile's top area becomes smaller.

Review: Passive sanding counterpart to S07c; the affected surface and the inferred top area are unchanged.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S07i (skill=`thickness_area_dissociation` | `tile_sanding_top_area` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:20/20, T:12/12 | context_voice=`passive` | matched=`S07g` | source=`S07c`)

**Context1:** Identical rectangular tiles lie flat. The red tile is sanded thinner and the blue tile is sanded narrower by Mia.

**Context2:** Identical rectangular tiles lie flat. The blue tile is sanded thinner and the red tile is sanded narrower by Mia.

**Target1:** The red tile has a larger top area than the blue tile.

**Target2:** The blue tile has a larger top area than the red tile.

Review: Passive action-assignment counterpart to S07g; both thinning and narrowing remain explicit.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Thickness does not affect the face area. Changing an in-plane extent does.

### S08k (skill=`area_conservation` | `paper_cutting` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:17/16, T:8/7 | context_voice=`active` | matched=`S08l` | source=`S08c`)

**Context1:** Leo halves a flat sheet of paper and lays both pieces flat side by side without overlap.

**Context2:** Leo halves a flat sheet of paper and throws one piece away into the trash bin.

**Target1:** The remaining paper's total area stays the same.

**Target2:** The remaining paper's total area becomes smaller.

Review: Compact active baseline for the matched paper-cutting voice comparison; halving retains the original meaning.

**Diagnostics** · `conservation` · `entailed` · `none` — Keeping all the material without overlap preserves total area. Removal reduces it.

### S08l (skill=`area_conservation` | `paper_cutting` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/18, T:8/7 | context_voice=`passive` | matched=`S08k` | source=`S08c`)

**Context1:** A flat sheet of paper is halved by Leo; both pieces are laid flat side by side without overlap.

**Context2:** A flat sheet of paper is halved by Leo; one piece is thrown away into the trash bin.

**Target1:** The remaining paper's total area stays the same.

**Target2:** The remaining paper's total area becomes smaller.

Review: Passive counterpart to S08k; keeping both halves versus discarding one is unchanged.

**Diagnostics** · `conservation` · `entailed` · `none` — Keeping all the material without overlap preserves total area. Removal reduces it.

### S08m (skill=`area_conservation` | `paper_cutting` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:16/16, T:11/11 | context_voice=`active` | matched=`S08n` | source=`S08h`)

**Context1:** Sam halves identical red and blue sheets, keeps both red halves, and discards one blue half.

**Context2:** Sam halves identical red and blue sheets, keeps both blue halves, and discards one red half.

**Target1:** The remaining red paper has more area than the blue paper.

**Target2:** The remaining blue paper has more area than the red paper.

Review: Compact active baseline for the assigned-paper voice comparison; both contexts still contain the same operations.

**Diagnostics** · `conservation` · `entailed` · `none` — Both contexts contain a preserving and a reducing action; bind each action to its affected object.

### S08n (skill=`area_conservation` | `paper_cutting` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:20/20, T:11/11 | context_voice=`passive` | matched=`S08m` | source=`S08h`)

**Context1:** Identical red and blue sheets are halved by Sam; both red halves are kept and one blue half is discarded.

**Context2:** Identical red and blue sheets are halved by Sam; both blue halves are kept and one red half is discarded.

**Target1:** The remaining red paper has more area than the blue paper.

**Target2:** The remaining blue paper has more area than the red paper.

Review: Passive counterpart to S08m; the retained paper colors and target entity swaps are preserved.

**Diagnostics** · `conservation` · `entailed` · `none` — Both contexts contain a preserving and a reducing action; bind each action to its affected object.

### S08o (skill=`area_conservation` | `tile_rearrangement` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/20, T:7/6 | context_voice=`passive` | matched=`S08a`)

**Context1:** Matching square tiles are moved by Sam from a long row into a square, staying flat with no overlap.

**Context2:** Matching square tiles are laid by Sam in a long row, staying flat with no overlap, then one is removed.

**Target1:** The total covered area stays the same.

**Target2:** The total covered area becomes smaller.

Review: Passive counterpart to S08a; both layouts explicitly stay flat with no overlap, retaining the rearrangement/removal contrast.

**Diagnostics** · `conservation` · `entailed` · `none` — Keeping all the material without overlap preserves total area. Removal reduces it.

### S08p (skill=`area_conservation` | `tile_rearrangement` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:20/20, T:5/4 | context_voice=`passive` | matched=`S08b`)

**Context1:** Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks covered area.

**Context2:** Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks overall length.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes smaller.

Review: Passive counterpart to S08b; matching square tiles stay flat without overlap, while only the queried property changes.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Matching square tiles stay flat with no overlap; rearrangement preserves covered area while shortening the row's overall span.

### S05m (skill=`covering_area` | `centered_coaster_covering` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/18, T:11/10 | context_voice=`passive` | matched=`S05d`)

**Context1:** Both coasters are flat circles. Centered underneath, the pine coaster is completely hidden by the oak coaster.

**Context2:** Both coasters are flat circles. Centered underneath, the pine coaster is not completely hidden by the oak coaster.

**Target1:** The oak coaster's area is no smaller than the pine coaster's.

**Target2:** The oak coaster's area is smaller than the pine coaster's.

Review: Passive counterpart to S05d: the pine coaster is hidden by the oak, retaining centered alignment and the equality boundary.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05n (skill=`covering_area` | `square_napkin_covering` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9 | target_voice=`active` | matched=`S05o` | source=`S05c`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The white napkin has a smaller area than the yellow napkin.

**Target1:** The white napkin can completely cover the yellow napkin.

**Target2:** The white napkin cannot completely cover the yellow napkin.

Review: Compact active-target baseline for S05c; flatness is already explicit in both contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05o (skill=`covering_area` | `square_napkin_covering` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11 | target_voice=`passive` | matched=`S05n` | source=`S05c`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The white napkin has a smaller area than the yellow napkin.

**Target1:** The yellow napkin can be completely covered by the white napkin.

**Target2:** The yellow napkin cannot be completely covered by the white napkin.

Review: Passive-target counterpart to S05n; hold the contexts and physical covering direction fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Use planar coverage. The reverse implication relies on the specified similar shapes.

### S05p (skill=`covering_area` | `square_napkin_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9 | target_voice=`active` | matched=`S05q` | source=`S05h`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The yellow napkin has a larger area than the white napkin.

**Target1:** The white napkin can completely cover the yellow napkin.

**Target2:** The white napkin cannot completely cover the yellow napkin.

Review: Compact active-target baseline for S05h; flatness is already explicit in both contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S05q (skill=`covering_area` | `square_napkin_covering` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:11/11 | target_voice=`passive` | matched=`S05p` | source=`S05h`)

**Context1:** Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.

**Context2:** Both paper napkins are flat squares. The yellow napkin has a larger area than the white napkin.

**Target1:** The yellow napkin can be completely covered by the white napkin.

**Target2:** The yellow napkin cannot be completely covered by the white napkin.

Review: Passive-target counterpart to S05p; hold the contexts and physical covering direction fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The added role or target swaps retain the source scene's geometric constraint.

### S07j (skill=`thickness_area_dissociation` | `tile_sanding_top_area` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:16/16, T:12/12 | source=`S07g` | action_order=`reducing_first`)

**Context1:** Identical rectangular tiles lie flat. Mia sands the blue tile narrower and the red tile thinner.

**Context2:** Identical rectangular tiles lie flat. Mia sands the red tile narrower and the blue tile thinner.

**Target1:** The red tile has a larger top area than the blue tile.

**Target2:** The blue tile has a larger top area than the red tile.

Review: Narrowing comes first. The tile named second retains its original top area.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Track which tile is thinned and which is narrowed; only the in-plane change reduces top area.

### S08q (skill=`area_conservation` | `paper_cutting` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:18/18, T:11/11 | source=`S08h` | action_order=`reducing_first`)

**Context1:** Sam cuts identical red and blue sheets in half, discards one blue half, and keeps both red halves.

**Context2:** Sam cuts identical red and blue sheets in half, discards one red half, and keeps both blue halves.

**Target1:** The remaining red paper has more area than the blue paper.

**Target2:** The remaining blue paper has more area than the red paper.

Review: Discarding comes first. The sheet mentioned in the second operation retains more paper.

**Diagnostics** · `conservation` · `entailed` · `none` — Both contexts contain a preserving and a reducing action; bind each action to its affected object.

### S08r (skill=`area_conservation` | `tile_rearrangement` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/18, T:7/5 | source=`S08a`)

**Context1:** Keeping matching square tiles flat without overlap, Sam rearranges a square into a longer row using the same tiles.

**Context2:** Keeping matching square tiles flat without overlap, Sam makes a longer row by adding tiles to one end.

**Target1:** The total covered area stays the same.

**Target2:** The total covered area increases.

Review: Both layouts grow longer. Only adding tiles increases the covered area.

**Diagnostics** · `conservation` · `entailed` · `none` — Lengthening a layout only increases coverage here when extra tiles are added.

### S08s (skill=`area_conservation` | `tile_rearrangement` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:19/19, T:5/3 | source=`S08b`)

**Context1:** Keeping matching square tiles flat without overlap, Maya rearranges a square into a single row, checking the covered area.

**Context2:** Keeping matching square tiles flat without overlap, Maya rearranges a square into a single row, checking the overall length.

**Target1:** That measurement stays the same.

**Target2:** That measurement increases.

Review: Reverse the row-to-square transformation. The row grows longer without covering more area.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Spreading a square into one row increases its length but preserves covered area.

### S08t (skill=`area_conservation` | `paper_overlap` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:19/19, T:5/3)

**Context1:** Two identical sheets lie side by side on a desk. Mia stacks them neatly, checking the total paper area.

**Context2:** Two identical sheets lie side by side on a desk. Mia stacks them neatly, checking the desk area covered.

**Target1:** That area stays the same.

**Target2:** That area decreases.

Review: Changing overlap affects desk coverage while preserving the combined area of both sheets.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Count both sheets for paper area. Count overlapping desk space only once for coverage.

### S08u (skill=`area_conservation` | `paper_overlap` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:19/19, T:5/3)

**Context1:** Two identical sheets lie stacked on a desk. Mia lays them side by side, checking the total paper area.

**Context2:** Two identical sheets lie stacked on a desk. Mia lays them side by side, checking the desk area covered.

**Target1:** That area stays the same.

**Target2:** That area increases.

Review: Changing overlap affects desk coverage while preserving the combined area of both sheets.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Count both sheets for paper area. Count overlapping desk space only once for coverage.

## Family: `volume` (31 scenarios, 69 pairs)

### S09a (skill=`dimension_volume` | sub=`prism_dimensions` | `walnut_birch_blocks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:10/10 | clause_order=`equality_first` | height_comparative=`taller` | matched=`S09e, S09f`)

**Context1:** Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.

**Context2:** Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.

**Target1:** The birch block's volume is smaller than the walnut block's.

**Target2:** The birch block's volume is larger than the walnut block's.

Review: Rectangular prism height scaling with equal length and width; exact word-bag swap and reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09b (skill=`dimension_volume` | sub=`prism_dimensions` | `walnut_birch_blocks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:10/10)

**Context1:** Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.

**Context2:** Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.

**Target1:** The walnut block's volume is larger than the birch block's.

**Target2:** The walnut block's volume is smaller than the birch block's.

Review: Matched A_B target-subject twin of S09a on identical walnut/birch contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09c (skill=`dimension_volume` | sub=`prism_dimensions` | `ivory_green_soap_bars` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10)

**Context1:** The ivory bar is thinner than the green bar; these two solid rectangular soap bars match in length and height.

**Context2:** The green bar is thinner than the ivory bar; these two solid rectangular soap bars match in length and height.

**Target1:** The green bar contains more soap than the ivory bar.

**Target2:** The ivory bar contains more soap than the green bar.

Review: Comparison-first rectangular scaling with exact word-bag swaps in contexts and targets; thinner maps to more soap on the other bar.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09d (skill=`dimension_volume` | sub=`prism_dimensions` | `slate_marble_slabs` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:20/20, T:9/9)

**Context1:** For two solid rectangular slabs of equal length and width, the slate slab occupies less space than the marble slab.

**Context2:** For two solid rectangular slabs of equal length and width, the slate slab occupies more space than the marble slab.

**Target1:** The slate slab is thinner than the marble slab.

**Target2:** The slate slab is thicker than the marble slab.

Review: Reverse diagnostic: equal length and width plus comparative volume determines comparative thickness.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09e (skill=`dimension_volume` | sub=`prism_dimensions` | `walnut_birch_blocks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:10/10 | clause_order=`comparison_first` | matched=`S09a`)

**Context1:** The walnut block is taller than the birch block; these two solid rectangular blocks share equal length and width.

**Context2:** The birch block is taller than the walnut block; these two solid rectangular blocks share equal length and width.

**Target1:** The birch block's volume is smaller than the walnut block's.

**Target2:** The birch block's volume is larger than the walnut block's.

Review: Matched clause-order counterpart to S09a placing the height comparison before the matching length and width.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09f (skill=`dimension_volume` | sub=`prism_dimensions` | `walnut_birch_blocks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:10/10 | height_comparative=`shorter` | matched=`S09a`)

**Context1:** Two solid rectangular blocks share the same length and width. The birch block is shorter than the walnut block.

**Context2:** Two solid rectangular blocks share the same length and width. The walnut block is shorter than the birch block.

**Target1:** The birch block's volume is smaller than the walnut block's.

**Target2:** The birch block's volume is larger than the walnut block's.

Review: Matched comparative-polarity counterpart to S09a replacing taller with shorter and reversing subjects.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09g (skill=`dimension_volume` | sub=`prism_dimensions` | `brass_copper_prisms` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:10/10)

**Context1:** The brass prism is shorter than the copper prism, while the two solid upright prisms share equal base area.

**Context2:** The copper prism is shorter than the brass prism, while the two solid upright prisms share equal base area.

**Target1:** The copper prism occupies more space than the brass prism.

**Target2:** The brass prism occupies more space than the copper prism.

Review: Bridges 2D base area to 3D prism volume; exact word-bag swap in contexts and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S09h (skill=`dimension_volume` | sub=`cylinder_dimensions` | `wax_candles` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | synonym_predicate=`base` | matched=`S09q`)

**Context1:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.

**Context2:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.

**Target1:** Ben's candle takes up less space than Ana's candle.

**Target2:** Ben's candle takes up more space than Ana's candle.

Review: Cylindrical diameter scaling with equal height and reversed target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.

### S09i (skill=`dimension_volume` | sub=`cylinder_dimensions` | `wax_candles` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9)

**Context1:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.

**Context2:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.

**Target1:** Ana's candle takes up more space than Ben's candle.

**Target2:** Ana's candle takes up less space than Ben's candle.

Review: Matched A_B target-subject twin of S09h on identical candle contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.

### S09j (skill=`dimension_volume` | sub=`cylinder_dimensions` | `wooden_dowels` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:11/11)

**Context1:** Matching in diameter, the solid cylindrical cedar dowel is longer than the solid cylindrical ash dowel.

**Context2:** Matching in diameter, the solid cylindrical ash dowel is longer than the solid cylindrical cedar dowel.

**Target1:** The cedar dowel takes up more room than the ash dowel.

**Target2:** The ash dowel takes up more room than the cedar dowel.

Review: Cylindrical length scaling with equal diameter; exact word-bag swap in both contexts and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.

### S09k (skill=`dimension_volume` | sub=`cylinder_dimensions` | `metal_rods` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:19/19, T:9/9)

**Context1:** Two solid cylindrical metal rods share equal length, and the brass rod occupies less space than the steel rod.

**Context2:** Two solid cylindrical metal rods share equal length, and the brass rod occupies more space than the steel rod.

**Target1:** The brass rod is narrower than the steel rod.

**Target2:** The brass rod is wider than the steel rod.

Review: Reverse diagnostic: equal cylinder length plus comparative volume orders diameter.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.

### S09l (skill=`dimension_volume` | sub=`similar_3d_shapes` | `steel_granite_cubes` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`reverse_diagnostic` | words=C:13/14, T:10/11)

**Context1:** The solid steel cube is larger in volume than the solid granite cube.

**Context2:** The solid steel cube is not larger in volume than the solid granite cube.

**Target1:** The steel cube's edges are longer than the granite cube's.

**Target2:** The steel cube's edges are no longer than the granite cube's.

Review: Similar 3D cube reverse inference with boundary-safe negation (no longer than includes equality).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.

### S09m (skill=`dimension_volume` | sub=`similar_3d_shapes` | `amber_cobalt_spheres` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:14/14, T:10/10 | target_voice=`active` | matched=`S09p`)

**Context1:** The solid amber glass sphere is wider across than the solid cobalt glass sphere.

**Context2:** The solid cobalt glass sphere is wider across than the solid amber glass sphere.

**Target1:** The amber sphere occupies more space than the cobalt sphere.

**Target2:** The cobalt sphere occupies more space than the amber sphere.

Review: Uniform 3D sphere diameter-to-volume scaling; exact word-bag swap in both contexts and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.

### S09n (skill=`dimension_volume` | sub=`similar_3d_shapes` | `bronze_iron_cubes` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:11/11)

**Context1:** The solid bronze cube's edges are shorter than the solid iron cube's edges.

**Context2:** The solid bronze cube's edges are longer than the solid iron cube's edges.

**Target1:** The bronze cube takes up less space than the iron cube.

**Target2:** The bronze cube takes up more space than the iron cube.

Review: Forward cube edge-to-volume scaling.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.

### S09o (skill=`dimension_volume` | sub=`similar_3d_shapes` | `bronze_iron_cubes` | design=`polarity_flip__variable_swap` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:11/11 | source=`S09n`)

**Context1:** The solid bronze cube's edges are shorter than the solid iron cube's edges.

**Context2:** The solid bronze cube's edges are longer than the solid iron cube's edges.

**Target1:** The iron cube takes up more space than the bronze cube.

**Target2:** The bronze cube takes up more space than the iron cube.

Review: Target entity-swap counterpart to S09n preserving the cube edge contexts and gold evidence.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.

### S10a (skill=`capacity_and_transfer` | sub=`pour_transfer` | `yellow_teal_mugs` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:10/10)

**Context1:** Pouring tea from the yellow mug fills the empty teal mug with tea left over.

**Context2:** Pouring tea from the teal mug fills the empty yellow mug with tea left over.

**Target1:** The yellow mug holds more tea than the teal mug.

**Target2:** The teal mug holds more tea than the yellow mug.

Review: Empty-to-full transfer leaving liquid in the source strictly entails larger source capacity; exact word-bag swap.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10b (skill=`capacity_and_transfer` | sub=`pour_transfer` | `yellow_teal_mugs` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:10/10 | source=`S10a`)

**Context1:** Pouring tea from the yellow mug fills the empty teal mug with tea left over.

**Context2:** Pouring tea from the teal mug fills the empty yellow mug with tea left over.

**Target1:** The teal mug holds less tea than the yellow mug.

**Target2:** The teal mug holds more tea than the yellow mug.

Review: Concept-swap counterpart to S10a fixing the teal mug as target subject.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10c (skill=`capacity_and_transfer` | sub=`pour_transfer` | `pitcher_jug_lemonade` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:20/20, T:8/9 | pour_target_form=`fits_not_all` | matched=`S10d`)

**Context1:** The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.

**Context2:** The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.

**Target1:** All the lemonade fits inside the metal jug.

**Target2:** Not all the lemonade fits inside the metal jug.

Review: Reverse diagnostic predicting pour fit from relative container capacities.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10d (skill=`capacity_and_transfer` | sub=`pour_transfer` | `pitcher_jug_lemonade` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:20/20, T:7/6 | pour_target_form=`stays_overflows` | matched=`S10c`)

**Context1:** The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.

**Context2:** The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.

**Target1:** The lemonade stays inside the metal jug.

**Target2:** The lemonade overflows the metal jug.

Review: Matched negation-free target wording counterpart to S10c using stays inside versus overflows.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10e (skill=`capacity_and_transfer` | sub=`pour_transfer` | `bottle_carafe_pour` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:16/18, T:9/10)

**Context1:** When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe overflows.

**Context2:** When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe does not overflow.

**Target1:** The clear carafe holds less than the amber bottle.

**Target2:** The clear carafe holds no less than the amber bottle.

Review: Boundary-safe overflow negation: not overflowing entails capacity at least as large as the full source.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10f (skill=`capacity_and_transfer` | sub=`pour_transfer` | `thermos_kettle_headroom` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:14/14, T:9/9)

**Context1:** Without spilling, emptying the full blue thermos fails to fill the empty white kettle.

**Context2:** Without spilling, emptying the full white kettle fails to fill the empty blue thermos.

**Target1:** The white kettle holds more than the blue thermos.

**Target2:** The blue thermos holds more than the white kettle.

Review: Headroom mirror of overflow: emptying a full vessel without spilling and failing to fill an empty target entails larger target capacity.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.

### S10g (skill=`capacity_and_transfer` | sub=`depth_compensation` | `rectangular_water_tanks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11 | synonym_predicate=`base` | matched=`S10o`)

**Context1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.

**Context2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.

**Target1:** The water is shallower in tank A than in tank B.

**Target2:** The water is deeper in tank A than in tank B.

Review: Inverse cross-section to liquid depth relation in upright rectangular tanks with matching inside length.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S10h (skill=`capacity_and_transfer` | sub=`depth_compensation` | `rectangular_water_tanks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11)

**Context1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.

**Context2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.

**Target1:** The water is deeper in tank B than in tank A.

**Target2:** The water is shallower in tank B than in tank A.

Review: Matched B_A target-subject twin of S10g on identical rectangular tank contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S10i (skill=`capacity_and_transfer` | sub=`depth_compensation` | `rectangular_water_tanks` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11 | source=`S10g`)

**Context1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.

**Context2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.

**Target1:** The water is shallower in tank A than in tank B.

**Target2:** The water is shallower in tank B than in tank A.

Review: Target entity-swap counterpart to S10g preserving tank contexts and inverse width-depth inference.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S10j (skill=`capacity_and_transfer` | sub=`depth_compensation` | `straight_jar_broth` | design=`polarity_flip__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`reverse_diagnostic` | words=C:20/20, T:10/10)

**Context1:** Holding equal broth, two round straight-sided jars sit upright; broth is shallower in the white jar than the gray jar.

**Context2:** Holding equal broth, two round straight-sided jars sit upright; broth is deeper in the white jar than the gray jar.

**Target1:** The white jar is wider inside than the gray jar.

**Target2:** The white jar is narrower inside than the gray jar.

Review: Reverse diagnostic: equal broth in round straight-sided jars implies shallower broth sits in the wider jar.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S10k (skill=`capacity_and_transfer` | sub=`unit_filling` | `broth_pot_ladles` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9 | ladle_count_basis=`used` | matched=`S10m`)

**Context1:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Eli's pot than Cora's.

**Context2:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Cora's pot than Eli's.

**Target1:** Eli's pot can hold less broth than Cora's pot.

**Target2:** Cora's pot can hold less broth than Eli's pot.

Review: Unit-ladle capacity ordering; exact word-bag swap in both contexts and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Filling empty vessels completely with identical gapless units orders interior capacity by unit count.

### S10l (skill=`capacity_and_transfer` | sub=`unit_filling` | `broth_pot_ladles` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9 | source=`S10k`)

**Context1:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Eli's pot than Cora's.

**Context2:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Cora's pot than Eli's.

**Target1:** Eli's pot can hold less broth than Cora's pot.

**Target2:** Eli's pot can hold more broth than Cora's pot.

Review: Concept-swap counterpart to S10k fixing Eli's pot as target subject.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Filling empty vessels completely with identical gapless units orders interior capacity by unit count.

### S10m (skill=`capacity_and_transfer` | sub=`unit_filling` | `broth_pot_ladles` | design=`role_swap__variable_swap__remaining_ladles` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | ladle_count_basis=`remaining` | matched=`S10k`)

**Context1:** From identical full kettles of broth, filling Eli's empty pot completely leaves fewer ladles left than filling Cora's.

**Context2:** From identical full kettles of broth, filling Cora's empty pot completely leaves fewer ladles left than filling Eli's.

**Target1:** Cora's pot can hold less broth than Eli's pot.

**Target2:** Eli's pot can hold less broth than Cora's pot.

Review: Leftover-stock inventory inversion: from identical full kettles, fewer ladles left means a larger pot capacity.

**Diagnostics** · `relational_inference` · `entailed` · `none` — From identical full stocks without waste, fewer ladles remaining means a larger pot capacity.

### S10n (skill=`capacity_and_transfer` | sub=`unit_filling` | `cube_carton_packing` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:8/8)

**Context1:** Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton A than B.

**Context2:** Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton B than A.

**Target1:** Carton A fits more inside than carton B.

**Target2:** Carton B fits more inside than carton A.

Review: Gapless 3D unit-cube packing analogue of liquid ladle filling; exact word-bag swap.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Filling empty vessels completely with identical gapless units orders interior capacity by unit count.

### S11a (skill=`volume_conservation` | sub=`liquid_pour_conservation` | `juice_leftover_conservation` | design=`action_change__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:17/17, T:8/7 | context_voice=`active` | matched=`S11b`)

**Context1:** Without spilling, Maya fills an empty bottle from a bowl of juice and keeps the leftover juice.

**Context2:** Without spilling, Maya fills an empty bottle from a bowl of juice and dumps the leftover juice.

**Target1:** The volume of juice kept stays the same.

**Target2:** The volume of juice kept becomes smaller.

Review: Minimal 1-word keeps/dumps contrast for liquid volume split across two containers.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11b (skill=`volume_conservation` | sub=`liquid_pour_conservation` | `juice_leftover_conservation` | design=`action_change__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:20/20, T:8/7 | context_voice=`passive` | matched=`S11a`)

**Context1:** Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is kept.

**Context2:** Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is dumped.

**Target1:** The volume of juice kept stays the same.

**Target2:** The volume of juice kept becomes smaller.

Review: Passive-voice counterpart to S11a preserving exact targets and conservation evidence.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11c (skill=`volume_conservation` | sub=`liquid_pour_conservation` | `milk_jar_depth_query` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:20/20, T:5/4 | context_voice=`active` | matched=`S11d`)

**Context1:** Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk volume.

**Context2:** Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk depth.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes greater.

Review: Piagetian liquid conservation query switch: pouring into a narrower straight-sided jar preserves volume while increasing depth.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — The same liquid transfer, clay rolling, or cube restacking preserves volume while changing depth, length, or height.

### S11d (skill=`volume_conservation` | sub=`liquid_pour_conservation` | `milk_jar_depth_query` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:20/20, T:5/4 | context_voice=`passive` | matched=`S11c`)

**Context1:** Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk volume.

**Context2:** Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk depth.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes greater.

Review: Passive-voice counterpart to S11c preserving the round straight-sided jar geometry and query switch.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — The same liquid transfer, clay rolling, or cube restacking preserves volume while changing depth, length, or height.

### S11e (skill=`volume_conservation` | sub=`clay_reshaping` | `clay_ball_flatten_discard` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:20/20, T:11/11 | context_voice=`active` | matched=`S11g` | action_order=`preserving_first`)

**Context1:** With identical solid clay balls, Leo flattens the brown ball and pinches off and discards part of the tan ball.

**Context2:** With identical solid clay balls, Leo flattens the tan ball and pinches off and discards part of the brown ball.

**Target1:** More volume remains in the brown clay than the tan clay.

**Target2:** More volume remains in the tan clay than the brown clay.

Review: Action-assignment swap contrasting solid clay reshaping (conserves volume) with pinching off and discarding clay (reduces volume).

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11f (skill=`volume_conservation` | sub=`clay_reshaping` | `clay_ball_flatten_discard` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:20/20, T:11/11 | source=`S11e` | action_order=`reducing_first`)

**Context1:** With identical solid clay balls, Leo pinches off and discards part of the tan ball and flattens the brown ball.

**Context2:** With identical solid clay balls, Leo pinches off and discards part of the brown ball and flattens the tan ball.

**Target1:** More volume remains in the brown clay than the tan clay.

**Target2:** More volume remains in the tan clay than the brown clay.

Review: Reversed action order counterpart to S11e: pinching off and discarding comes before flattening while preserving assignments.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11g (skill=`volume_conservation` | sub=`clay_reshaping` | `clay_ball_flatten_discard` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:20/20, T:11/11 | context_voice=`passive` | matched=`S11e`)

**Context1:** Identical solid clay balls: the brown is flattened, and part of the tan is pinched off and discarded by Leo.

**Context2:** Identical solid clay balls: the tan is flattened, and part of the brown is pinched off and discarded by Leo.

**Target1:** More volume remains in the brown clay than the tan clay.

**Target2:** More volume remains in the tan clay than the brown clay.

Review: Passive-voice counterpart to S11e preserving both flattening and pinching-off assignments.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11h (skill=`volume_conservation` | sub=`clay_reshaping` | `clay_ball_roll_rod` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:19/19, T:5/4)

**Context1:** Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks total volume.

**Context2:** Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks overall length.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes greater.

Review: Reshaping query switch: rolling solid clay into a thin rod conserves total volume while increasing length.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — The same liquid transfer, clay rolling, or cube restacking preserves volume while changing depth, length, or height.

### S11i (skill=`volume_conservation` | sub=`butter_block_slicing` | `butter_slice_keep_discard` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:15/15, T:8/7 | context_voice=`active` | matched=`S11j`)

**Context1:** Sam slices a solid butter block in half and keeps both pieces on the plate.

**Context2:** Sam slices a solid butter block in half and throws one piece in the trash.

**Target1:** The volume of butter kept stays the same.

**Target2:** The volume of butter kept becomes smaller.

Review: Slicing a solid butter block avoids sawdust loss; keeping both halves preserves volume while discarding one reduces it.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11j (skill=`volume_conservation` | sub=`butter_block_slicing` | `butter_slice_keep_discard` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:18/18, T:8/7 | context_voice=`passive` | matched=`S11i`)

**Context1:** A solid butter block is sliced in half by Sam, and both pieces are kept on the plate.

**Context2:** A solid butter block is sliced in half by Sam, and one piece is thrown in the trash.

**Target1:** The volume of butter kept stays the same.

**Target2:** The volume of butter kept becomes smaller.

Review: Passive-voice counterpart to S11i preserving exact butter-slicing targets and evidence.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11k (skill=`volume_conservation` | sub=`butter_block_slicing` | `butter_assigned_slicing` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:17/17, T:11/11 | action_order=`preserving_first`)

**Context1:** Sam slices identical white and yellow butter blocks, keeps both white halves, and discards one yellow half.

**Context2:** Sam slices identical white and yellow butter blocks, keeps both yellow halves, and discards one white half.

**Target1:** More volume remains in the white butter than the yellow butter.

**Target2:** More volume remains in the yellow butter than the white butter.

Review: Exact word-bag action-assignment swap for solid slicing conservation.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11p (skill=`volume_conservation` | sub=`butter_block_slicing` | `butter_assigned_slicing` | design=`action_assignment_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`action_assignment_swap` | dir=`forward` | words=C:17/17, T:11/11 | source=`S11k` | action_order=`reducing_first`)

**Context1:** Sam slices identical white and yellow butter blocks, discards one yellow half, and keeps both white halves.

**Context2:** Sam slices identical white and yellow butter blocks, discards one white half, and keeps both yellow halves.

**Target1:** More volume remains in the white butter than the yellow butter.

**Target2:** More volume remains in the yellow butter than the white butter.

Review: Reversed action order counterpart to S11k: discarding precedes keeping while preserving butter assignments.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11l (skill=`volume_conservation` | sub=`cube_restacking` | `wooden_cube_tower_slab` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:15/15, T:10/9 | synonym_predicate=`base` | matched=`S11o`)

**Context1:** Nia restacks a tower of wooden cubes into a flat slab using every single cube.

**Context2:** Nia restacks a tower of wooden cubes into a flat slab after removing one cube.

**Target1:** The total cube volume in the shape stays the same.

**Target2:** The total cube volume in the shape becomes smaller.

Review: 3D cube restacking preserves total cube volume when all cubes are kept and reduces it when one is removed.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S11m (skill=`volume_conservation` | sub=`cube_restacking` | `wooden_cube_tower_slab` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:20/20, T:5/4)

**Context1:** Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks total cube volume.

**Context2:** Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks overall stack height.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes smaller.

Review: Cube-restacking query switch: moving all cubes from a tall tower to a flat slab preserves volume while shrinking height.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — The same liquid transfer, clay rolling, or cube restacking preserves volume while changing depth, length, or height.

### S11n (skill=`volume_conservation` | sub=`cube_restacking` | `wooden_cube_tower_slab` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:19/19, T:7/6)

**Context1:** To make a taller shape, Nia restacks the existing wooden cubes from a flat slab into a narrow tower.

**Context2:** To make a taller shape, Nia keeps the flat slab of wooden cubes and stacks extra cubes on top.

**Target1:** The total cube volume stays the same.

**Target2:** The total cube volume becomes greater.

Review: Growth-side contrast: both actions make the stack taller, but only adding cubes increases total cube volume.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S12a (skill=`volume_dissociation` | sub=`wall_thickness_capacity` | `oak_pine_box_walls` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | wall_comparative=`thicker` | synonym_predicate=`base` | matched=`S12c, S12o`)

**Context1:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thicker all around than the pine box's.

**Context2:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thicker all around than the oak box's.

**Target1:** The oak box leaves less room inside than the pine box.

**Target2:** The pine box leaves less room inside than the oak box.

Review: Dissociates identical outside box dimensions from interior capacity; thicker walls all around leave less room inside.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — With identical outside box dimensions, uniformly thicker walls leave less interior space.

### S12b (skill=`volume_dissociation` | sub=`wall_thickness_capacity` | `oak_pine_box_walls` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | source=`S12a`)

**Context1:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thicker all around than the pine box's.

**Context2:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thicker all around than the oak box's.

**Target1:** The pine box leaves more room inside than the oak box.

**Target2:** The pine box leaves less room inside than the oak box.

Review: Concept-swap counterpart to S12a fixing the pine box as target subject.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — With identical outside box dimensions, uniformly thicker walls leave less interior space.

### S12c (skill=`volume_dissociation` | sub=`wall_thickness_capacity` | `oak_pine_box_walls` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | wall_comparative=`thinner` | matched=`S12a`)

**Context1:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thinner all around than the oak box's.

**Context2:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thinner all around than the pine box's.

**Target1:** The oak box leaves less room inside than the pine box.

**Target2:** The pine box leaves less room inside than the oak box.

Review: Matched comparative-polarity counterpart to S12a replacing thicker with thinner and reversing subjects.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — With identical outside box dimensions, uniformly thicker walls leave less interior space.

### S12d (skill=`volume_dissociation` | sub=`volume_vs_surface_area` | `wax_block_cut_surface` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:15/16, T:5/4 | context_voice=`active` | matched=`S12e`)

**Context1:** Tessa cuts a solid wax block in two, keeping both halves, and checks total volume.

**Context2:** Tessa cuts a solid wax block in two, keeping both halves, and checks total surface area.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes greater.

Review: Dissociates 3D solid volume (conserved on cutting) from 2D total surface area (increases as new cut faces appear).

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Cutting a solid block in two and keeping both halves preserves total volume while exposing new surface area.

### S12e (skill=`volume_dissociation` | sub=`volume_vs_surface_area` | `wax_block_cut_surface` | design=`dimension_query_flip__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_query_flip` | dir=`forward` | words=C:18/19, T:5/4 | context_voice=`passive` | matched=`S12d`)

**Context1:** A solid wax block is cut in two by Tessa, keeping both halves, and she checks total volume.

**Context2:** A solid wax block is cut in two by Tessa, keeping both halves, and she checks total surface area.

**Target1:** That measurement stays the same.

**Target2:** That measurement becomes greater.

Review: Passive-voice counterpart to S12d preserving the volume-versus-surface-area query switch.

**Diagnostics** · `property_dissociation` · `entailed` · `query_switch` — Cutting a solid block in two and keeping both halves preserves total volume while exposing new surface area.

### S12f (skill=`volume_dissociation` | sub=`container_height_vs_liquid` | `silver_black_tin_cans` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:20/20, T:9/10 | clause_order=`equality_first` | matched=`S12g`)

**Context1:** Two upright tin cans match in inside width and oil depth; the silver can is taller than the black can.

**Context2:** Two upright tin cans match in inside width and height; the silver can holds deeper oil than the black can.

**Target1:** Both tin cans hold the same amount of oil.

**Target2:** The silver tin can holds more oil than the black.

Review: Overall tin-can height is irrelevant to oil volume when inside width and oil depth match.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Overall container height does not change oil volume when inside width and oil depth match.

### S12g (skill=`volume_dissociation` | sub=`container_height_vs_liquid` | `silver_black_tin_cans` | design=`dimension_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:20/20, T:9/10 | clause_order=`comparison_first` | matched=`S12f`)

**Context1:** The silver can is taller than the black can; both upright tin cans match in inside width and oil depth.

**Context2:** The silver can holds deeper oil than the black can; both upright tin cans match in inside width and height.

**Target1:** Both tin cans hold the same amount of oil.

**Target2:** The silver tin can holds more oil than the black.

Review: Matched clause-order counterpart to S12f placing the silver-versus-black comparison before the matching dimensions.

**Diagnostics** · `property_dissociation` · `entailed` · `irrelevant_dimension` — Overall container height does not change oil volume when inside width and oil depth match.

### S12h (skill=`volume_dissociation` | sub=`container_height_vs_liquid` | `olive_gold_tin_cans` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:12/12)

**Context1:** Matching in inside width, the upright olive tin can is taller yet holds shallower oil than the gold tin can.

**Context2:** Matching in inside width, the upright gold tin can is taller yet holds shallower oil than the olive tin can.

**Target1:** The gold tin can holds more oil than the olive tin can.

**Target2:** The olive tin can holds more oil than the gold tin can.

Review: Crossed container height versus oil depth; taller overall opposes holding more oil, with exact word-bag swaps.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Matching inside width makes oil depth decisive even when the other upright tin can is taller overall.

### S12i (skill=`volume_dissociation` | sub=`weight_vs_displacement` | `submerged_metal_spheres` | design=`polarity_flip__concept_swap__aligned` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:19/19, T:6/6 | cue_alignment=`aligned` | matched=`S12j`)

**Context1:** Fully submerged in water, the solid metal red sphere is wider and heavier than the solid metal blue sphere.

**Context2:** Fully submerged in water, the solid metal red sphere is narrower and lighter than the solid metal blue sphere.

**Target1:** The red sphere displaces more water.

**Target2:** The red sphere displaces less water.

Review: Aligned competing-cue baseline for submerged displacement: weight agrees with external sphere volume.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Full submersion makes external sphere volume decisive; here weight agrees with volume.

### S12j (skill=`volume_dissociation` | sub=`weight_vs_displacement` | `submerged_metal_spheres` | design=`polarity_flip__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:19/19, T:6/6 | target_voice=`active` | cue_alignment=`conflicting` | matched=`S12i, S12n`)

**Context1:** Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.

**Context2:** Fully submerged in water, the solid metal red sphere is narrower and heavier than the solid metal blue sphere.

**Target1:** The red sphere displaces more water.

**Target2:** The red sphere displaces less water.

Review: Conflicting competing-cue counterpart to S12i: weight opposes external volume, while full submersion makes volume decisive.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Full submersion makes external sphere volume decisive even when the wider sphere is lighter.

### S12k (skill=`volume_dissociation` | sub=`weight_vs_displacement` | `submerged_metal_spheres` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9)

**Context1:** Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.

**Context2:** Fully submerged in water, the solid metal blue sphere is wider and lighter than the solid metal red sphere.

**Target1:** The red sphere displaces more water than the blue.

**Target2:** The blue sphere displaces more water than the red.

Review: Exact word-bag swap counterpart to S12j in both contexts and targets, controlling for subject anchoring.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Full submersion makes external sphere volume decisive even when the wider sphere is lighter.

![Cider poured into the glass and pitcher for S12l and S12m](../cider.svg)

### S12l (skill=`volume_dissociation` | sub=`fullness_vs_liquid_volume` | `cider_glass_pitcher_fullness` | design=`quantity_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`quantity_change` | dir=`forward` | words=C:19/19, T:10/9)

**Context1:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.

**Context2:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.

**Target1:** The pitcher now contains as much cider as the glass.

**Target2:** The pitcher now contains more cider than the glass.

Review: Compare the amounts of cider poured into the glass and pitcher. The glass is full in both cases.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Each vessel starts empty. The number of cupfuls poured determines the amount of cider in it now.

### S12m (skill=`volume_dissociation` | sub=`fullness_vs_liquid_volume` | `cider_glass_pitcher_fullness` | design=`quantity_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`quantity_change` | dir=`forward` | words=C:19/19, T:10/9)

**Context1:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.

**Context2:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.

**Target1:** The glass now contains as much cider as the pitcher.

**Target2:** The glass now contains less cider than the pitcher.

Review: Matched glass-first target-subject twin of S12l reversing more to less.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Each vessel starts empty. The number of cupfuls poured determines the amount of cider in it now.

### S09p (skill=`dimension_volume` | sub=`similar_3d_shapes` | `amber_cobalt_spheres` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:14/14, T:11/11 | target_voice=`passive` | matched=`S09m`)

**Context1:** The solid amber glass sphere is wider across than the solid cobalt glass sphere.

**Context2:** The solid cobalt glass sphere is wider across than the solid amber glass sphere.

**Target1:** More space is occupied by the amber sphere than the cobalt.

**Target2:** More space is occupied by the cobalt sphere than the amber.

Review: Passive-target counterpart to S09m holding the solid sphere contexts and gold evidence fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.

### S12n (skill=`volume_dissociation` | sub=`weight_vs_displacement` | `submerged_metal_spheres` | design=`polarity_flip__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:19/19, T:8/8 | target_voice=`passive` | matched=`S12j`)

**Context1:** Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.

**Context2:** Fully submerged in water, the solid metal red sphere is narrower and heavier than the solid metal blue sphere.

**Target1:** More water is displaced by the red sphere.

**Target2:** Less water is displaced by the red sphere.

Review: Passive-target counterpart to S12j holding the conflicting submerged-sphere contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Full submersion makes external sphere volume decisive even when the wider sphere is lighter.

### S09q (skill=`dimension_volume` | sub=`cylinder_dimensions` | `wax_candles` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:9/9 | synonym_predicate=`synonym` | matched=`S09h`)

**Context1:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is broader than Ben's candle.

**Context2:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is broader than Ana's candle.

**Target1:** Ben's candle is smaller in volume than Ana's candle.

**Target2:** Ben's candle is larger in volume than Ana's candle.

Review: Matched synonym-predicate counterpart to S09h using broader and smaller/larger in volume.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.

### S10o (skill=`capacity_and_transfer` | sub=`depth_compensation` | `rectangular_water_tanks` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11 | synonym_predicate=`synonym` | matched=`S10g`)

**Context1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is broader inside than tank B.

**Context2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is broader inside than tank A.

**Target1:** The water's depth is less in tank A than tank B.

**Target2:** The water's depth is greater in tank A than tank B.

Review: Matched synonym-predicate counterpart to S10g using broader inside and water's depth is less/greater.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S11o (skill=`volume_conservation` | sub=`cube_restacking` | `wooden_cube_tower_slab` | design=`action_change__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_change` | dir=`forward` | words=C:15/15, T:8/7 | synonym_predicate=`synonym` | matched=`S11l`)

**Context1:** Nia rebuilds a tower of wooden cubes into a flat slab keeping every single cube.

**Context2:** Nia rebuilds a tower of wooden cubes into a flat slab leaving one cube out.

**Target1:** The combined volume of the cubes remains unchanged.

**Target2:** The combined volume of the cubes shrinks.

Review: Matched synonym-predicate counterpart to S11l using rebuilds/leaving out and remains unchanged/shrinks.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S12o (skill=`volume_dissociation` | sub=`wall_thickness_capacity` | `oak_pine_box_walls` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10 | synonym_predicate=`synonym` | matched=`S12a`)

**Context1:** Two rectangular boxes share identical outer size, yet the oak box's walls are thicker all around than the pine box's.

**Context2:** Two rectangular boxes share identical outer size, yet the pine box's walls are thicker all around than the oak box's.

**Target1:** The oak box holds less inside than the pine box.

**Target2:** The pine box holds less inside than the oak box.

Review: Matched synonym-predicate counterpart to S12a using outer size and holds less inside.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — With identical outside box dimensions, uniformly thicker walls leave less interior space.

### S12p (skill=`volume_dissociation` | sub=`container_height_vs_liquid` | `olive_gold_tin_cans` | design=`polarity_flip__concept_swap__aligned` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:20/20, T:12/12 | cue_alignment=`aligned` | matched=`S12q`)

**Context1:** Matching in inside width, the upright olive tin can is taller and holds deeper oil than the gold tin can.

**Context2:** Matching in inside width, the upright olive tin can is shorter and holds shallower oil than the gold tin can.

**Target1:** The olive tin can holds more oil than the gold tin can.

**Target2:** The olive tin can holds less oil than the gold tin can.

Review: Aligned competing-cue baseline for upright tin cans: container height agrees with oil depth.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Matching inside width makes oil depth decisive; here overall can height agrees with oil depth.

### S12q (skill=`volume_dissociation` | sub=`container_height_vs_liquid` | `olive_gold_tin_cans` | design=`polarity_flip__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:20/20, T:12/12 | cue_alignment=`conflicting` | matched=`S12p`)

**Context1:** Matching in inside width, the upright olive tin can is shorter and holds deeper oil than the gold tin can.

**Context2:** Matching in inside width, the upright olive tin can is taller and holds shallower oil than the gold tin can.

**Target1:** The olive tin can holds more oil than the gold tin can.

**Target2:** The olive tin can holds less oil than the gold tin can.

Review: Conflicting competing-cue counterpart to S12p: container height opposes oil depth while inside width stays equal.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Matching inside width makes oil depth decisive even when the other upright tin can is taller overall.

### S09r (skill=`dimension_volume` | sub=`prism_dimensions` | `walnut_birch_blocks` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:18/19, T:10/11)

**Context1:** Two solid rectangular blocks share equal length and width. The walnut block is taller than the birch block.

**Context2:** Two solid rectangular blocks share equal length and width. The walnut block is not taller than the birch block.

**Target1:** The walnut block's volume is larger than the birch block's.

**Target2:** The walnut block's volume is no larger than the birch block's.

Review: Boundary-safe prism height negation: not taller includes equal height and entails volume no larger.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For solid prisms with two equal axes or equal base area, the remaining axis orders volume.

### S10p (skill=`capacity_and_transfer` | sub=`depth_compensation` | `rectangular_water_tanks` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:19/20, T:11/12)

**Context1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.

**Context2:** Holding equal water, two upright rectangular tanks match in inside length; tank A is not wider inside than tank B.

**Target1:** The water is shallower in tank A than in tank B.

**Target2:** The water is no shallower in tank A than in tank B.

Review: Boundary-safe negation on inverse width-depth compensation: not wider inside entails water no shallower.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.

### S11q (skill=`volume_conservation` | sub=`liquid_pour_conservation` | `juice_leftover_conservation` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:14/14, T:8/7)

**Context1:** Maya empties a bowl of juice into an empty tall pitcher, spilling no juice.

**Context2:** Maya empties a bowl of juice into an empty tall pitcher, spilling some juice.

**Target1:** The volume of juice kept stays the same.

**Target2:** The volume of juice kept becomes smaller.

Review: Minimal 1-word no/some spill negation testing liquid volume conservation across containers.

**Diagnostics** · `conservation` · `entailed` · `none` — Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.

### S12r (skill=`volume_dissociation` | sub=`weight_vs_displacement` | `submerged_metal_spheres` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:19/20, T:9/10)

**Context1:** Fully submerged in water, the solid metal red sphere is lighter and wider than the solid metal blue sphere.

**Context2:** Fully submerged in water, the solid metal red sphere is lighter and not wider than the solid metal blue sphere.

**Target1:** The red sphere displaces more water than the blue.

**Target2:** The red sphere displaces no more water than the blue.

Review: Boundary-safe negation with conflicting weight cue held fixed: lighter and not wider entails displacing no more water.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Full submersion makes external sphere volume decisive even when the wider sphere is lighter.
