# Physical relations — qualitative size (91 minimal pairs)

Tests whether a model tracks **qualitative linear extent and 2D surface area** from physical observables and geometric relations without digits, unit conversions, or area/volume multiplication.

Currently implements **2 principles (`family`)**, **8 skills**, and **36 scenes (`scenario_group_id`)**, with 1–8 wording/contrast variants per scenario (volume and capacity remain planned).
Constraints: contexts <= 20 words (|C1-C2| <= 2), targets <= 12 words (|T1-T2| <= 2), qualitative only (no digits).

Context1 supports Target1; Context2 supports Target2. Human wording review is pending.
See the [annotation guide](../../../ANNOTATIONS.md) for the provisional reasoning, support and cue labels.

## Active principles (2)

| Principle (`family`) | What it tests | Scenarios | Pairs |
| --- | --- | ---: | ---: |
| `1d_extent` | Qualitative one-dimensional linear span (length, width, height, thickness, diameter): crossed axes and converse, physical alignment, rigid-motion invariance vs. material/height change, and circular/spherical 1D coupling. | 18 | 28 |
| `area` | Qualitative two-dimensional surface extent: flat 2D covering, single-axis rectangular and round surface scaling, thickness-vs.-top-area dissociation, and non-overlapping tiling/cutting conservation. | 18 | 63 |

## Skill weighting

Equal family weights, then equal skills within each family, then equal scenes within each skill, then equal contrast designs within each scene, then equal paired variants within each design. Both directional judgments receive equal weight; ties are incorrect.

| Family | Skill | What it tests | Scenes | Pairs | Share of size score |
| --- | --- | --- | ---: | ---: | ---: |
| `1d_extent` | `axis_comparison` | Track comparative relations along the queried axis. | 5 | 6 | 12.50% |
| `1d_extent` | `alignment` | Infer linear extent from endpoints aligned to a shared reference. | 5 | 11 | 12.50% |
| `1d_extent` | `length_invariance` | Distinguish intrinsic length conservation from material or height changes. | 4 | 5 | 12.50% |
| `1d_extent` | `circular_extent_relations` | Relate radius, diameter, and circumference qualitatively. | 4 | 6 | 12.50% |
| `area` | `covering_area` | Infer area from complete covering and predict covering for similar shapes. | 4 | 17 | 12.50% |
| `area` | `dimension_area` | Relate in-plane dimensions to area with other dimensions controlled. | 6 | 15 | 12.50% |
| `area` | `thickness_area_dissociation` | Separate thickness changes from changes to surface area. | 4 | 10 | 12.50% |
| `area` | `area_conservation` | Track area under tiling, rearrangement, cutting, and removal. | 4 | 21 | 12.50% |

## Family: `1d_extent` (18 scenarios, 28 pairs)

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
