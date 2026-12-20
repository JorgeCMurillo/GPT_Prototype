# Physical relations — fit & clearance (144 minimal pairs)

Tests whether a model tracks **rigid-body spatial constraints**—how relative size, orientation, inner/outer role, fill level, and obstacles determine whether solid objects pass, clear, enclose, or block one another—across phrasing flips, entity swaps, negation, and reverse inference.

Covers **5 principles (`family`)** and **25 scenarios (`scenario_group_id`)**, with 3–9 wording/contrast variants per scenario.
Constraints: contexts <= 20 words (|C1-C2| <= 2), targets <= 12 words (|T1-T2| <= 2), rigid/fixed-shape objects only.

Context1 supports Target1; Context2 supports Target2. Human wording review is pending.
See the [annotation guide](../../../ANNOTATIONS.md) for the provisional reasoning, support and cue labels.

## What the 5 principles test

| Principle (`family`) | What it tests | Scenarios | Pairs |
| --- | --- | ---: | ---: |
| `1d_clearance` | Fixed-orientation 1D passage/clearance along one constrained axis (overhead, underside, floor gap, grate bars, lateral posts/gates). | 6 | 29 |
| `orientation_clearance` | Fixed dimensions where rotating the object changes which dimension meets the opening (lengthwise vs. sideways; flat vs. upright; edge-first vs. flat). | 6 | 38 |
| `fitting_around` | Inverse clearance: an outer moving object must be larger than the inner object or opening it slides over or covers. | 5 | 29 |
| `containment_capacity` | Remaining storage capacity, rigid contents below a container rim, and whether remaining cube-shaped space can fully contain a rigid cube. | 3 | 19 |
| `path_obstruction` | Occupied space / bounded-path blocking: whether an obstacle inside a door's, driveway's, lane's, or track's path stops motion. | 5 | 29 |

## Family: `1d_clearance` (6 scenarios, 29 pairs)

### F01a (`bridge_truck` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7 | fit_target_form=`can_cannot` | matched=F01g)

**Context1:** The bridge sits higher than the top of the truck.

**Context2:** The bridge sits lower than the top of the truck.

**Target1:** The truck can pass under the bridge.

**Target2:** The truck cannot pass under the bridge.

Review: Overhead vertical clearance; bridge named first.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F01b (`bridge_truck` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The top of the truck sits lower than the bridge.

**Context2:** The top of the truck sits higher than the bridge.

**Target1:** The truck can pass under the bridge.

**Target2:** The truck cannot pass under the bridge.

Review: Overhead clearance with truck first, flipping higher/lower polarity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F01c (`bridge_truck` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:10/10, T:5/5)

**Context1:** The bridge is higher than the top of the truck.

**Context2:** The top of the truck is higher than the bridge.

**Target1:** The truck clears the bridge.

**Target2:** The truck hits the bridge.

Review: Same-word-bag entity swap with fixed comparative adjective.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F01d (`bridge_truck` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:14/16, T:7/7)

**Context1:** Truck B has the same height as truck A. Truck A clears the bridge.

**Context2:** Truck B has the same height as truck A. Truck A does not clear the bridge.

**Target1:** Truck B can pass under the bridge.

**Target2:** Truck B cannot pass under the bridge.

Review: Boundary-safe context negation via identical-height reference truck.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Equal height transfers the result if the route and other clearances match.

### F01e (`bridge_truck` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/9, T:6/8)

**Context1:** The bridge sits above the top of the truck.

**Context2:** The bridge sits below the top of the truck.

**Target1:** The truck fits under the bridge.

**Target2:** The truck is too tall for the bridge.

Review: Synonym-contrast variant using above/below and fits under/too tall for instead of higher/lower and can/cannot pass.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F02a (`car_speed_bump` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:9/9)

**Context1:** The bottom of the car sits higher than the speed bump.

**Context2:** The bottom of the car sits lower than the speed bump.

**Target1:** The bottom of the car clears the speed bump.

**Target2:** The bottom of the car scrapes the speed bump.

Review: Underside vertical clearance; car named first.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume the chassis stays at the stated height as the wheels climb.

### F02b (`car_speed_bump` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:9/9)

**Context1:** The speed bump sits lower than the bottom of the car.

**Context2:** The speed bump sits higher than the bottom of the car.

**Target1:** The bottom of the car clears the speed bump.

**Target2:** The bottom of the car scrapes the speed bump.

Review: Underside clearance with speed bump first, flipping polarity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume the chassis stays at the stated height as the wheels climb.

### F02c (`car_speed_bump` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:6/6)

**Context1:** The bottom of the car is higher than the speed bump.

**Context2:** The speed bump is higher than the bottom of the car.

**Target1:** The car clears the speed bump.

**Target2:** The car scrapes the speed bump.

Review: Same-word-bag entity swap for underside clearance.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume the chassis stays at the stated height as the wheels climb.

### F02d (`car_speed_bump` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:13/13, T:9/10)

**Context1:** With its wheels straddling the narrow speed bump, the car's underside clears it.

**Context2:** With its wheels straddling the narrow speed bump, the car's underside scrapes it.

**Target1:** The car's underside is higher than the speed bump.

**Target2:** The car's underside is no higher than the speed bump.

Review: Reverse/diagnostic underside clearance; straddling keeps chassis height fixed and 'no higher' includes equality.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Straddling keeps chassis height fixed; clearing vs. scraping separates strict clearance from no-higher contact.

### F03a (`door_mat` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The mat is thinner than the gap under the door.

**Context2:** The mat is thicker than the gap under the door.

**Target1:** The door can swing over the mat.

**Target2:** The door cannot swing over the mat.

Review: Thin-gap floor clearance; mat named first.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the mat as incompressible and the gap as uniform throughout the swing.

### F03b (`door_mat` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:7/6)

**Context1:** The bottom of the door sits higher than the top of the mat.

**Context2:** The bottom of the door sits lower than the top of the mat.

**Target1:** The door swings smoothly over the mat.

**Target2:** The door catches on the mat.

Review: Door named first using vertical framing.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the mat as incompressible and the gap as uniform throughout the swing.

### F03c (`door_mat` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:10/10, T:10/11)

**Context1:** Swung open, the door's bottom edge clears the flat mat.

**Context2:** Swung open, the door's bottom edge scrapes the flat mat.

**Target1:** The mat is thinner than the gap under the door.

**Target2:** The mat is no thinner than the gap under the door.

Review: Reverse/diagnostic inference from door-edge clearance to mat thickness; 'no thinner' includes equality.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the mat as incompressible and the gap as uniform throughout the swing; no thinner includes equality.

### F03d (`door_mat` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:9/9, T:7/7)

**Context1:** The door's clearance is greater than the mat's thickness.

**Context2:** The mat's thickness is greater than the door's clearance.

**Target1:** The door can swing over the mat.

**Target2:** The door cannot swing over the mat.

Review: Exact same-word-bag swap of door clearance and mat thickness; greater supports opposite outcomes depending on the compared roles.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the mat as incompressible and the gap as uniform throughout the swing.

### F04a (`marble_grate` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:6/8)

**Context1:** The glass marble is narrower than the gaps in the metal grate.

**Context2:** The glass marble is wider than the gaps in the metal grate.

**Target1:** The marble falls through the grate.

**Target2:** The marble stays on top of the grate.

Review: Horizontal grate spacing; rigid spherical marble avoids orientation loopholes.

**Diagnostics** · `physical_relation` · `plausible` · `none` — A narrow marble still needs to start over a gap to fall through.

### F04b (`marble_grate` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:6/8)

**Context1:** The gaps in the metal grate are wider than the glass marble.

**Context2:** The gaps in the metal grate are narrower than the glass marble.

**Target1:** The marble falls through the grate.

**Target2:** The marble stays on top of the grate.

Review: Grate gaps named first, flipping wider/narrower polarity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — A narrow marble still needs to start over a gap to fall through.

### F04c (`marble_grate` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:13/13, T:10/11)

**Context1:** The glass marble can fall through the grate's gaps without touching the bars.

**Context2:** The glass marble cannot fall through the grate's gaps without touching the bars.

**Target1:** The gaps in the grate are wider than the marble.

**Target2:** The gaps in the grate are no wider than the marble.

Review: Physical possibility of contact-free passage replaces one landing outcome; no wider includes equality.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The stated passage or centered path distinguishes positive clearance from contact.

### F04d (`marble_grate` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:8/8, T:11/11)

**Context1:** The grate's gap is wider than the marble.

**Context2:** The marble is wider than the grate's gap.

**Target1:** The marble can fall through the gap without touching the bars.

**Target2:** The marble cannot fall through the gap without touching the bars.

Review: Exact same-word-bag gap/marble swap with singular copula preserved; targets ask about contact-free passage rather than one observed landing.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The stated passage or centered path distinguishes positive clearance from contact.

### F05a (`stroller_posts` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:7/7 | fit_target_form=`can_cannot` | matched=F05e)

**Context1:** The gap between the sidewalk posts is wider than the stroller.

**Context2:** The stroller is wider than the gap between the sidewalk posts.

**Target1:** The stroller can pass between the posts.

**Target2:** The stroller cannot pass between the posts.

Review: Lateral passage between vertical posts using exact same-word-bag swap.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F05b (`stroller_posts` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:7/7)

**Context1:** The stroller is narrower than the gap between the sidewalk posts.

**Context2:** The stroller is wider than the gap between the sidewalk posts.

**Target1:** The stroller can pass between the posts.

**Target2:** The stroller cannot pass between the posts.

Review: Lateral clearance with stroller first.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F05c (`stroller_posts` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:7/7)

**Context1:** The space between the two posts is wider than the stroller.

**Context2:** The space between the two posts is narrower than the stroller.

**Target1:** The stroller rolls cleanly between the posts.

**Target2:** The stroller gets blocked by the posts.

Review: Posts/space first with alternate action targets.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F05d (`stroller_posts` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:6/8)

**Context1:** The stroller is slimmer than the opening between the sidewalk posts.

**Context2:** The stroller is broader than the opening between the sidewalk posts.

**Target1:** The stroller fits between the posts.

**Target2:** The stroller does not fit between the posts.

Review: Slimmer and broader contrast whether the stroller fits through the opening.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F06a (`car_gate` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/8)

**Context1:** The car is narrower than the opening between the gate posts.

**Context2:** The car is wider than the opening between the gate posts.

**Target1:** The car can drive between the gate posts.

**Target2:** The car cannot drive between the gate posts.

Review: Lateral vehicle clearance between gate posts; car named first.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F06b (`car_gate` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/8)

**Context1:** The opening between the gate posts is wider than the car.

**Context2:** The opening between the gate posts is narrower than the car.

**Target1:** The car can drive between the gate posts.

**Target2:** The car cannot drive between the gate posts.

Review: Gate opening named first, flipping wider/narrower polarity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F06c (`car_gate` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:6/6)

**Context1:** The space between the gate posts is wider than the car.

**Context2:** The car is wider than the space between the gate posts.

**Target1:** The car clears the gate posts.

**Target2:** The car hits the gate posts.

Review: Same-word-bag entity swap for vehicle gate clearance.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F06d (`car_gate` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:11/11, T:10/11)

**Context1:** Driving straight down the middle, the car clears both gate posts.

**Context2:** Driving straight down the middle, the car hits both gate posts.

**Target1:** The opening between the posts is wider than the car.

**Target2:** The opening between the posts is no wider than the car.

Review: Reverse/diagnostic gate clearance; centered path rules out off-center hits, and 'no wider' includes equality.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The stated passage or centered path distinguishes positive clearance from contact.

### F01f (`bridge_truck` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | successful_entity_position=`first` | matched=F01h)

**Context1:** Truck A sits lower than the bridge, while truck B sits higher than the bridge.

**Context2:** Truck B sits lower than the bridge, while truck A sits higher than the bridge.

**Target1:** Truck A passes under the bridge, while truck B hits it.

**Target2:** Truck B passes under the bridge, while truck A hits it.

Review: Exact word-bag swap in both contexts and targets for two trucks approaching a bridge.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F01g (`bridge_truck` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:6/5 | fit_target_form=`outcome` | matched=F01a)

**Context1:** The bridge sits higher than the top of the truck.

**Context2:** The bridge sits lower than the top of the truck.

**Target1:** The truck clears the bridge cleanly.

**Target2:** The truck hits the bridge.

Review: Physical-outcome target form matched to F01a's exact bridge/truck contexts.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

### F05e (`stroller_posts` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:7/7 | fit_target_form=`outcome` | matched=F05a)

**Context1:** The gap between the sidewalk posts is wider than the stroller.

**Context2:** The stroller is wider than the gap between the sidewalk posts.

**Target1:** The stroller rolls freely between the posts.

**Target2:** The stroller is blocked by the posts.

Review: Physical-outcome target form matched to F05a's exact word-bag stroller/posts contexts.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a straight, centered approach in the stated orientation.

### F01h (`bridge_truck` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:11/11 | successful_entity_position=`second` | matched=F01f)

**Context1:** Truck B sits higher than the bridge, while truck A sits lower than the bridge.

**Context2:** Truck A sits higher than the bridge, while truck B sits lower than the bridge.

**Target1:** Truck A passes under the bridge, while truck B hits it.

**Target2:** Truck B passes under the bridge, while truck A hits it.

Review: Reverse the truck clauses so the lower truck is mentioned second.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Read bridge height as underside clearance along the truck's path.

## Family: `orientation_clearance` (6 scenarios, 38 pairs)

### F07a (`pole_doorway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/17, T:7/7)

**Context1:** The wooden pole is longer than the doorway is wide. Sam carries it lengthwise toward the doorway.

**Context2:** The wooden pole is longer than the doorway is wide. Sam carries it sideways toward the doorway.

**Target1:** The pole can pass through the doorway.

**Target2:** The pole cannot pass through the doorway.

Review: Horizontal orientation-dependent clearance with fixed dimensions.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F07b (`pole_doorway` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:16/16, T:6/5)

**Context1:** The pole is longer than the doorway width. Alex holds it pointing straight toward the doorway.

**Context2:** The pole is longer than the doorway width. Alex holds it turned sideways across the doorway.

**Target1:** The pole passes through the doorway.

**Target2:** The pole hits the doorframe.

Review: Paraphrased orientation contrast with collision target.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F07c (`pole_doorway` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:19/20, T:6/6)

**Context1:** Longer than the doorway width, the thin pole is held either lengthwise or sideways. Sam carries it straight through.

**Context2:** Longer than the doorway width, the thin pole is held either lengthwise or sideways. Both ends strike the doorway sides.

**Target1:** Sam is holding the pole lengthwise.

**Target2:** Sam is holding the pole sideways.

Review: Reverse/diagnostic inference from doorway passage to pole orientation; binary lengthwise/sideways restriction rules out intermediate tilt.

**Diagnostics** · `geometric_reasoning` · `plausible` · `none` — The context restricts orientation to the two named options; assume the remaining dimensions and straight approach clear.

### F07d (`pole_doorway` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:18/20, T:7/7)

**Context1:** The pole's length exceeds the doorway width, while its thickness is smaller. Held sideways, Sam turns it lengthwise.

**Context2:** The pole's length exceeds the doorway width, while its thickness is smaller. Held sideways, Sam does not turn it lengthwise.

**Target1:** The pole can pass through the doorway.

**Target2:** The pole cannot pass through the doorway.

Review: Boundary-safe context negation of a corrective rotation with explicit length and thickness bounds.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — Both the blocking and clearing dimensions are stated; assume straight passage in the resulting orientation and clear remaining axes.

### F07e (`pole_doorway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/17, T:7/6)

**Context1:** The wooden pole is longer than the doorway is wide. Sam carries it end-first toward the doorway.

**Context2:** The wooden pole is longer than the doorway is wide. Sam carries it crosswise toward the doorway.

**Target1:** The pole fits straight through the doorway.

**Target2:** The pole jams across the doorway.

Review: Synonym-contrast orientation variant using end-first/crosswise and fits straight through/jams across.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F07f (`pole_doorway` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:10/10 | fit_target_form=`can_cannot` | matched=F07h)

**Context1:** Both wooden poles fit end-first through the doorway, not crosswise. A points forward; B lies crosswise.

**Context2:** Both wooden poles fit end-first through the doorway, not crosswise. B points forward; A lies crosswise.

**Target1:** Held this way, pole A can pass through the doorway.

**Target2:** Held this way, pole A cannot pass through the doorway.

Review: Both orientation descriptions occur in both contexts; only their assignment to poles A/B changes. The target fixes pole A's current orientation, testing reference tracking alongside clearance.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F08a (`bookshelf_doorway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:15/15, T:7/7)

**Context1:** The narrow bookshelf is taller than the doorway. Sam carries it flat toward the doorway.

**Context2:** The narrow bookshelf is taller than the doorway. Sam carries it upright toward the doorway.

**Target1:** The bookshelf can pass through the doorway.

**Target2:** The bookshelf cannot pass through the doorway.

Review: Vertical orientation-dependent clearance (flat vs upright).

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F08b (`bookshelf_doorway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:15/15, T:8/8)

**Context1:** The narrow shelf is taller than the doorway. Alex carries it horizontally toward the doorway.

**Context2:** The narrow shelf is taller than the doorway. Alex carries it vertically toward the doorway.

**Target1:** The shelf clears the top of the doorway.

**Target2:** The shelf hits the top of the doorway.

Review: Paraphrased horizontal/vertical orientation with top-frame target.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F08c (`bookshelf_doorway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:20/20, T:5/5)

**Context1:** Taller than the doorway upright but shorter flat, the bookshelf is kept flat or upright. It clears the top frame.

**Context2:** Taller than the doorway upright but shorter flat, the bookshelf is kept flat or upright. It hits the top frame.

**Target1:** The bookshelf is lying flat.

**Target2:** The bookshelf is standing upright.

Review: Reverse/diagnostic bookshelf clearance restricting orientation to flat or upright with a 1-word clears/hits contrast.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Explicit dimensional bounds and the binary orientation restriction make the outcome identify the orientation.

### F08d (`bookshelf_doorway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`object` | matched=F08g)

**Context1:** Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 190 cm.

**Context2:** Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 210 cm.

**Target1:** Without turning, the bookshelf can pass straight through without contact.

**Target2:** Without turning, the bookshelf cannot pass straight through without contact.

Review: Width clears in both contexts; only height changes from clearing to exceeding the doorway. Width and height describe the current rectangular cross-section. Straight contact-free passage without turning requires both dimensions to clear.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F08e (`bookshelf_doorway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`object` | matched=F08h)

**Context1:** Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 190 cm.

**Context2:** Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 100 cm, height 190 cm.

**Target1:** Without turning, the bookshelf can pass straight through without contact.

**Target2:** Without turning, the bookshelf cannot pass straight through without contact.

Review: Height clears in both contexts; only width changes from clearing to exceeding the doorway. Matched to F08d so attending to just one axis cannot solve both pairs.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F08f (`bookshelf_doorway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:16/16, T:10/10)

**Context1:** Rectangular doorway: 90×200 cm (width×height). Rigid bookshelf face-on: 80×190 cm; its 80 cm side stays horizontal.

**Context2:** Rectangular doorway: 90×200 cm (width×height). Rigid bookshelf face-on: 80×190 cm; its 190 cm side stays horizontal.

**Target1:** Without turning, the bookshelf can pass straight through without contact.

**Target2:** Without turning, the bookshelf cannot pass straight through without contact.

Review: The same rigid rectangular bookshelf and doorway dimensions occur in both contexts. A quarter-turn changes which side is horizontal: 80-by-190 clears, but 190-by-80 fails on width. The stated side stays horizontal and targets prohibit turning or tilting to rescue passage.

**Diagnostics** · `geometric_reasoning` · `entailed` · `orientation_override` — The side lengths stay fixed. Assign each to the correct axis before checking both clearances.

### F09a (`coin_slot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:18/18, T:9/9)

**Context1:** Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically edge-first.

**Context2:** Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically face-first.

**Target1:** Keeping this orientation, the coin can slide straight through.

**Target2:** Keeping this orientation, the coin cannot slide straight through.

Review: Slot height exceeds coin diameter; thickness < slot width < diameter. Vertical alignment and target wording fix orientation during passage.

**Diagnostics** · `geometric_reasoning` · `entailed` · `orientation_override` — The slot clears the diameter vertically. Only the edge-first orientation presents the thickness horizontally.

### F09b (`coin_slot` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:18/20, T:9/9)

**Context1:** Slot height exceeds coin diameter; width lies between thickness and diameter. Sam turns the vertical, face-first coin edge-first.

**Context2:** Slot height exceeds coin diameter; width lies between thickness and diameter. Sam does not turn the vertical, face-first coin edge-first.

**Target1:** Keeping this orientation, the coin can slide straight through.

**Target2:** Keeping this orientation, the coin cannot slide straight through.

Review: Slot height and width bounds are stated; context negates turning the initially vertical, face-first coin edge-first, and targets preserve the resulting orientation.

**Diagnostics** · `geometric_reasoning` · `entailed` · `orientation_override` — The slot clears the diameter vertically. Only the edge-first orientation presents the thickness horizontally.

### F09c (`coin_slot` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8)

**Context1:** Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it can slide through.

**Context2:** Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it cannot slide through.

**Target1:** The coin is held edge-first against the slot.

**Target2:** The coin is held face-first against the slot.

Review: Slot dimension bounds match the forward variant and explicitly restrict orientation to edge-first or face-first.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Explicit dimensional bounds and the binary orientation restriction make the outcome identify the orientation.

### F10a (`tabletop_hallway` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/16, T:7/7)

**Context1:** The flat tabletop is wider than the narrow hallway. Sam carries it on edge toward the hallway.

**Context2:** The flat tabletop is wider than the narrow hallway. Sam carries it flat toward the hallway.

**Target1:** The tabletop can pass through the hallway.

**Target2:** The tabletop cannot pass through the hallway.

Review: Wide flat panel turned onto its thin edge to clear a narrow hallway.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F10b (`tabletop_hallway` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:18/20, T:7/7)

**Context1:** The tabletop's width exceeds hallway width, while its thickness is smaller. Held flat, Sam tilts it on edge.

**Context2:** The tabletop's width exceeds hallway width, while its thickness is smaller. Held flat, Sam does not tilt it on edge.

**Target1:** The tabletop can pass through the hallway.

**Target2:** The tabletop cannot pass through the hallway.

Review: Boundary-safe context negation of tilting a tabletop onto its edge with explicit width and thickness bounds.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — Both the blocking and clearing dimensions are stated; assume straight passage in the resulting orientation and clear remaining axes.

### F10c (`tabletop_hallway` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:19/20, T:7/6)

**Context1:** Wider than the hallway flat, the thin tabletop is carried flat or on edge. Sam carries it straight through.

**Context2:** Wider than the hallway flat, the thin tabletop is carried flat or on edge. Both edges scrape the hallway walls.

**Target1:** Sam is carrying the tabletop on edge.

**Target2:** Sam is carrying the tabletop flat.

Review: Reverse/diagnostic inference from hallway passage to tabletop orientation; binary flat/on-edge restriction rules out intermediate tilt.

**Diagnostics** · `geometric_reasoning` · `plausible` · `none` — The context restricts orientation to the two named options; assume the remaining dimensions and straight approach clear.

### F10d (`tabletop_hallway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`object` | matched=F10g)

**Context1:** Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 220 cm.

**Context2:** Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 140 cm, height 220 cm.

**Target1:** Without turning, the tabletop can pass straight through without contact.

**Target2:** Without turning, the tabletop cannot pass straight through without contact.

Review: The rigid tabletop is held with the stated width and height across a rectangular hallway. Height clears in both contexts, while width alone changes the result. Straight contact-free passage without turning excludes rotating or tilting the tabletop.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F10e (`tabletop_hallway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`object` | matched=F10h)

**Context1:** Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 220 cm.

**Context2:** Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 260 cm.

**Target1:** Without turning, the tabletop can pass straight through without contact.

**Target2:** Without turning, the tabletop cannot pass straight through without contact.

Review: Width clears in both contexts, while height alone changes the result. Matched to F10d to test both necessary dimensions instead of a single size cue.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F10f (`tabletop_hallway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:16/16, T:10/10)

**Context1:** Rectangular hallway: 120×240 cm (width×height). Rigid tabletop face-on: 100×220 cm; its 100 cm side stays horizontal.

**Context2:** Rectangular hallway: 120×240 cm (width×height). Rigid tabletop face-on: 100×220 cm; its 220 cm side stays horizontal.

**Target1:** Without turning, the tabletop can pass straight through without contact.

**Target2:** Without turning, the tabletop cannot pass straight through without contact.

Review: Tabletop and hallway dimensions stay fixed. A quarter-turn changes the horizontal side: 100-by-220 clears, while 220-by-100 exceeds hallway width. Current orientation must be maintained throughout straight passage.

**Diagnostics** · `geometric_reasoning` · `entailed` · `orientation_override` — The side lengths stay fixed. Assign each to the correct axis before checking both clearances.

### F11a (`book_shelf` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/17, T:7/7)

**Context1:** The hardcover book is taller than the shelf space. Sam holds the book flat at the shelf.

**Context2:** The hardcover book is taller than the shelf space. Sam holds the book upright at the shelf.

**Target1:** The book can slide onto the shelf.

**Target2:** The book cannot slide onto the shelf.

Review: Tall rigid book laid flat vs stood upright to clear a low shelf.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F11b (`book_shelf` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/19, T:7/7)

**Context1:** The book's height exceeds shelf clearance, while its thickness is smaller. Held upright, Sam lays it flat.

**Context2:** The book's height exceeds shelf clearance, while its thickness is smaller. Held upright, Sam does not lay it flat.

**Target1:** The book can slide onto the shelf.

**Target2:** The book cannot slide onto the shelf.

Review: Boundary-safe context negation of laying a book flat with explicit height and thickness bounds.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — Both the blocking and clearing dimensions are stated; assume straight passage in the resulting orientation and clear remaining axes.

### F11c (`book_shelf` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:18/19, T:6/6)

**Context1:** Taller than the shelf gap, the thin book is held flat or upright. Sam slides it smoothly inside.

**Context2:** Taller than the shelf gap, the thin book is held flat or upright. Its top hits the shelf above.

**Target1:** Sam is holding the book flat.

**Target2:** Sam is holding the book upright.

Review: Reverse/diagnostic inference from shelf clearance to book orientation; binary flat/upright restriction rules out intermediate tilt.

**Diagnostics** · `geometric_reasoning` · `plausible` · `none` — The context restricts orientation to the two named options; assume the remaining dimensions and straight approach clear.

### F11d (`book_shelf` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:10/10)

**Context1:** Both books fit flat on this shelf, but are too tall upright. A lies flat; B stands upright.

**Context2:** Both books fit flat on this shelf, but are too tall upright. B lies flat; A stands upright.

**Target1:** Held this way, book A can slide onto the shelf.

**Target2:** Held this way, book A cannot slide onto the shelf.

Review: Both flat/upright descriptions are present in both contexts, with their A/B assignments swapped. Shared fit bounds and fixed-current-orientation targets isolate which book has which orientation.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F12a (`bottle_fridge_shelf` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/17, T:8/8)

**Context1:** The sealed bottle is taller than the fridge shelf space. Sam holds it sideways at the shelf.

**Context2:** The sealed bottle is taller than the fridge shelf space. Sam holds it upright at the shelf.

**Target1:** The bottle can slide onto the fridge shelf.

**Target2:** The bottle cannot slide onto the fridge shelf.

Review: Tall sealed bottle laid sideways vs stood upright on a low fridge shelf.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F12b (`bottle_fridge_shelf` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/19, T:8/8)

**Context1:** The bottle's height exceeds shelf clearance, while its diameter is smaller. Held upright, Sam lays it sideways.

**Context2:** The bottle's height exceeds shelf clearance, while its diameter is smaller. Held upright, Sam does not lay it sideways.

**Target1:** The bottle can slide onto the fridge shelf.

**Target2:** The bottle cannot slide onto the fridge shelf.

Review: Boundary-safe context negation of laying a bottle sideways with explicit height and diameter bounds.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — Both the blocking and clearing dimensions are stated; assume straight passage in the resulting orientation and clear remaining axes.

### F12c (`bottle_fridge_shelf` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:19/19, T:6/6)

**Context1:** Taller than the fridge shelf gap, the bottle is held sideways or upright. Sam slides it onto the shelf.

**Context2:** Taller than the fridge shelf gap, the bottle is held sideways or upright. Its cap hits the upper shelf.

**Target1:** Sam is holding the bottle sideways.

**Target2:** Sam is holding the bottle upright.

Review: Reverse/diagnostic inference from fridge-shelf clearance to bottle orientation; binary sideways/upright restriction rules out intermediate tilt.

**Diagnostics** · `geometric_reasoning` · `plausible` · `none` — The context restricts orientation to the two named options; assume the remaining dimensions and straight approach clear.

### F12d (`bottle_fridge_shelf` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`orientation_flip` | dir=`forward` | words=C:17/17, T:7/7)

**Context1:** The sealed bottle is taller than the fridge shelf space. Sam holds it horizontally at the shelf.

**Context2:** The sealed bottle is taller than the fridge shelf space. Sam holds it vertically at the shelf.

**Target1:** The bottle clears the upper fridge shelf.

**Target2:** The bottle hits the upper fridge shelf.

Review: Synonym-contrast orientation variant using horizontally/vertically and clears/hits instead of sideways/upright and can/cannot slide.

**Diagnostics** · `geometric_reasoning` · `plausible` · `orientation_override` — The original long axis would block passage. Assume the other dimensions clear after turning.

### F07g (`pole_doorway` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12 | successful_entity_position=`first` | matched=F07i)

**Context1:** Both wooden poles fit end-first through the doorway, not crosswise. A points forward; B lies crosswise.

**Context2:** Both wooden poles fit end-first through the doorway, not crosswise. B points forward; A lies crosswise.

**Target1:** Held this way, pole A clears the doorway while pole B jams.

**Target2:** Held this way, pole B clears the doorway while pole A jams.

Review: Target entity-swap counterpart to F07f comparing both wooden poles without can/cannot wording.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F11e (`book_shelf` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:12/12 | successful_entity_position=`first` | matched=F11f)

**Context1:** Both books fit flat on this shelf, but are too tall upright. A lies flat; B stands upright.

**Context2:** Both books fit flat on this shelf, but are too tall upright. B lies flat; A stands upright.

**Target1:** Held this way, book A slides onto the shelf; book B hits.

**Target2:** Held this way, book B slides onto the shelf; book A hits.

Review: Target entity-swap counterpart to F11d comparing both books without can/cannot wording.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F07h (`pole_doorway` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:10/9 | fit_target_form=`outcome` | matched=F07f)

**Context1:** Both wooden poles fit end-first through the doorway, not crosswise. A points forward; B lies crosswise.

**Context2:** Both wooden poles fit end-first through the doorway, not crosswise. B points forward; A lies crosswise.

**Target1:** Held this way, pole A passes straight through the doorway.

**Target2:** Held this way, pole A jams across the doorway.

Review: Physical-outcome target form matched to F07f's exact entailed pole/doorway contexts.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F07i (`pole_doorway` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12 | successful_entity_position=`second` | matched=F07g)

**Context1:** Both wooden poles fit end-first through the doorway, not crosswise. B lies crosswise; A points forward.

**Context2:** Both wooden poles fit end-first through the doorway, not crosswise. A lies crosswise; B points forward.

**Target1:** Held this way, pole A clears the doorway while pole B jams.

**Target2:** Held this way, pole B clears the doorway while pole A jams.

Review: Describe the crosswise pole before the forward-pointing pole.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F11f (`book_shelf` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:12/12 | successful_entity_position=`second` | matched=F11e)

**Context1:** Both books fit flat on this shelf, but are too tall upright. B stands upright; A lies flat.

**Context2:** Both books fit flat on this shelf, but are too tall upright. A stands upright; B lies flat.

**Target1:** Held this way, book A slides onto the shelf; book B hits.

**Target2:** Held this way, book B slides onto the shelf; book A hits.

Review: Describe the upright book before the flat book.

**Diagnostics** · `relational_inference` · `entailed` · `none` — The context supplies the fit rule. Bind the queried objects to their current orientations.

### F08g (`bookshelf_doorway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`opening` | matched=F08d)

**Context1:** Rectangular doorway: width 90 cm, height 210 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 200 cm.

**Context2:** Rectangular doorway: width 90 cm, height 190 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 200 cm.

**Target1:** Without turning, the bookshelf can pass straight through without contact.

**Target2:** Without turning, the bookshelf cannot pass straight through without contact.

Review: Only opening height varies. The larger opening clears. Matched to F08d with the same numerals and clearance margins.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F08h (`bookshelf_doorway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`opening` | matched=F08e)

**Context1:** Rectangular doorway: width 100 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 90 cm, height 190 cm.

**Context2:** Rectangular doorway: width 80 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 90 cm, height 190 cm.

**Target1:** Without turning, the bookshelf can pass straight through without contact.

**Target2:** Without turning, the bookshelf cannot pass straight through without contact.

Review: Only opening width varies. The larger opening clears. Matched to F08e with the same numerals and clearance margins.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F10g (`tabletop_hallway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`opening` | matched=F10d)

**Context1:** Rectangular hallway: width 140 cm, height 240 cm. Rigid rectangular tabletop face-on: width 120 cm, height 220 cm.

**Context2:** Rectangular hallway: width 100 cm, height 240 cm. Rigid rectangular tabletop face-on: width 120 cm, height 220 cm.

**Target1:** Without turning, the tabletop can pass straight through without contact.

**Target2:** Without turning, the tabletop cannot pass straight through without contact.

Review: Only opening width varies. The larger opening clears. Matched to F10d with the same numerals and clearance margins.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

### F10h (`tabletop_hallway` | ContextDiff=`number` | TargetDiff=`concept swap` | manip=`dimension_change` | dir=`forward` | words=C:18/18, T:10/10 | varying_dimension_owner=`opening` | matched=F10e)

**Context1:** Rectangular hallway: width 120 cm, height 260 cm. Rigid rectangular tabletop face-on: width 100 cm, height 240 cm.

**Context2:** Rectangular hallway: width 120 cm, height 220 cm. Rigid rectangular tabletop face-on: width 100 cm, height 240 cm.

**Target1:** Without turning, the tabletop can pass straight through without contact.

**Target2:** Without turning, the tabletop cannot pass straight through without contact.

Review: Only opening height varies. The larger opening clears. Matched to F10e with the same numerals and clearance margins.

**Diagnostics** · `geometric_reasoning` · `entailed` · `one_axis_blocked` — Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.

## Family: `fitting_around` (5 scenarios, 29 pairs)

### F13a (`ring_finger` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/9, T:7/7)

**Context1:** The metal ring's opening is wider than Sam's finger.

**Context2:** The metal ring's opening is narrower than Sam's finger.

**Target1:** The ring can slide onto Sam's finger.

**Target2:** The ring cannot slide onto Sam's finger.

Review: Inverse clearance: compare the ring opening, not its external diameter, with the finger.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F13b (`ring_finger` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/9, T:7/7)

**Context1:** Sam's finger is narrower than the metal ring's opening.

**Context2:** Sam's finger is wider than the metal ring's opening.

**Target1:** The ring can slide onto Sam's finger.

**Target2:** The ring cannot slide onto Sam's finger.

Review: Finger named first; comparison explicitly refers to the ring opening.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F13c (`ring_finger` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:8/8, T:7/7)

**Context1:** The ring's opening is wider than Sam's finger.

**Context2:** Sam's finger is wider than the ring's opening.

**Target1:** The ring can slide onto Sam's finger.

**Target2:** The ring cannot slide onto Sam's finger.

Review: Same-word-bag entity swap for fitting around.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F13d (`ring_finger` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:11/11, T:9/10)

**Context1:** The metal ring is loose enough to slide over Sam's finger.

**Context2:** The metal ring is too tight to slide over Sam's finger.

**Target1:** The metal ring's opening is wider than Sam's finger.

**Target2:** The metal ring's opening is no wider than Sam's finger.

Review: Loose enough/too tight makes the fit diagnosis explicit rather than inferring size from a single failed attempt; no wider includes equality.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F13e (`ring_finger` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/8)

**Context1:** The metal ring's opening is larger across than Sam's finger.

**Context2:** The metal ring's opening is smaller across than Sam's finger.

**Target1:** The ring fits loosely onto Sam's finger.

**Target2:** The ring is too tight for Sam's finger.

Review: Synonym-contrast variant using larger/smaller across and fits loosely/too tight instead of wider/narrower and can/cannot slide.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F13f (`ring_finger` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:9/9, T:7/7)

**Context1:** Sam's finger is narrower than the metal ring's opening.

**Context2:** The metal ring's opening is narrower than Sam's finger.

**Target1:** The ring can slide onto Sam's finger.

**Target2:** The ring cannot slide onto Sam's finger.

Review: Exact same-word-bag entity swap using narrower instead of wider, removing positive-adjective polarity cues.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Treat the finger as a rigid cylinder of uniform width, including the knuckle.

### F14a (`sleeve_pipes` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The metal sleeve's opening is wider than the copper pipe.

**Context2:** The metal sleeve's opening is narrower than the copper pipe.

**Target1:** The sleeve can slide over the pipe.

**Target2:** The sleeve cannot slide over the pipe.

Review: Rigid sleeve over pipe; compare the sleeve opening with the pipe exterior.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F14b (`sleeve_pipes` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:9/9, T:7/7)

**Context1:** The sleeve's opening is wider than the copper pipe.

**Context2:** The copper pipe is wider than the sleeve's opening.

**Target1:** The sleeve can slide over the pipe.

**Target2:** The sleeve cannot slide over the pipe.

Review: Same-word-bag entity swap for sleeve over pipe.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F14c (`sleeve_pipes` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`comparative_chain` | dir=`forward` | words=C:17/18, T:7/7)

**Context1:** The sleeve can slide over pipe A. Pipe B has a smaller outside diameter than pipe A.

**Context2:** The sleeve is too tight for pipe A. Pipe B has a larger outside diameter than pipe A.

**Target1:** The sleeve can slide over pipe B.

**Target2:** The sleeve cannot slide over pipe B.

Review: Monotonic fit inference compares outside diameters, not pipe wall thickness; negative reference explicitly identifies a too-tight fit.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

### F14d (`sleeve_pipes` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/17, T:7/7)

**Context1:** Pipe B has the same outside diameter as pipe A. The sleeve can slide over pipe A.

**Context2:** Pipe B has the same outside diameter as pipe A. The sleeve cannot slide over pipe A.

**Target1:** The sleeve can slide over pipe B.

**Target2:** The sleeve cannot slide over pipe B.

Review: Reference-pipe possibility negation with explicitly equal outside diameters.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

### F14e (`sleeve_pipes` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The copper pipe is narrower than the metal sleeve's opening.

**Context2:** The copper pipe is wider than the metal sleeve's opening.

**Target1:** The sleeve can slide over the pipe.

**Target2:** The sleeve cannot slide over the pipe.

Review: Matched to F14a's targets, with the pipe named first and narrower/wider polarity reversed; compare sensitivity to context phrasing.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F14f (`sleeve_pipes` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/8)

**Context1:** The metal sleeve's opening is wider than the copper pipe.

**Context2:** The metal sleeve's opening is narrower than the copper pipe.

**Target1:** The sleeve slides freely over the pipe.

**Target2:** The sleeve is too tight for the pipe.

Review: Exact F14a contexts with slides freely/too tight targets instead of can/cannot slide; compare sensitivity to target phrasing independently of context phrasing.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F16a (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:8/8 | target_voice=`active` | matched=F16f)

**Context1:** The round metal lid is wider than the pot's opening.

**Context2:** The round metal lid is narrower than the pot's opening.

**Target1:** The lid can completely cover the pot's opening.

**Target2:** The lid cannot completely cover the pot's opening.

Review: Covering inverse clearance: outer moving lid must be wider than the pot's opening.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F16b (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:8/8 | target_voice=`active` | matched=F16g)

**Context1:** The pot's opening is narrower than the round metal lid.

**Context2:** The pot's opening is wider than the round metal lid.

**Target1:** The lid can completely cover the pot's opening.

**Target2:** The lid cannot completely cover the pot's opening.

Review: Pot opening named first, flipping wider/narrower polarity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F16c (`lid_pot` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:10/10, T:9/9)

**Context1:** The flat metal lid is wider than the pot's opening.

**Context2:** The pot's opening is wider than the flat metal lid.

**Target1:** The lid rests over the rim of the pot.

**Target2:** The lid rests inside the rim of the pot.

Review: Same-word-bag entity swap for lid covering a pot.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F16d (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:14/14, T:11/10)

**Context1:** Centered horizontally on the round pot, the flat metal lid rests across the rim.

**Context2:** Centered horizontally on the round pot, the flat metal lid drops into the pot.

**Target1:** The pot's opening is no wider than the flat metal lid.

**Target2:** The pot's opening is wider than the flat metal lid.

Review: Reverse/diagnostic lid-pot coverage; centered horizontal placement and 'no wider' settle the equality boundary.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Centered horizontal placement on a round pot with no-wider target settles the equality boundary.

### F16e (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:8/6)

**Context1:** The round metal lid has a larger diameter than the pot's opening.

**Context2:** The round metal lid has a smaller diameter than the pot's opening.

**Target1:** The lid spans the top of the pot.

**Target2:** The lid slips inside the pot.

Review: Synonym-contrast variant using larger/smaller diameter and spans the top/slips inside instead of wider/narrower and can/cannot cover.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F17a (`cap_bottle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/8 | fit_target_form=`can_cannot` | matched=F17e)

**Context1:** The plastic bottle cap's opening is wider than the bottle's neck.

**Context2:** The plastic bottle cap's opening is narrower than the bottle's neck.

**Target1:** The cap can slip over the bottle's neck.

**Target2:** The cap cannot slip over the bottle's neck.

Review: Inverse clearance: compare the cap opening with the bottle neck exterior.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F17b (`cap_bottle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/8)

**Context1:** The bottle's neck is narrower than the plastic bottle cap's opening.

**Context2:** The bottle's neck is wider than the plastic bottle cap's opening.

**Target1:** The cap can slip over the bottle's neck.

**Target2:** The cap cannot slip over the bottle's neck.

Review: Bottle neck named first; comparison explicitly refers to the cap opening.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F17c (`cap_bottle` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:9/9, T:8/8)

**Context1:** The cap's opening is wider than the bottle's neck.

**Context2:** The bottle's neck is wider than the cap's opening.

**Target1:** The cap can slip over the bottle's neck.

**Target2:** The cap cannot slip over the bottle's neck.

Review: Same-word-bag entity swap for bottle cap over bottle neck.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F17d (`cap_bottle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:12/12, T:9/10)

**Context1:** The rigid cap is loose enough to slide over the bottle's neck.

**Context2:** The rigid cap is too tight to slide over the bottle's neck.

**Target1:** The cap's opening is wider than the bottle's neck.

**Target2:** The cap's opening is no wider than the bottle's neck.

Review: Rigid cap with loose enough/too tight fit diagnosis; compare cap opening with neck exterior, including equality in no wider.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F29a (`washer_bolt` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:7/7)

**Context1:** Washer A has a wider hole than washer B. Only one slips over the steel bolt.

**Context2:** Washer B has a wider hole than washer A. Only one slips over the steel bolt.

**Target1:** Washer A can slip over the bolt.

**Target2:** Washer A cannot slip over the bolt.

Review: Exact same-word-bag outer-varies elimination: when only one rigid washer slips over a bolt, the washer with the wider hole must be the one that fits.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

### F29b (`washer_bolt` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:7/7)

**Context1:** Bolt A is thicker than bolt B. The metal washer slips over only one bolt.

**Context2:** Bolt B is thicker than bolt A. The metal washer slips over only one bolt.

**Target1:** The washer can slip over bolt B.

**Target2:** The washer cannot slip over bolt B.

Review: Exact same-word-bag inner-varies elimination: when a fixed washer slips over only one bolt, it must slip over the thinner bolt, reversing the polarity of F29a.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

### F29c (`washer_bolt` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:7/7)

**Context1:** The steel bolt is smaller across than the metal washer's hole.

**Context2:** The steel bolt is larger across than the metal washer's hole.

**Target1:** The washer can slip over the bolt.

**Target2:** The washer cannot slip over the bolt.

Review: Bolt-first anti-correlated comparison where smaller across maps to fitting and larger across maps to not fitting.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F29d (`washer_bolt` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12 | successful_entity_position=`first` | matched=F29e)

**Context1:** Washer A has a wider hole than washer B. Only one slips over the steel bolt.

**Context2:** Washer B has a wider hole than washer A. Only one slips over the steel bolt.

**Target1:** Washer A slips over the bolt, while washer B is too tight.

**Target2:** Washer B slips over the bolt, while washer A is too tight.

Review: Target entity-swap counterpart to F29a comparing both washers without can/cannot wording.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

### F16f (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:10/10 | target_voice=`passive` | matched=F16a)

**Context1:** The round metal lid is wider than the pot's opening.

**Context2:** The round metal lid is narrower than the pot's opening.

**Target1:** The pot's opening can be completely covered by the lid.

**Target2:** The pot's opening cannot be completely covered by the lid.

Review: Passive-target counterpart to F16a holding lid-first contexts and gold evidence fixed.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F16g (`lid_pot` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:10/10 | target_voice=`passive` | matched=F16b)

**Context1:** The pot's opening is narrower than the round metal lid.

**Context2:** The pot's opening is wider than the round metal lid.

**Target1:** The pot's opening can be completely covered by the lid.

**Target2:** The pot's opening cannot be completely covered by the lid.

Review: Passive-target counterpart to F16b holding pot-first contexts and gold evidence fixed.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a round opening and a centered horizontal lid.

### F17e (`cap_bottle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/9 | fit_target_form=`outcome` | matched=F17a)

**Context1:** The plastic bottle cap's opening is wider than the bottle's neck.

**Context2:** The plastic bottle cap's opening is narrower than the bottle's neck.

**Target1:** The cap slips loosely over the bottle's neck.

**Target2:** The cap is too tight for the bottle's neck.

Review: Physical-outcome target form matched to F17a's exact cap/bottle contexts.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume round, uniform sections with no flange, thread or other obstruction.

### F29e (`washer_bolt` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:12/12 | successful_entity_position=`second` | matched=F29d)

**Context1:** Washer B has a narrower hole than washer A. Only one slips over the steel bolt.

**Context2:** Washer A has a narrower hole than washer B. Only one slips over the steel bolt.

**Target1:** Washer A slips over the bolt, while washer B is too tight.

**Target2:** Washer B slips over the bolt, while washer A is too tight.

Review: Reverse the comparison using narrower so the wider hole is mentioned second.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Transfer or eliminate a fit outcome assuming diameter alone determines passage.

## Family: `containment_capacity` (3 scenarios, 19 pairs)

### F21a (`jar_marbles` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:8/8, T:7/7)

**Context1:** The glass jar is half full of marbles.

**Context2:** The glass jar is completely full of marbles.

**Target1:** More marbles can fit inside the jar.

**Target2:** More marbles cannot fit inside the jar.

Review: Storage fullness with rigid marbles; adding the same item avoids size ambiguity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous space for another when partly filled.

### F21b (`jar_marbles` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:12/10, T:7/7)

**Context1:** The jar still has space deeper than a marble above the marbles.

**Context2:** The jar has no empty space left above the marbles.

**Target1:** More marbles can fit inside the jar.

**Target2:** More marbles cannot fit inside the jar.

Review: Presence vs absence negation of remaining marble-sized storage space.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous cross-section for one more marble when space remains.

### F21c (`jar_marbles` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:13/13, T:7/6)

**Context1:** When Sam drops one more marble in, it settles inside the glass jar.

**Context2:** When Sam drops one more marble in, it spills over the glass jar.

**Target1:** The jar still had empty space left.

**Target2:** The jar was already completely full.

Review: Reverse/diagnostic inference from adding one more marble to prior jar capacity.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous cross-section for one more marble when space remains.

### F21d (`jar_marbles` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/10, T:8/8)

**Context1:** The glass jar is only partly filled with marbles.

**Context2:** The glass jar is filled to the brim with marbles.

**Target1:** The jar still has room for more marbles.

**Target2:** The jar has no room for more marbles.

Review: Synonym-contrast capacity variant using partly filled/filled to the brim and still has room/has no room.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous space for another when partly filled.

### F21e (`jar_marbles` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:8/8 | jar_target_polarity=`has_room` | matched=F21f)

**Context1:** The red jar is half full of marbles. The blue jar is completely full of marbles.

**Context2:** The blue jar is half full of marbles. The red jar is completely full of marbles.

**Target1:** More marbles can fit inside the red jar.

**Target2:** More marbles can fit inside the blue jar.

Review: The jars exchange fill levels. Only the color changes between the two targets.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous space for another when partly filled.

### F21f (`jar_marbles` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:9/9 | jar_target_polarity=`no_room` | matched=F21e)

**Context1:** The red jar is half full of marbles. The blue jar is completely full of marbles.

**Context2:** The blue jar is half full of marbles. The red jar is completely full of marbles.

**Target1:** The blue jar has no room for more marbles.

**Target2:** The red jar has no room for more marbles.

Review: The jars exchange fill levels. Only the color changes between the two targets.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume comparable marbles and enough contiguous space for another when partly filled.

### F27a (`box_block_stack` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:9/9)

**Context1:** The top of the block stack sits below the box's rim.

**Context2:** The top of the block stack sits above the box's rim.

**Target1:** The flat lid can close without moving the blocks.

**Target2:** The flat lid cannot close without moving the blocks.

Review: Rigid block stack relative to the box rim; the flat lid must close without moving or compressing the blocks. Below/above changes one word.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27b (`box_block_stack` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:12/12, T:9/9 | rim_comparative=`higher` | lid_target_form=`can_cannot` | matched=F27f, F27g)

**Context1:** The box's rim is higher than the top of the block stack.

**Context2:** The top of the block stack is higher than the box's rim.

**Target1:** The flat lid can close without moving the blocks.

**Target2:** The flat lid cannot close without moving the blocks.

Review: Exact same-word-bag entity swap comparing the box rim with the rigid stack top; target preserves the block arrangement.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27c (`box_block_stack` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:8/8, T:9/9)

**Context1:** No wooden block sticks above the box's rim.

**Context2:** A wooden block sticks above the box's rim.

**Target1:** The flat lid can close without moving the blocks.

**Target2:** The flat lid cannot close without moving the blocks.

Review: No/A minimal contrast for rigid blocks protruding above the rim. The flat lid may rest on flush blocks; targets forbid moving the contents.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27d (`box_block_stack` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:17/16, T:6/7 | context_voice=`active` | matched=F27h)

**Context1:** Sam lowers the box's flat lid straight down; it rests on the rim without touching the blocks.

**Context2:** Sam lowers the box's flat lid straight down; it hits the blocks before reaching the rim.

**Target1:** The blocks stay below the rim.

**Target2:** The blocks stick out above the rim.

Review: Reverse/diagnostic inference from lowering the box's flat lid straight down: resting on the rim without touching vs hitting the blocks before reaching the rim.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27e (`box_block_stack` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/7)

**Context1:** The top of the block stack stays under the box's rim.

**Context2:** The top of the block stack extends past the box's rim.

**Target1:** The flat lid shuts cleanly over the blocks.

**Target2:** The flat lid hits the top block.

Review: Synonym-contrast variant using stays under/extends past and shuts cleanly over/hits the top block instead of below/above and can/cannot close.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27f (`box_block_stack` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:12/12, T:9/9 | rim_comparative=`lower` | matched=F27b)

**Context1:** The top of the block stack is lower than the box's rim.

**Context2:** The box's rim is lower than the top of the block stack.

**Target1:** The flat lid can close without moving the blocks.

**Target2:** The flat lid cannot close without moving the blocks.

Review: Reverse both subjects and use lower to preserve the rim and stack ordering.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F27g (`box_block_stack` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:12/12, T:8/10 | lid_target_form=`contact` | matched=F27b)

**Context1:** The box's rim is higher than the top of the block stack.

**Context2:** The top of the block stack is higher than the box's rim.

**Target1:** The flat lid rests directly on the rim.

**Target2:** The flat lid hits the blocks before reaching the rim.

Review: Keep the higher comparisons and predict where the lid stops as it is lowered.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

### F28a (`box_cube_space` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:9/9)

**Context1:** The box has a cube-shaped space left, larger than the wooden cube.

**Context2:** The box has a cube-shaped space left, smaller than the wooden cube.

**Target1:** The wooden cube can fit entirely inside that space.

**Target2:** The wooden cube cannot fit entirely inside that space.

Review: Remaining capacity is a cube-shaped space; comparing two cubes establishes fit in all three dimensions. Entire containment, rather than passage through an entrance, is queried.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Compare the cube with the available space on all axes, independent of the entry path.

### F28b (`box_cube_space` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:9/9 | cube_comparative=`larger` | matched=F28e)

**Context1:** The box's remaining cube-shaped space is larger than the wooden cube.

**Context2:** The wooden cube is larger than the box's remaining cube-shaped space.

**Target1:** The wooden cube can fit entirely inside that space.

**Target2:** The wooden cube cannot fit entirely inside that space.

Review: Exact same-word-bag entity swap between remaining cubic space and the rigid cube; larger moving object reverses the fit judgment.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Compare the cube with the available space on all axes, independent of the entry path.

### F28c (`box_cube_space` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:12/13, T:9/9)

**Context1:** The box's remaining cube-shaped space is big enough for the wooden cube.

**Context2:** The box's remaining cube-shaped space is not big enough for the wooden cube.

**Target1:** The wooden cube can fit entirely inside that space.

**Target2:** The wooden cube cannot fit entirely inside that space.

Review: Is/is not big enough negation. Entire containment permits boundary contact: the positive structured example includes equal cube dimensions; the negative space is smaller.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — Big enough for the cube restates the requested fit judgment.

### F28d (`box_cube_space` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:16/16, T:9/9)

**Context1:** The wooden cube is smaller than the remaining open space in the box in every direction.

**Context2:** The wooden cube is bigger than the remaining open space in the box in every direction.

**Target1:** The wooden cube can fit entirely inside that space.

**Target2:** The wooden cube cannot fit entirely inside that space.

Review: Cube-first reversed-polarity comparison across every direction, flipping smaller/bigger polarity relative to F28a.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Compare the cube with the available space on all axes, independent of the entry path.

### F28e (`box_cube_space` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:9/9 | cube_comparative=`smaller` | matched=F28b)

**Context1:** The wooden cube is smaller than the box's remaining cube-shaped space.

**Context2:** The box's remaining cube-shaped space is smaller than the wooden cube.

**Target1:** The wooden cube can fit entirely inside that space.

**Target2:** The wooden cube cannot fit entirely inside that space.

Review: Reverse both subjects and use smaller to preserve the space and cube ordering.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Compare the cube with the available space on all axes, independent of the entry path.

### F27h (`box_block_stack` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:19/18, T:6/7 | context_voice=`passive` | matched=F27d)

**Context1:** The box's flat lid is lowered straight down by Sam; it rests on the rim without touching the blocks.

**Context2:** The box's flat lid is lowered straight down by Sam; it hits the blocks before reaching the rim.

**Target1:** The blocks stay below the rim.

**Target2:** The blocks stick out above the rim.

Review: Passive-voice counterpart to F27d holding the reverse-diagnostic rim targets and gold evidence fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat lid can reach the rim if no rigid block extends above it.

## Family: `path_obstruction` (5 scenarios, 29 pairs)

### F22a (`door_open_box` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:17/17, T:7/7)

**Context1:** The door works normally. A fixed box sits outside the door's swing path; everything else is clear.

**Context2:** The door works normally. A fixed box sits inside the door's swing path; everything else is clear.

**Target1:** The door can open all the way.

**Target2:** The door cannot open all the way.

Review: One-word outside/inside position contrast; normal door operation, fixed box, and otherwise clear swing path are shared premises.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F22b (`door_open_box` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:17/17, T:5/5)

**Context1:** In the door's swing line, the fixed box sits farther from the hinge than the door's width.

**Context2:** In the door's swing line, the fixed box sits closer to the hinge than the door's width.

**Target1:** The door clears the box.

**Target2:** The door hits the box.

Review: Explicit sweep-radius comparison from the hinge along the door's swing line.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Distance from the hinge along the door's swing line directly determines whether the door clears or hits the fixed box.

### F22c (`door_open_box` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:14/15, T:7/7)

**Context1:** The door works normally. Its swing path contains no fixed box or other obstruction.

**Context2:** The door works normally. Its swing path contains a fixed box and no other obstruction.

**Target1:** The door can open all the way.

**Target2:** The door cannot open all the way.

Review: Normal door operation and an otherwise unobstructed swing path; negation concerns the named fixed box.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F22d (`door_open_box` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:18/17, T:5/6)

**Context1:** The door works normally. A fixed box sits out of the way of its swing; nothing else interferes.

**Context2:** The door works normally. A fixed box sits in the way of its swing; nothing else interferes.

**Target1:** The door swings fully open.

**Target2:** The door stops against the box.

Review: Synonym-contrast obstruction variant using out of/in the way of its swing and swings fully open/stops against the box.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — The context directly states whether the route is blocked and excludes other interference.

### F23a (`door_shut_block` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:8/8, T:7/7)

**Context1:** A thick wooden block sits beside the doorway.

**Context2:** A thick wooden block sits inside the doorway.

**Target1:** The door can shut all the way.

**Target2:** The door cannot shut all the way.

Review: Door closure blocked vs clear by moving the same block.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F23b (`door_shut_block` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:8/8, T:5/5)

**Context1:** The wooden block sits clear of the doorway.

**Context2:** The wooden block sits squarely in the doorway.

**Target1:** The door swings completely shut.

**Target2:** The door hits the block.

Review: Paraphrased doorway obstruction with collision target.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F23c (`door_shut_block` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:14/15, T:7/7)

**Context1:** The door works normally. Its closing path contains no fixed block or other obstruction.

**Context2:** The door works normally. Its closing path contains a fixed block and no other obstruction.

**Target1:** The door can shut all the way.

**Target2:** The door cannot shut all the way.

Review: Normal door operation and an otherwise unobstructed closing path; negation concerns the named fixed block.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F24a (`driveway_van` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:20/20, T:8/8)

**Context1:** The car sits in the narrow driveway. A delivery van is parked far past the exit. Everything else is clear.

**Context2:** The car sits in the narrow driveway. A delivery van is parked right across the exit. Everything else is clear.

**Target1:** The car can pull out of the driveway.

**Target2:** The car cannot pull out of the driveway.

Review: Car is explicitly inside the driveway; van placement changes against a shared otherwise-clear setting.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F24b (`driveway_van` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:16/16, T:8/8)

**Context1:** The car sits in the narrow driveway. No van blocks its exit; everything else is clear.

**Context2:** The car sits in the narrow driveway. A van blocks its exit; everything else is clear.

**Target1:** The car can pull out of the driveway.

**Target2:** The car cannot pull out of the driveway.

Review: Car location and an otherwise clear exit are shared; No/A is the only context difference.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — The context directly states whether the route is blocked and excludes other interference.

### F24c (`driveway_van` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:19/19, T:8/7)

**Context1:** The car sits in the narrow driveway. The delivery van sits clear of the exit. Everything else is clear.

**Context2:** The car sits in the narrow driveway. The delivery van sits right across the exit. Everything else is clear.

**Target1:** The car drives straight out of the driveway.

**Target2:** The car is trapped inside the driveway.

Review: Car is explicitly inside the driveway; van placement changes against a shared otherwise-clear setting.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F24d (`driveway_van` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:8/8)

**Context1:** In the narrow dead-end driveway, the car sits between the parked van and the street.

**Context2:** In the narrow dead-end driveway, the parked van sits between the car and the street.

**Target1:** The car can pull out onto the street.

**Target2:** The car cannot pull out onto the street.

Review: Exact same-word-bag 1D ordering swap in a narrow dead-end driveway with no blocking/clearing cue words.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F25a (`bike_path_log` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:10/10, T:8/8)

**Context1:** A thick fallen log lies beside the narrow bike path.

**Context2:** A thick fallen log lies across the narrow bike path.

**Target1:** Sam can ride straight down the bike path.

**Target2:** Sam cannot ride straight down the bike path.

Review: Narrow outdoor bike path blocked vs clear by fallen log placement.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F25b (`bike_path_log` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:15/15, T:8/8)

**Context1:** No fixed log blocks the narrow bike path; the rest of the path is clear.

**Context2:** A fixed log blocks the narrow bike path; the rest of the path is clear.

**Target1:** Sam can ride straight down the bike path.

**Target2:** Sam cannot ride straight down the bike path.

Review: No/A minimal contrast; a fixed log is the only possible path obstruction.

**Diagnostics** · `semantic_equivalence` · `entailed` · `none` — The context directly states whether the route is blocked and excludes other interference.

### F25c (`bike_path_log` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:18/18, T:8/9)

**Context1:** The log is too high to ride over. Sam can ride past it without leaving the narrow path.

**Context2:** The log is too high to ride over. Sam cannot ride past it without leaving the narrow path.

**Target1:** The log leaves part of the path open.

**Target2:** The log blocks the full width of the path.

Review: Accepted can/cannot contrast replaces voluntary stopping; targets contrast partial opening against full-width blocking so partial-intrusion logs are handled cleanly.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume the specified log is the only obstruction; targets contrast partial opening with full-width blocking.

### F25d (`bike_path_log` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:15/14, T:6/7)

**Context1:** The narrow bike path is otherwise clear. A thick fixed log sits off the trail.

**Context2:** The narrow bike path is otherwise clear. A thick fixed log spans the trail.

**Target1:** Sam rides smoothly past the log.

**Target2:** Sam has to stop at the log.

Review: Synonym-contrast obstruction variant using sits off/spans the trail and rides smoothly past/has to stop at.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F25e (`bike_path_log` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:18/18, T:8/8)

**Context1:** Sam bikes in the right lane of the fenced path. A fixed log lies across the left lane.

**Context2:** Sam bikes in the right lane of the fenced path. A fixed log lies across the right lane.

**Target1:** Staying in lane, Sam can ride straight past.

**Target2:** Staying in lane, Sam cannot ride straight past.

Review: Neutral left/right lane-matching obstruction contrast; staying in lane rules out swerving around the fixed log.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F26a (`train_track_block` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:10/10, T:7/6)

**Context1:** A heavy wooden block sits beside the toy train track.

**Context2:** A heavy wooden block sits on the toy train track.

**Target1:** The toy train rolls past the block.

**Target2:** The toy train hits the block.

Review: Fixed-rail obstruction with block beside vs on the toy train track.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F26b (`train_track_block` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:18/18, T:11/11)

**Context1:** The toy train works normally. No fixed block spans the middle of its track. Everything else is clear.

**Context2:** The toy train works normally. A fixed block spans the middle of its track. Everything else is clear.

**Target1:** The toy train can roll the full length of the track.

**Target2:** The toy train cannot roll the full length of the track.

Review: The train must travel the full length of the track. Only the presence of the block changes.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F26c (`train_track_block` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:13/13, T:8/7)

**Context1:** The working toy train can roll past the fixed block without touching it.

**Context2:** The working toy train cannot roll past the fixed block without touching it.

**Target1:** The block is clear of the train's path.

**Target2:** The block is in the train's path.

Review: Accepted can/cannot contact-free passage contrast with a working train and fixed block. Targets refer to the train body path rather than the rails alone.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume the specified block is the only possible reason for failure to pass.

### F26d (`train_track_block` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:7/7)

**Context1:** On a straight single track, the toy train sits between the fixed block and the tunnel.

**Context2:** On a straight single track, the fixed block sits between the toy train and the tunnel.

**Target1:** The toy train can reach the tunnel.

**Target2:** The toy train cannot reach the tunnel.

Review: Exact same-word-bag 1D spatial ordering swap along a single track with no blocking/clearing cue words.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F26e (`train_track_block` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:17/17, T:11/11)

**Context1:** The toy train runs on track A. A fixed wooden block spans the middle of track B.

**Context2:** The toy train runs on track A. A fixed wooden block spans the middle of track A.

**Target1:** The toy train can roll the full length of its track.

**Target2:** The toy train cannot roll the full length of its track.

Review: The train must travel the full length of track A. Only the track with the block changes.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F26f (`train_track_block` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | successful_entity_position=`first` | matched=F26i)

**Context1:** On separate straight tracks, the red train's track is clear while a fixed block sits on the blue train's track.

**Context2:** On separate straight tracks, the blue train's track is clear while a fixed block sits on the red train's track.

**Target1:** The red train rolls freely while the blue train stops short.

**Target2:** The blue train rolls freely while the red train stops short.

Review: Exact word-bag swap in both contexts and targets for two working trains on separate tracks.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F22e (`door_open_box` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:17/17, T:5/6 | context_voice=`active` | matched=F22f)

**Context1:** The door works normally. Sam sets a fixed box outside the door's swing path; nothing else interferes.

**Context2:** The door works normally. Sam sets a fixed box inside the door's swing path; nothing else interferes.

**Target1:** The door swings fully open.

**Target2:** The door stops against the box.

Review: Active-voice baseline for door/box path obstruction with concrete swing/stop targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F22f (`door_open_box` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:19/19, T:5/6 | context_voice=`passive` | matched=F22e)

**Context1:** The door works normally. A fixed box is set by Sam outside the door's swing path; nothing else interferes.

**Context2:** The door works normally. A fixed box is set by Sam inside the door's swing path; nothing else interferes.

**Target1:** The door swings fully open.

**Target2:** The door stops against the box.

Review: Passive-voice counterpart to F22e holding the door-swing targets and gold evidence fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.

### F24e (`driveway_van` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:18/18, T:8/8 | context_voice=`active` | matched=F24f)

**Context1:** The car sits in the driveway. Leo parks a van far past the exit; everything else is clear.

**Context2:** The car sits in the driveway. Leo parks a van right across the exit; everything else is clear.

**Target1:** The car can pull out of the driveway.

**Target2:** The car cannot pull out of the driveway.

Review: Active-voice baseline for driveway/van obstruction matched to passive F24f.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F24f (`driveway_van` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`position_flip` | dir=`forward` | words=C:20/20, T:8/8 | context_voice=`passive` | matched=F24e)

**Context1:** The car sits in the driveway. A van is parked by Leo far past the exit; everything else is clear.

**Context2:** The car sits in the driveway. A van is parked by Leo right across the exit; everything else is clear.

**Target1:** The car can pull out of the driveway.

**Target2:** The car cannot pull out of the driveway.

Review: Passive-voice counterpart to F24e holding the driveway targets and gold evidence fixed.

**Diagnostics** · `physical_relation` · `plausible` · `none` — Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.

### F26g (`train_track_block` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:9/7 | target_voice=`active` | matched=F26h)

**Context1:** On a straight single track, the toy train sits between the fixed block and the tunnel.

**Context2:** On a straight single track, the fixed block sits between the toy train and the tunnel.

**Target1:** The fixed block does not stop the toy train.

**Target2:** The fixed block stops the toy train.

Review: Active-target baseline on F26d's exact word-bag track contexts without can/cannot wording.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F26h (`train_track_block` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:10/9 | target_voice=`passive` | matched=F26g)

**Context1:** On a straight single track, the toy train sits between the fixed block and the tunnel.

**Context2:** On a straight single track, the fixed block sits between the toy train and the tunnel.

**Target1:** The toy train is not stopped by the fixed block.

**Target2:** The toy train is stopped by the fixed block.

Review: Passive-target counterpart to F26g holding F26d's exact word-bag track contexts fixed.

**Diagnostics** · `relational_inference` · `plausible` · `none` — Use order or lane identity to locate the obstacle and assume the rest of the route is clear.

### F26i (`train_track_block` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | successful_entity_position=`second` | matched=F26f)

**Context1:** On separate straight tracks, a fixed block sits on the blue train's track while the red train's track is clear.

**Context2:** On separate straight tracks, a fixed block sits on the red train's track while the blue train's track is clear.

**Target1:** The red train rolls freely while the blue train stops short.

**Target2:** The blue train rolls freely while the red train stops short.

Review: Describe the blocked track before the clear track.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A working door or train has an otherwise clear path and the only candidate obstruction is fixed.
