# Archived examples outside rigid-body scope

Excluded from active scoring. Original v0.2 wording and gold evidence are preserved; wording review remains pending.

# Physical relations — fit & clearance (15 minimal pairs)

Tests whether a model tracks **rigid-body spatial constraints**—how relative size, orientation, inner/outer role, fill level, and obstacles determine whether solid objects pass, clear, enclose, or block one another—across phrasing flips, entity swaps, negation, and reverse inference.

Covers **2 principles (`family`)** and **4 scenarios (`scenario_group_id`)**, with 3–4 wording/contrast variants per scenario.
Constraints: contexts <= 20 words (|C1-C2| <= 2), targets <= 12 words (|T1-T2| <= 2), rigid/fixed-shape objects only.

Context1 supports Target1; Context2 supports Target2. Human wording review is pending.

## Original family labels

| Principle (`family`) | What it tests | Scenarios | Pairs |
| --- | --- | ---: | ---: |
| `fitting_around` | Inverse clearance: an outer moving object must be larger than the inner object or opening it slides over, wraps around, or covers. | 1 | 4 |
| `containment_capacity` | Containment limits and surface levels relative to a rim or top (room left vs. overflowing, spilling in, submerging, or blocking a lid). | 3 | 11 |

## Family: `fitting_around` (1 scenarios, 4 pairs)

### F15a (`strap_bundle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The strap is longer than the distance around the bundle.

**Context2:** The strap is shorter than the distance around the bundle.

**Target1:** The strap can wrap around the bundle.

**Target2:** The strap cannot wrap around the bundle.

Review: Wrapping around: outer strap length must exceed bundle perimeter.

### F15b (`strap_bundle` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The distance around the bundle is shorter than the strap.

**Context2:** The distance around the bundle is longer than the strap.

**Target1:** The strap can wrap around the bundle.

**Target2:** The strap cannot wrap around the bundle.

Review: Bundle perimeter named first, flipping longer/shorter polarity.

### F15c (`strap_bundle` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:11/11, T:8/8)

**Context1:** The leather strap is longer than the distance around the bundle.

**Context2:** The distance around the bundle is longer than the leather strap.

**Target1:** The leather strap can wrap around the bundle.

**Target2:** The leather strap cannot wrap around the bundle.

Review: Same-word-bag entity swap for wrapping around.

### F15d (`strap_bundle` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:9/9, T:10/10)

**Context1:** The strap wraps all the way around the bundle.

**Context2:** The strap falls short of wrapping around the bundle.

**Target1:** The strap is longer than the distance around the bundle.

**Target2:** The distance around the bundle is longer than the strap.

Review: Reverse/diagnostic wrapping-around with entity variable swap in targets.

## Family: `containment_capacity` (3 scenarios, 11 pairs)

### F18a (`mud_boots` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:5/5)

**Context1:** Sam steps into mud that reaches below the top of the boots.

**Context2:** Sam steps into mud that reaches above the top of the boots.

**Target1:** Mud stays outside the boots.

**Target2:** Mud spills inside the boots.

Review: Outside level explicitly referenced to boot rim while standing in mud.

### F18b (`mud_boots` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:13/13, T:5/5)

**Context1:** Standing in the mud, the top of the boots sits above the surface.

**Context2:** Standing in the mud, the top of the boots sits below the surface.

**Target1:** Mud stays outside the boots.

**Target2:** Mud spills inside the boots.

Review: Boot rim named first, flipping above/below polarity.

### F18c (`mud_boots` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:13/13, T:5/5)

**Context1:** Where Sam stands, the top of the boots is higher than the mud.

**Context2:** Where Sam stands, the mud is higher than the top of the boots.

**Target1:** Mud stays outside the boots.

**Target2:** Mud gets inside the boots.

Review: Same-word-bag entity swap for rim clearance.

### F18d (`mud_boots` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:12/12, T:10/10)

**Context1:** As Sam stands on the muddy path, mud stays outside the boots.

**Context2:** As Sam stands on the muddy path, mud pours inside the boots.

**Target1:** The top of the boots is higher than the mud.

**Target2:** The mud is higher than the top of the boots.

Review: Reverse/diagnostic mud-boot rim level with entity variable swap in targets.

### F19a (`hamper_lid` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:9/9, T:8/8)

**Context1:** The clothes sit below the rim of the hamper.

**Context2:** The clothes rise above the rim of the hamper.

**Target1:** The lid can close flat on the hamper.

**Target2:** The lid cannot close flat on the hamper.

Review: Interior fill level relative to hamper rim; clothes named first.

### F19b (`hamper_lid` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:11/11, T:8/8)

**Context1:** The rim of the hamper sits above the pile of clothes.

**Context2:** The rim of the hamper sits below the pile of clothes.

**Target1:** The lid can close flat on the hamper.

**Target2:** The lid cannot close flat on the hamper.

Review: Hamper rim named first, flipping above/below polarity.

### F19c (`hamper_lid` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:12/12, T:5/6)

**Context1:** The rim of the hamper is higher than the pile of clothes.

**Context2:** The pile of clothes is higher than the rim of the hamper.

**Target1:** The hamper lid closes flat.

**Target2:** The hamper lid stays propped open.

Review: Same-word-bag entity swap for hamper lid closure.

### F19d (`hamper_lid` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`outcome_flip` | dir=`reverse_diagnostic` | words=C:8/9, T:12/12)

**Context1:** Placed on the hamper, the lid closes flat.

**Context2:** Placed on the hamper, the lid rests tilted open.

**Target1:** The rim of the hamper is higher than the pile of clothes.

**Target2:** The pile of clothes is higher than the rim of the hamper.

Review: Reverse/diagnostic hamper lid closure with entity variable swap in targets.

### F20a (`stream_stone` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:10/10, T:7/7)

**Context1:** The stream reaches below the top of the flat stone.

**Context2:** The stream reaches above the top of the flat stone.

**Target1:** The top of the stone stays dry.

**Target2:** The top of the stone is underwater.

Review: Water level relative to stepping stone top; stream named first.

### F20b (`stream_stone` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`polarity_flip` | dir=`forward` | words=C:12/12, T:7/7)

**Context1:** In the stream, the top of the stone sits above the water.

**Context2:** In the stream, the top of the stone sits below the water.

**Target1:** The top of the stone stays dry.

**Target2:** The top of the stone is underwater.

Review: Stone top named first, flipping above/below polarity.

### F20c (`stream_stone` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:13/13, T:5/5)

**Context1:** In the stream, the top of the stone is higher than the water.

**Context2:** In the stream, the water is higher than the top of the stone.

**Target1:** The stone's top stays dry.

**Target2:** The stone's top goes underwater.

Review: Same-word-bag entity swap for stepping-stone water level.
