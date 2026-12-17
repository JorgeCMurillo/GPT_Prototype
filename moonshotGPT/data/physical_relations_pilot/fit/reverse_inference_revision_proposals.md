# Reverse-inference revision proposals

This audit covers the wording shared by v0.14 and v0.15. F04c, F06d, F08c, F09c, F13d, F17d, F25c and F26c have active wording
revisions; F27d adds a reverse containment contrast. Candidate sections below identify their status. Other audit entries
remain review guidance, not applied replacements. Human wording review remains
pending.

Forward inference predicts an outcome from geometry. Reverse inference uses an outcome to identify geometry; it needs controls that rule out other ordinary explanations. Prefer a weaker conclusion that actually follows over assuming a single cause of failure.

## Candidate revisions and the accepted bookshelf pair

### F06d: car and posts — active wording

Words C: 11/11, T: 10/11.

**Context1:** Driving straight down the middle, the car clears both gate posts.

**Context2:** Driving straight down the middle, the car hits both gate posts.

**Target1:** The opening between the posts is wider than the car.

**Target2:** The opening between the posts is no wider than the car.

### F04c: marble and grate — active wording

Words C: 13/13, T: 10/11.

**Context1:** The glass marble can fall through the grate's gaps without touching the bars.

**Context2:** The glass marble cannot fall through the grate's gaps without touching the bars.

**Target1:** The gaps in the grate are wider than the marble.

**Target2:** The gaps in the grate are no wider than the marble.

### F08c: bookshelf and doorway — active wording

Words C: 15/15, T: 5/5.

**Context1:** The bookshelf is taller than the doorway, but shorter flat. It clears the top frame.

**Context2:** The bookshelf is taller than the doorway, but shorter flat. It hits the top frame.

**Target1:** The bookshelf is lying flat.

**Target2:** The bookshelf is standing upright.

The car pair states the centered path directly. The marble pair now describes
contact-free passage as a physical possibility rather than one observed landing.
Both use wider/no-wider target contrasts so the negative side includes equality.
Their target metadata is concept swap, not an exact entity swap.

The bookshelf contexts use the shared height comparison and clears/hits.
The targets remain lying flat/standing upright without enumerating alternatives
in the context.

## Audit of every active reverse pair

| Pair | Needed revision or disposition |
| --- | --- |
| F02d (`car_speed_bump`) | Car/bump motion changes chassis height as wheels climb; scraping also includes contact at equality. Constrain chassis height/path or replace this reverse scene; merely adding “slowly” is insufficient. |
| F03c (`door_mat`) | Fix door gap and mat thickness; specify contact with the mat, rather than generic sticking. Use “no thinner than the gap” on contact, or explicitly exclude equality. |
| F04c (`marble_grate`) | Applied in v0.7: can/cannot fall through without touching the bars, with wider/no wider targets. |
| F06d (`car_gate`) | Active: driving straight down the middle, clears/hits both posts; wider/no wider includes equality. |
| F07c (`pole_doorway`) | Restrict to horizontal lengthwise/sideways positions, a fixed heading and centered straight passage; establish that the pole cross-section fits. Review whether these premises fit naturally within 20 words. |
| F08c (`bookshelf_doorway`) | Active: shared height comparison, clears/hits the top frame; targets remain lying flat/standing upright. |
| F09c (`coin_slot`) | Applied in v0.7: explicit slot height/width bounds and can/cannot slide through while held this way. Edge-first/face-first targets remain. |
| F10c (`tabletop_hallway`) | Give panel thickness, width and ceiling-clearance bounds; restrict flat/on-edge travel along one heading. Scraping does not alone establish the exact orientation; park if controls become unwieldy. |
| F11c (`book_shelf`) | Give thickness < shelf clearance < book height; allow only flat/upright sliding at shelf level. Identify contact with the upper shelf, with other dimensions clear. |
| F12c (`bottle_fridge_shelf`) | Give diameter < shelf clearance < bottle height; allow only sideways/upright sliding at shelf level. Identify upper-shelf contact; establish depth and width suffice. |
| F13d (`ring_finger`) | Applied in v0.7: loose enough/too tight to slide identifies a fit diagnosis, with opening wider/no wider targets. Human review of finger geometry remains pending. |
| F16d (`lid_pot`) | Use a round horizontal lid, round opening, centered placement and clear interior. Resting on the rim and falling inside still require care about exact equality; targets must match the chosen boundary convention. |
| F17d (`cap_bottle`) | Applied in v0.7: rigid cap, loose enough/too tight to slide, with opening wider/no wider targets. |
| F21c (`jar_marbles`) | Retained as authored by user preference: the ordinary reading contrasts room remaining with a full jar; no extra pouring controls are added. |
| F25c (`bike_path_log`) | Applied in v0.9: log too high to ride over; can/cannot ride past without leaving the narrow path. Beside/across targets retained. |
| F26c (`train_track_block`) | Applied in v0.9: working toy train can/cannot roll past a fixed block without touching it. Targets are clear of/in the train’s path, including its body width. |
| F27d (`box_block_stack`) | Active reverse containment pair: lid lowered straight down, resting on the rim without touching blocks versus hitting blocks before reaching the rim. |

## Review guidance for remaining proposals

Try to make the intended target false while preserving every context premise.
Look for off-center placement, another allowed angle, equality, another object,
a movable obstacle, or an alternative cause of stopping. For dimension targets,
positive clearance and mere contact are different boundaries. Do not silently
exclude equality in gold evidence when the wording still permits it.

For orientation targets, every named alternative must be exhaustive under the
context and lead to distinguishable outcomes. If adequate controls do not fit
naturally within the word budget, archive the reverse item for a later design
or allow a longer setup; do not equate failure with one convenient explanation.
