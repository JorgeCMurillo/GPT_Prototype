# Assumption wording: accepted pairs and remaining proposals

These notes cover the wording shared by v0.14 and v0.15. Accepted coin/slot (F09a), door/box (F22a),
and bookshelf (F08c) revisions are active. V0.7 also applies F09b/c slot bounds,
F14c/d outside diameters, F04c passage possibility, F13d/F17d fit diagnoses, and
otherwise-clear settings for related obstruction variants. V0.8 adds the two containment scenarios, and v0.9 applies the accepted log and
train reverse pairs. V0.10 adds matched sleeve/pipe context and target wording
variants F14e/F14f while retaining F14a. V0.14 adds numeric face-on rectangular
clearance controls F08d–f/F10d–f with explicit width, height, and fixed orientation.
The bottle/shelf example below remains a proposal; historical review guidance is not a claim
that all proposed changes have been applied.

Put decisive assumptions into the actual model-visible context or target. A review note or gold-evidence field cannot supply a premise the model never sees. Keep added setup identical across both contexts wherever possible; vary only the tested relation, orientation, or obstacle placement.

## Accepted pairs and a candidate revision

### Coin and slot — applied to F09a

Context words: 18/18; target words: 9/9.

**Context1:** Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically edge-first.

**Context2:** Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically face-first.

**Target1:** Keeping this orientation, the coin can slide straight through.

**Target2:** Keeping this orientation, the coin cannot slide straight through.

### Bottle and shelf — proposal

Context words: 20/20; target words: 10/10.

**Context1:** The shelf is deep and wide. Clearance exceeds the bottle's diameter but is below its height. Sam holds it sideways.

**Context2:** The shelf is deep and wide. Clearance exceeds the bottle's diameter but is below its height. Sam holds it upright.

**Target1:** Keeping this orientation, the bottle can slide onto the shelf.

**Target2:** Keeping this orientation, the bottle cannot slide onto the shelf.

### Door and box — applied to F22a

Context words: 17/17; target words: 7/7.

**Context1:** The door works normally. A fixed box sits outside the door's swing path; everything else is clear.

**Context2:** The door works normally. A fixed box sits inside the door's swing path; everything else is clear.

**Target1:** The door can open all the way.

**Target2:** The door cannot open all the way.

The coin setup supplies slot height and both width bounds; vertical alignment
removes a roll-angle ambiguity. The bottle setup supplies the shelf dimensions
that are not varied. Both target pairs require maintaining the stated
orientation, so an alternative rotation cannot rescue the blocked case.
For the bottle, “deep and wide” still relies on an ordinary contextual reading
of ample space; use explicit shelf depth and width relative to bottle length
if reviewers disagree. Do not force an unnatural sentence merely to meet a cap.

The door setup states normal operation and clear space apart from the named
fixed box. Only outside/inside changes, retaining an antonym position contrast.
“Swing path” refers to the space occupied during the door's opening motion.

## Assumptions to cover across the remaining scenarios

| Scenario | Model-visible premise needed |
| --- | --- |
| Pole/doorway | Pole cross-section clears the doorway; length exceeds doorway width; hold it horizontal and keep the tested orientation during straight passage. |
| Bookshelf/doorway | Width and thickness clear; height exceeds doorway height; define “flat” as lying on its back, and hold the orientation fixed. |
| Coin/slot | Slot height exceeds diameter; thickness < slot width < diameter; coin aligned vertically; no rotation during passage. |
| Tabletop/hallway | Thickness clears hallway width and panel width clears ceiling height; fixed heading and tilt during passage. |
| Book/shelf | Book thickness < shelf clearance < book height; shelf width and depth suffice; fixed orientation. |
| Bottle/shelf | Bottle diameter < shelf clearance < bottle height; shelf width and depth suffice; fixed orientation. |
| Opening door/box | Door functions normally; box fixed and intersects the door's swept volume in the blocked case; remaining swept volume clear. |
| Closing door/block | Block intersects the closing door's swept volume, rather than merely lying somewhere inside the doorway; everything else clear. |
| Driveway/van | Van fixed; car otherwise able to drive; van spans the available exit in the blocked case; no other obstruction. |
| Bike path/log | Log fixed and too high to roll over; straight travel constrained to the path; no other obstruction. |
| Train/block | Working train on fixed rails; block cannot move and intersects the train's clearance envelope; track otherwise clear. |

For absence contrasts, quantify over the relevant path: “the remaining path is
clear” supplies more information than merely “no log is present.” Both contexts
should share normal functioning and the same constraints on detours. Prefer
positive placement contrasts if a presence/absence pair becomes mostly an
exercise in negation.

## Inner dimensions — applied in v0.5

F13a/b/d now explicitly compare the ring's opening with the finger, F14a compares
the sleeve's opening with the pipe, and F17a/b compare the cap's opening with the
bottle neck. Existing opening-based variants are retained. This prevents a
large external diameter from being mistaken for a large usable opening.
F16's lid/pot comparison already uses the pot opening and the lid's exterior;
that is the relevant distinction for covering rather than sliding over.

These wording changes do not establish that every reverse inference is valid.
V0.7 additionally uses loose-enough/too-tight fit diagnoses in F13d/F17d and
includes equality in the negative targets. Human wording review remains pending.

## Reverse inference needs an additional restriction

[The reverse-inference audit](reverse_inference_revision_proposals.md) reviews all 16 active reverse pairs and supplies three concrete candidate revisions.

Successful passage does not identify one exact orientation: an object may pass
at intermediate angles. If the targets name exact orientations, explicitly limit
the setup to those alternatives (for example, flat or upright only). Otherwise
ask about the necessary dimension or clearance relation instead.

A failed attempt needs its cause localized. “Hits the gatepost” does not imply
insufficient width unless the car is centered and aligned; a marble resting on
a bar does not imply the gaps are too narrow unless it was released over a gap.
Do not infer a cause merely from failure. Remove or redesign a reverse item if
its necessary controls cannot be stated clearly within the context budget.

## Review before applying these drafts

Ask independent readers to choose supported, contradicted, or insufficient
information for each target using only its context. For each candidate, try a
counterexample based on another dimension, an allowed rotation, a movable
obstacle, or an alternative failure cause. Revise whenever an ordinary
counterexample changes the intended answer. Automated word-count and gold-rule
checks establish structural consistency, not natural-language entailment.
