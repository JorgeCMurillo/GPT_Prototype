# Cardinality invariance: all 48 core contexts

Draft for wording review. Four settings × four transformations × three relations = 48 contexts.
Canonical A is Alex's collection or team; B is Sam's. More/equal/fewer always compares A with B.
Count individual buttons, tiles, pebbles, or players. Rows, piles, clusters, and smaller groups are arrangements.
Each action preserves individual objects or team membership. No universal temporal cue or closure sentence is added.
Twelve shared baseline texts describe the initial counts without the transformation.
160 paired rows add one target wording family and both perspectives; see targets.md and paired_review.md.
Context-sensitivity aggregate reporting is available through ../../report.py; no model evaluation has run.

## loose_objects / rearrangement

Counted unit: **buttons**. Affected collection: **Alex**.

**more (14 words)**

Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Check: A/B = 8/6 before and after. Baseline: `loose_objects__more`.

**equal (14 words)**

Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Check: A/B = 6/6 before and after. Baseline: `loose_objects__equal`.

**fewer (14 words)**

Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Check: A/B = 6/8 before and after. Baseline: `loose_objects__fewer`.

## loose_objects / reorientation

Counted unit: **buttons**. Affected collection: **Sam**.

**more (14 words)**

Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Check: A/B = 8/6 before and after. Baseline: `loose_objects__more`.

**equal (14 words)**

Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Check: A/B = 6/6 before and after. Baseline: `loose_objects__equal`.

**fewer (14 words)**

Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Check: A/B = 6/8 before and after. Baseline: `loose_objects__fewer`.

## loose_objects / translation

Counted unit: **buttons**. Affected collection: **Alex**.

**more (14 words)**

Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Check: A/B = 8/6 before and after. Baseline: `loose_objects__more`.

**equal (14 words)**

Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Check: A/B = 6/6 before and after. Baseline: `loose_objects__equal`.

**fewer (14 words)**

Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Check: A/B = 6/8 before and after. Baseline: `loose_objects__fewer`.

## loose_objects / regrouping

Counted unit: **buttons**. Affected collection: **Sam**.

**more (14 words)**

Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Check: A/B = 8/6 before and after. Baseline: `loose_objects__more`.

**equal (14 words)**

Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Check: A/B = 6/6 before and after. Baseline: `loose_objects__equal`.

**fewer (14 words)**

Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Check: A/B = 6/8 before and after. Baseline: `loose_objects__fewer`.

## arranged_pieces / rearrangement

Counted unit: **tiles**. Affected collection: **Sam**.

**more (14 words)**

Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Check: A/B = 8/6 before and after. Baseline: `arranged_pieces__more`.

**equal (14 words)**

Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Check: A/B = 6/6 before and after. Baseline: `arranged_pieces__equal`.

**fewer (14 words)**

Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Check: A/B = 6/8 before and after. Baseline: `arranged_pieces__fewer`.

## arranged_pieces / reorientation

Counted unit: **tiles**. Affected collection: **Alex**.

**more (15 words)**

Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Check: A/B = 8/6 before and after. Baseline: `arranged_pieces__more`.

**equal (15 words)**

Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Check: A/B = 6/6 before and after. Baseline: `arranged_pieces__equal`.

**fewer (15 words)**

Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Check: A/B = 6/8 before and after. Baseline: `arranged_pieces__fewer`.

## arranged_pieces / translation

Counted unit: **tiles**. Affected collection: **Sam**.

**more (16 words)**

Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Check: A/B = 8/6 before and after. Baseline: `arranged_pieces__more`.

**equal (16 words)**

Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Check: A/B = 6/6 before and after. Baseline: `arranged_pieces__equal`.

**fewer (16 words)**

Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Check: A/B = 6/8 before and after. Baseline: `arranged_pieces__fewer`.

## arranged_pieces / regrouping

Counted unit: **tiles**. Affected collection: **Alex**.

**more (14 words)**

Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Check: A/B = 8/6 before and after. Baseline: `arranged_pieces__more`.

**equal (14 words)**

Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Check: A/B = 6/6 before and after. Baseline: `arranged_pieces__equal`.

**fewer (14 words)**

Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Check: A/B = 6/8 before and after. Baseline: `arranged_pieces__fewer`.

## natural_collections / rearrangement

Counted unit: **pebbles**. Affected collection: **Alex**.

**more (13 words)**

Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Check: A/B = 8/6 before and after. Baseline: `natural_collections__more`.

**equal (13 words)**

Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Check: A/B = 6/6 before and after. Baseline: `natural_collections__equal`.

**fewer (13 words)**

Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Check: A/B = 6/8 before and after. Baseline: `natural_collections__fewer`.

## natural_collections / reorientation

Counted unit: **pebbles**. Affected collection: **Sam**.

**more (14 words)**

Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Check: A/B = 8/6 before and after. Baseline: `natural_collections__more`.

**equal (14 words)**

Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Check: A/B = 6/6 before and after. Baseline: `natural_collections__equal`.

**fewer (14 words)**

Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Check: A/B = 6/8 before and after. Baseline: `natural_collections__fewer`.

## natural_collections / translation

Counted unit: **pebbles**. Affected collection: **Alex**.

**more (14 words)**

Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Check: A/B = 8/6 before and after. Baseline: `natural_collections__more`.

**equal (14 words)**

Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Check: A/B = 6/6 before and after. Baseline: `natural_collections__equal`.

**fewer (14 words)**

Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Check: A/B = 6/8 before and after. Baseline: `natural_collections__fewer`.

## natural_collections / regrouping

Counted unit: **pebbles**. Affected collection: **Sam**.

**more (14 words)**

Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Check: A/B = 8/6 before and after. Baseline: `natural_collections__more`.

**equal (14 words)**

Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Check: A/B = 6/6 before and after. Baseline: `natural_collections__equal`.

**fewer (14 words)**

Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Check: A/B = 6/8 before and after. Baseline: `natural_collections__fewer`.

## groups_of_people / rearrangement

Counted unit: **players**. Affected collection: **Sam**.

**more (17 words)**

Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Check: A/B = 8/6 before and after. Baseline: `groups_of_people__more`.

**equal (17 words)**

Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Check: A/B = 6/6 before and after. Baseline: `groups_of_people__equal`.

**fewer (17 words)**

Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Check: A/B = 6/8 before and after. Baseline: `groups_of_people__fewer`.

## groups_of_people / reorientation

Counted unit: **players**. Affected collection: **Alex**.

**more (16 words)**

Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Check: A/B = 8/6 before and after. Baseline: `groups_of_people__more`.

**equal (16 words)**

Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Check: A/B = 6/6 before and after. Baseline: `groups_of_people__equal`.

**fewer (16 words)**

Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Check: A/B = 6/8 before and after. Baseline: `groups_of_people__fewer`.

## groups_of_people / translation

Counted unit: **players**. Affected collection: **Sam**.

**more (15 words)**

Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Check: A/B = 8/6 before and after. Baseline: `groups_of_people__more`.

**equal (15 words)**

Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Check: A/B = 6/6 before and after. Baseline: `groups_of_people__equal`.

**fewer (15 words)**

Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Check: A/B = 6/8 before and after. Baseline: `groups_of_people__fewer`.

## groups_of_people / regrouping

Counted unit: **players**. Affected collection: **Alex**.

**more (15 words)**

Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Check: A/B = 8/6 before and after. Baseline: `groups_of_people__more`.

**equal (15 words)**

Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Check: A/B = 6/6 before and after. Baseline: `groups_of_people__equal`.

**fewer (15 words)**

Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Check: A/B = 6/8 before and after. Baseline: `groups_of_people__fewer`.

