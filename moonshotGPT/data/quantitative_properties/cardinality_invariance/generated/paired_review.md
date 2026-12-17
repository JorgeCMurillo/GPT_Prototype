# Cardinality invariance: all 160 paired rows

48 underlying contexts are reused across five comparisons and two target perspectives. No extra synonymous target template is crossed.

## loose_objects__rearrangement__greater_less__both__A_B

**Target1:** Alex has more buttons than Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__greater_less__both__B_A

**Target1:** Sam has fewer buttons than Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_greater__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has more buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_greater__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has fewer buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_unequal__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_unequal__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_less__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__rearrangement__equal_less__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## loose_objects__reorientation__greater_less__both__A_B

**Target1:** Alex has more buttons than Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__greater_less__both__B_A

**Target1:** Sam has fewer buttons than Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_greater__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has more buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_greater__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has fewer buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_unequal__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_unequal__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_less__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__reorientation__equal_less__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam turns each of their buttons over.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## loose_objects__translation__greater_less__both__A_B

**Target1:** Alex has more buttons than Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__greater_less__both__B_A

**Target1:** Sam has fewer buttons than Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_greater__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has more buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_greater__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has fewer buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_unequal__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_unequal__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_less__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__translation__equal_less__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Alex moves their buttons to another table.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## loose_objects__regrouping__greater_less__both__A_B

**Target1:** Alex has more buttons than Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__greater_less__both__B_A

**Target1:** Sam has fewer buttons than Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_greater__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has more buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_greater__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has fewer buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_unequal__more__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_unequal__more__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 8 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has a different number of buttons from Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has a different number of buttons from Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_less__fewer__A_B

**Target1:** Alex has the same number of buttons as Sam.

**Target2:** Alex has fewer buttons than Sam.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## loose_objects__regrouping__equal_less__fewer__B_A

**Target1:** Sam has the same number of buttons as Alex.

**Target2:** Sam has more buttons than Alex.

**Context1 (correct Target1):** Alex has 6 buttons; Sam has 6. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 buttons; Sam has 8. Sam separates their buttons into small piles.

Baseline: Alex has 6 buttons; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__rearrangement__greater_less__both__A_B

**Target1:** Alex has more tiles than Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__greater_less__both__B_A

**Target1:** Sam has fewer tiles than Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_greater__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has more tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_greater__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has fewer tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_unequal__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_unequal__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_less__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__rearrangement__equal_less__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam rearranges their tiles into a circle.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## arranged_pieces__reorientation__greater_less__both__A_B

**Target1:** Alex has more tiles than Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__greater_less__both__B_A

**Target1:** Sam has fewer tiles than Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_greater__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has more tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_greater__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has fewer tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_unequal__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_unequal__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_less__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__reorientation__equal_less__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex rotates their tile arrangement a quarter turn.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## arranged_pieces__translation__greater_less__both__A_B

**Target1:** Alex has more tiles than Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__greater_less__both__B_A

**Target1:** Sam has fewer tiles than Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_greater__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has more tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_greater__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has fewer tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_unequal__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_unequal__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_less__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__translation__equal_less__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Sam slides their whole tile arrangement across the board.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## arranged_pieces__regrouping__greater_less__both__A_B

**Target1:** Alex has more tiles than Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__greater_less__both__B_A

**Target1:** Sam has fewer tiles than Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_greater__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has more tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_greater__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has fewer tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_unequal__more__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_unequal__more__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 8 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has a different number of tiles from Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has a different number of tiles from Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_less__fewer__A_B

**Target1:** Alex has the same number of tiles as Sam.

**Target2:** Alex has fewer tiles than Sam.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## arranged_pieces__regrouping__equal_less__fewer__B_A

**Target1:** Sam has the same number of tiles as Alex.

**Target2:** Sam has more tiles than Alex.

**Context1 (correct Target1):** Alex has 6 tiles; Sam has 6. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 tiles; Sam has 8. Alex divides their tiles among several rows.

Baseline: Alex has 6 tiles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__rearrangement__greater_less__both__A_B

**Target1:** Alex has more pebbles than Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__greater_less__both__B_A

**Target1:** Sam has fewer pebbles than Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_greater__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has more pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_greater__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has fewer pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_unequal__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_unequal__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_less__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__rearrangement__equal_less__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex lines up their scattered pebbles.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## natural_collections__reorientation__greater_less__both__A_B

**Target1:** Alex has more pebbles than Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__greater_less__both__B_A

**Target1:** Sam has fewer pebbles than Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_greater__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has more pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_greater__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has fewer pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_unequal__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_unequal__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_less__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__reorientation__equal_less__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam turns each of their pebbles over.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## natural_collections__translation__greater_less__both__A_B

**Target1:** Alex has more pebbles than Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__greater_less__both__B_A

**Target1:** Sam has fewer pebbles than Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_greater__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has more pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_greater__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has fewer pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_unequal__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_unequal__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_less__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__translation__equal_less__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Alex carries their pebbles to another spot.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## natural_collections__regrouping__greater_less__both__A_B

**Target1:** Alex has more pebbles than Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__greater_less__both__B_A

**Target1:** Sam has fewer pebbles than Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_greater__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has more pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_greater__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has fewer pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_unequal__more__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_unequal__more__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 8 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 8 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_unequal__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has a different number of pebbles from Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_unequal__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has a different number of pebbles from Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_less__fewer__A_B

**Target1:** Alex has the same number of pebbles as Sam.

**Target2:** Alex has fewer pebbles than Sam.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## natural_collections__regrouping__equal_less__fewer__B_A

**Target1:** Sam has the same number of pebbles as Alex.

**Target2:** Sam has more pebbles than Alex.

**Context1 (correct Target1):** Alex has 6 pebbles; Sam has 6. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex has 6 pebbles; Sam has 8. Sam gathers their pebbles into several clusters.

Baseline: Alex has 6 pebbles; Sam has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__rearrangement__greater_less__both__A_B

**Target1:** Alex's team has more players than Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__greater_less__both__B_A

**Target1:** Sam's team has fewer players than Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_greater__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has more players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_greater__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has fewer players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_unequal__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_unequal__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_unequal__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_unequal__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_less__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__rearrangement__equal_less__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's players change from a line to a circle.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "rearrangement"}}`

## groups_of_people__reorientation__greater_less__both__A_B

**Target1:** Alex's team has more players than Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__greater_less__both__B_A

**Target1:** Sam's team has fewer players than Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_greater__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has more players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_greater__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has fewer players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_unequal__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_unequal__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_unequal__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_unequal__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_less__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__reorientation__equal_less__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players turn to face the opposite direction.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "reorientation"}}`

## groups_of_people__translation__greater_less__both__A_B

**Target1:** Alex's team has more players than Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__greater_less__both__B_A

**Target1:** Sam's team has fewer players than Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_greater__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has more players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_greater__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has fewer players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_unequal__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_unequal__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_unequal__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_unequal__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_less__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__translation__equal_less__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Sam's team walks together to another field.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "B", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "translation"}}`

## groups_of_people__regrouping__greater_less__both__A_B

**Target1:** Alex's team has more players than Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__greater_less__both__B_A

**Target1:** Sam's team has fewer players than Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_greater__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has more players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_greater__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has fewer players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_unequal__more__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_unequal__more__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 8 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 8 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 8, "B": 6}, "initial": {"A": 8, "B": 6}, "initial_relation": "more", "relation_A_to_B": "more", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_unequal__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has a different number of players from Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_unequal__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has a different number of players from Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_less__fewer__A_B

**Target1:** Alex's team has the same number of players as Sam's team.

**Target2:** Alex's team has fewer players than Sam's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

## groups_of_people__regrouping__equal_less__fewer__B_A

**Target1:** Sam's team has the same number of players as Alex's team.

**Target2:** Sam's team has more players than Alex's team.

**Context1 (correct Target1):** Alex's team has 6 players; Sam's has 6. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 6.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 6}, "initial": {"A": 6, "B": 6}, "initial_relation": "equal", "relation_A_to_B": "equal", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

**Context2 (correct Target2):** Alex's team has 6 players; Sam's has 8. Alex's players split into several smaller groups.

Baseline: Alex's team has 6 players; Sam's has 8.

Gold: `{"basis": "cardinality_invariance", "final": {"A": 6, "B": 8}, "initial": {"A": 6, "B": 8}, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transformation": {"affected_collection": "A", "membership_preserved": true, "objects_added": 0, "objects_merged": 0, "objects_removed": 0, "objects_split": 0, "transformation_type": "regrouping"}}`

