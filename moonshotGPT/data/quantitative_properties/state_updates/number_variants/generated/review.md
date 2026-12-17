# Additive number variants: all 720 pairs

Matched comparisons; wording review pending.

## additive_numbers__amount2__offset0__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset0__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 14. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 14}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 16}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 11 coins; Sam has 16. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 11, "B": 16}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 17, "B": 12}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset8__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 16, "B": 12}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 12. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 15, "B": 12}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 17. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 17}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 19}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 19. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 14, "B": 19}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 20, "B": 15}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount2__offset11__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 19, "B": 15}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 15. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 18, "B": 15}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 8. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 5}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 5}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 5. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 5}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 9}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 9}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 9. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 9}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset0__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 14, "B": 16}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 13 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 13, "B": 16}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 16. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 12, "B": 16}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 14}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 14}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 14. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 14}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 17, "B": 16}, "final_gap": 1, "initial": {"A": 17, "B": 13}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 16, "B": 16}, "final_gap": 0, "initial": {"A": 16, "B": 13}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 13. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 15, "B": 16}, "final_gap": -1, "initial": {"A": 15, "B": 13}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 15, "B": 17}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 14, "B": 17}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 17. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 13, "B": 17}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 12 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 12, "B": 17}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 11 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 11, "B": 17}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 17. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 10, "B": 17}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 15, "B": 14}, "final_gap": 1, "initial": {"A": 18, "B": 11}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset8__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 14, "B": 14}, "final_gap": 0, "initial": {"A": 17, "B": 11}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 11. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 13, "B": 14}, "final_gap": -1, "initial": {"A": 16, "B": 11}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 17 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 17, "B": 19}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 16 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 16, "B": 19}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 19. Alex receives 3 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 15, "B": 19}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 17}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 17}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 17. Alex gives a banker 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 17}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 20 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 20, "B": 19}, "final_gap": 1, "initial": {"A": 20, "B": 16}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 19 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 19, "B": 19}, "final_gap": 0, "initial": {"A": 19, "B": 16}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 16. Sam receives 3 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_gain"}, "final": {"A": 18, "B": 19}, "final_gap": -1, "initial": {"A": 18, "B": 16}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 18 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 18, "B": 20}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 17 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 17, "B": 20}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 16 coins; Sam has 20. Sam gives a banker 3 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 3, "kind": "external_loss"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 16, "B": 20}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 15, "B": 20}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 14, "B": 20}, "initial_gap": -6, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 13 coins; Sam has 20. Sam gives Alex 3 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 13, "B": 20}, "initial_gap": -7, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 18, "B": 17}, "final_gap": 1, "initial": {"A": 21, "B": 14}, "initial_gap": 7, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## additive_numbers__amount3__offset11__target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (correct Target1):** Alex has 20 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 17, "B": 17}, "final_gap": 0, "initial": {"A": 20, "B": 14}, "initial_gap": 6, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 19 coins; Sam has 14. Alex gives Sam 3 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 3, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 16, "B": 17}, "final_gap": -1, "initial": {"A": 19, "B": 14}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

