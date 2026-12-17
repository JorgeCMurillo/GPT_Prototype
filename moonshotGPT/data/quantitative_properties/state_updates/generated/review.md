# Numeric state updates: all 120 paired rows

Draft awaiting language review; no model evaluation has run.

## target_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (18 words; Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (18 words; Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (18 words; Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (18 words; Target1):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## target_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (18 words; Target1):** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"actor": "A", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (18 words; Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (18 words; Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (18 words; Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (18 words; Target1):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 6}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## reference_gain__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_gain__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (18 words; Target1):** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (18 words; Target2):** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_gain"}, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 6}, "initial_gap": 1, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## reference_loss__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (17 words; Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (17 words; Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (17 words; Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (17 words; Target1):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 8}, "initial_gap": -1, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_loss__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_loss__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (17 words; Target1):** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (17 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Gold: `{"basis": "exact_state_update", "event": {"actor": "B", "amount": 2, "kind": "external_loss"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (15 words; Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (15 words; Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (15 words; Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (15 words; Target1):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "relation_A_to_B": "more", "transition": "crosses_order"}`

## reference_to_target__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## reference_to_target__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (15 words; Target1):** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (15 words; Target2):** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "B", "kind": "transfer", "receiver": "A"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## target_to_reference__greater_less__both__A_B__plain

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__greater_less__both__A_B__explicit_number

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__greater_less__both__B_A__plain

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__greater_less__both__B_A__explicit_number

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**C1 (16 words; Target1):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_greater__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_greater__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_greater__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_greater__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_unequal__more__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_unequal__more__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_unequal__more__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_unequal__more__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "relation_A_to_B": "more", "transition": "preserves_order"}`

## target_to_reference__equal_unequal__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_unequal__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_unequal__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_unequal__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_less__fewer__A_B__plain

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_less__fewer__A_B__explicit_number

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_less__fewer__B_A__plain

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## target_to_reference__equal_less__fewer__B_A__explicit_number

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**C1 (16 words; Target1):** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (16 words; Target2):** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Gold: `{"basis": "exact_state_update", "event": {"amount": 2, "giver": "A", "kind": "transfer", "receiver": "B"}, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

