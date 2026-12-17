# Multiplicative state updates: all 80 paired rows

Draft for review; plain targets and both perspectives.

## target_double__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## target_double__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## target_double__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## target_double__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## target_double__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## target_double__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 5, "final": {"A": 10, "B": 8}, "final_gap": 2, "initial": {"A": 5, "B": 8}, "initial_gap": -3, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## target_double__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## target_double__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## target_double__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## target_double__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 4, "B": 8}, "initial_gap": -4, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 3, "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 3, "B": 8}, "initial_gap": -5, "initial_relation": "fewer", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## reference_double__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## reference_double__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## reference_double__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## reference_double__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## reference_double__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## reference_double__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 9, "B": 8}, "final_gap": 1, "initial": {"A": 9, "B": 4}, "initial_gap": 5, "initial_relation": "more", "operation": "double", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 2, "transition": "preserves_order"}`

## reference_double__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## reference_double__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## reference_double__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## reference_double__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 8, "B": 8}, "final_gap": 0, "initial": {"A": 8, "B": 4}, "initial_gap": 4, "initial_relation": "more", "operation": "double", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 2, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 7, "B": 8}, "final_gap": -1, "initial": {"A": 7, "B": 4}, "initial_gap": 3, "initial_relation": "more", "operation": "double", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 2, "transition": "crosses_order"}`

## target_triple__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## target_triple__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## target_triple__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## target_triple__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## target_triple__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## target_triple__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 8, "final": {"A": 12, "B": 9}, "final_gap": 3, "initial": {"A": 4, "B": 9}, "initial_gap": -5, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## target_triple__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## target_triple__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## target_triple__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## target_triple__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 3, "B": 9}, "initial_gap": -6, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": 4, "final": {"A": 6, "B": 9}, "final_gap": -3, "initial": {"A": 2, "B": 9}, "initial_gap": -7, "initial_relation": "fewer", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## reference_triple__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## reference_triple__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## reference_triple__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## reference_triple__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## reference_triple__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## reference_triple__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 10, "B": 9}, "final_gap": 1, "initial": {"A": 10, "B": 3}, "initial_gap": 7, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "more", "scale_denominator": 1, "scale_numerator": 3, "transition": "preserves_order"}`

## reference_triple__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## reference_triple__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## reference_triple__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## reference_triple__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 9, "B": 9}, "final_gap": 0, "initial": {"A": 9, "B": 3}, "initial_gap": 6, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "equal", "scale_denominator": 1, "scale_numerator": 3, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": 6, "final": {"A": 8, "B": 9}, "final_gap": -1, "initial": {"A": 8, "B": 3}, "initial_gap": 5, "initial_relation": "more", "operation": "triple", "relation_A_to_B": "fewer", "scale_denominator": 1, "scale_numerator": 3, "transition": "crosses_order"}`

## target_halve__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## target_halve__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## target_halve__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## target_halve__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## target_halve__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## target_halve__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -7, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 14, "B": 6}, "initial_gap": 8, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## target_halve__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## target_halve__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## target_halve__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## target_halve__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 12, "B": 6}, "initial_gap": 6, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -5, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 10, "B": 6}, "initial_gap": 4, "initial_relation": "more", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_halve__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_halve__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_halve__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_halve__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_halve__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_halve__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 12}, "initial_gap": -5, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "more", "scale_denominator": 2, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_halve__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_halve__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_halve__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_halve__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 12}, "initial_gap": -6, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "equal", "scale_denominator": 2, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -6, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 12}, "initial_gap": -7, "initial_relation": "fewer", "operation": "halve", "relation_A_to_B": "fewer", "scale_denominator": 2, "scale_numerator": 1, "transition": "preserves_order"}`

## target_reduce_to_third__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## target_reduce_to_third__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## target_reduce_to_third__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## target_reduce_to_third__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## target_reduce_to_third__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## target_reduce_to_third__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -14, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 21, "B": 6}, "initial_gap": 15, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## target_reduce_to_third__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## target_reduce_to_third__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## target_reduce_to_third__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## target_reduce_to_third__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 18, "B": 6}, "initial_gap": 12, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

Gold: `{"actor": "A", "basis": "multiplicative_state_update", "external_coin_change": -10, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 15, "B": 6}, "initial_gap": 9, "initial_relation": "more", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_reduce_to_third__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_reduce_to_third__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_reduce_to_third__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_reduce_to_third__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_reduce_to_third__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_reduce_to_third__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 7, "B": 6}, "final_gap": 1, "initial": {"A": 7, "B": 18}, "initial_gap": -11, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "more", "scale_denominator": 3, "scale_numerator": 1, "transition": "crosses_order"}`

## reference_reduce_to_third__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_reduce_to_third__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_reduce_to_third__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

## reference_reduce_to_third__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 18}, "initial_gap": -12, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "equal", "scale_denominator": 3, "scale_numerator": 1, "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

Gold: `{"actor": "B", "basis": "multiplicative_state_update", "external_coin_change": -12, "final": {"A": 5, "B": 6}, "final_gap": -1, "initial": {"A": 5, "B": 18}, "initial_gap": -13, "initial_relation": "fewer", "operation": "reduce_to_third", "relation_A_to_B": "fewer", "scale_denominator": 3, "scale_numerator": 1, "transition": "preserves_order"}`

