# Arithmetic boundary properties: all 124 paired rows

Draft awaiting wording review.

## arithmetic__add_zero__A__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__A__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__add_zero__B__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam receives zero coins from a bank. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "add", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "add_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. Alex gives a banker zero coins. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__subtract_zero__B__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. Sam gives a banker zero coins. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "subtract", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "subtract_zero", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank multiplies Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_one__B__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "multiply_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 8, "B": 6}, "final_gap": 2, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 4 coins; Sam has 6. A bank divides Alex's coin count by one. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 4, "B": 6}, "final_gap": -2, "initial": {"A": 4, "B": 6}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 4. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 4}, "final_gap": 2, "initial": {"A": 6, "B": 4}, "initial_gap": 2, "initial_relation": "more", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_one__B__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 6. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 6}, "final_gap": 0, "initial": {"A": 6, "B": 6}, "initial_gap": 0, "initial_relation": "equal", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank divides Sam's coin count by one. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 8}, "final_gap": -2, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 1, "operation": "divide_one", "property_id": "identity", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__multiply_zero__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 0. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 8, "B": 0}, "initial_gap": 8, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__multiply_zero__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 0. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 8, "B": 0}, "initial_gap": 8, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__multiply_zero__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 8 coins; Sam has 0. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 8, "B": 0}, "initial_gap": 8, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__multiply_zero__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 8 coins; Sam has 0. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 8, "B": 0}, "initial_gap": 8, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 8 coins; Sam has 6. A bank multiplies Alex's coin count by zero. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 8, "B": 6}, "initial_gap": 2, "initial_relation": "more", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__multiply_zero__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 8}, "initial_gap": -8, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__multiply_zero__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 8}, "initial_gap": -8, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__multiply_zero__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 8}, "initial_gap": -8, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__multiply_zero__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 8}, "initial_gap": -8, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 8. A bank multiplies Sam's coin count by zero. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 8}, "initial_gap": -2, "initial_relation": "fewer", "operand": 0, "operation": "multiply_zero", "property_id": "multiply_zero", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__zero_multiply_two__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank multiplies Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_multiply_two__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank multiplies Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "multiply", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_multiply_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Alex's coin count by two. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 6}, "final_gap": -6, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__zero_divide_two__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 0 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 0}, "final_gap": 0, "initial": {"A": 0, "B": 0}, "initial_gap": 0, "initial_relation": "equal", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "equal", "transition": "preserves_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Sam's coin count by two. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": true, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 6, "B": 0}, "final_gap": 6, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 2, "operation": "zero_divide_two", "property_id": "zero_input", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_self__A__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__A__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__A__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_self__A__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_self__A__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_self__A__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 0. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 0}, "final_gap": 1, "initial": {"A": 6, "B": 0}, "initial_gap": 6, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "preserves_order"}`

## arithmetic__divide_self__A__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__A__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__A__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__A__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 6 coins; Sam has 1. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 6, "B": 1}, "initial_gap": 5, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 6 coins; Sam has 2. A bank divides Alex's coin count by six. No other changes occur.

Gold: `{"actor": "A", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 2}, "final_gap": -1, "initial": {"A": 6, "B": 2}, "initial_gap": 4, "initial_relation": "more", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "crosses_order"}`

## arithmetic__divide_self__B__greater_less__both__A_B

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_self__B__greater_less__both__B_A

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_self__B__equal_greater__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__divide_self__B__equal_greater__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__divide_self__B__equal_unequal__more__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__divide_self__B__equal_unequal__more__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 2 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 2, "B": 1}, "final_gap": 1, "initial": {"A": 2, "B": 6}, "initial_gap": -4, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "more", "transition": "crosses_order"}`

## arithmetic__divide_self__B__equal_unequal__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_self__B__equal_unequal__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_self__B__equal_less__fewer__A_B

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

## arithmetic__divide_self__B__equal_less__fewer__B_A

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**C1 (correct Target1):** Alex has 1 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 1, "B": 1}, "final_gap": 0, "initial": {"A": 1, "B": 6}, "initial_gap": -5, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "equal", "transition": "reaches_equality"}`

**C2 (correct Target2):** Alex has 0 coins; Sam has 6. A bank divides Sam's coin count by six. No other changes occur.

Gold: `{"actor": "B", "actor_count_preserved": false, "arithmetic_kind": "divide", "basis": "exact_arithmetic_property", "final": {"A": 0, "B": 1}, "final_gap": -1, "initial": {"A": 0, "B": 6}, "initial_gap": -6, "initial_relation": "fewer", "operand": 6, "operation": "divide_self", "property_id": "self_division", "relation_A_to_B": "fewer", "transition": "preserves_order"}`

