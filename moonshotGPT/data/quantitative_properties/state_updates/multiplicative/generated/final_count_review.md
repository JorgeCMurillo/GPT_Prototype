# Matched final-count controls

80 control pairs; 160 probes; 13 distinct count-only contexts.
Each control states the update's final counts directly, with the same answer choices and gold.
Controls are separate diagnostics and do not increase the update test's score or core size.
Repeated count-only contexts are shared; control pairs retain one-to-one update links.

## multiplicative_state_updates__final_count__target_double__greater_less__both__A_B

Update pair: `target_double__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 10 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__greater_less__both__B_A

Update pair: `target_double__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 10 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_greater__more__A_B

Update pair: `target_double__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_greater__more__B_A

Update pair: `target_double__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_unequal__more__A_B

Update pair: `target_double__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_unequal__more__B_A

Update pair: `target_double__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_unequal__fewer__A_B

Update pair: `target_double__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_unequal__fewer__B_A

Update pair: `target_double__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_less__fewer__A_B

Update pair: `target_double__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_double__equal_less__fewer__B_A

Update pair: `target_double__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__greater_less__both__A_B

Update pair: `reference_double__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__greater_less__both__B_A

Update pair: `reference_double__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_greater__more__A_B

Update pair: `reference_double__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_greater__more__B_A

Update pair: `reference_double__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_unequal__more__A_B

Update pair: `reference_double__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_unequal__more__B_A

Update pair: `reference_double__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_unequal__fewer__A_B

Update pair: `reference_double__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_unequal__fewer__B_A

Update pair: `reference_double__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_less__fewer__A_B

Update pair: `reference_double__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__reference_double__equal_less__fewer__B_A

Update pair: `reference_double__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 4. A bank doubles Sam's coin count. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## multiplicative_state_updates__final_count__target_triple__greater_less__both__A_B

Update pair: `target_triple__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 12 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__greater_less__both__B_A

Update pair: `target_triple__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 12 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_greater__more__A_B

Update pair: `target_triple__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 12 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_greater__more__B_A

Update pair: `target_triple__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 12 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_unequal__more__A_B

Update pair: `target_triple__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 12 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_unequal__more__B_A

Update pair: `target_triple__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 4 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 12 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_unequal__fewer__A_B

Update pair: `target_triple__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_unequal__fewer__B_A

Update pair: `target_triple__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_less__fewer__A_B

Update pair: `target_triple__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_triple__equal_less__fewer__B_A

Update pair: `target_triple__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 3 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 2 coins; Sam has 9. A bank triples Alex's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 6 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__greater_less__both__A_B

Update pair: `reference_triple__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 10 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__greater_less__both__B_A

Update pair: `reference_triple__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 10 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_greater__more__A_B

Update pair: `reference_triple__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_greater__more__B_A

Update pair: `reference_triple__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_unequal__more__A_B

Update pair: `reference_triple__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_unequal__more__B_A

Update pair: `reference_triple__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 10 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 10 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_unequal__fewer__A_B

Update pair: `reference_triple__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_unequal__fewer__B_A

Update pair: `reference_triple__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_less__fewer__A_B

Update pair: `reference_triple__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__reference_triple__equal_less__fewer__B_A

Update pair: `reference_triple__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 9.

**Update C2:** Alex has 8 coins; Sam has 3. A bank triples Sam's coin count. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 8 coins; Sam has 9.

## multiplicative_state_updates__final_count__target_halve__greater_less__both__A_B

Update pair: `target_halve__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__greater_less__both__B_A

Update pair: `target_halve__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_greater__more__A_B

Update pair: `target_halve__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_greater__more__B_A

Update pair: `target_halve__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_unequal__more__A_B

Update pair: `target_halve__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_unequal__more__B_A

Update pair: `target_halve__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 14 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_unequal__fewer__A_B

Update pair: `target_halve__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_unequal__fewer__B_A

Update pair: `target_halve__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_less__fewer__A_B

Update pair: `target_halve__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_halve__equal_less__fewer__B_A

Update pair: `target_halve__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 12 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 10 coins; Sam has 6. A bank takes half of Alex's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__greater_less__both__A_B

Update pair: `reference_halve__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__greater_less__both__B_A

Update pair: `reference_halve__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_greater__more__A_B

Update pair: `reference_halve__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_greater__more__B_A

Update pair: `reference_halve__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_unequal__more__A_B

Update pair: `reference_halve__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_unequal__more__B_A

Update pair: `reference_halve__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_unequal__fewer__A_B

Update pair: `reference_halve__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_unequal__fewer__B_A

Update pair: `reference_halve__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_less__fewer__A_B

Update pair: `reference_halve__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_halve__equal_less__fewer__B_A

Update pair: `reference_halve__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 12. A bank takes half of Sam's coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__greater_less__both__A_B

Update pair: `target_reduce_to_third__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__greater_less__both__B_A

Update pair: `target_reduce_to_third__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_greater__more__A_B

Update pair: `target_reduce_to_third__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_greater__more__B_A

Update pair: `target_reduce_to_third__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_unequal__more__A_B

Update pair: `target_reduce_to_third__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_unequal__more__B_A

Update pair: `target_reduce_to_third__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 21 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_unequal__fewer__A_B

Update pair: `target_reduce_to_third__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_unequal__fewer__B_A

Update pair: `target_reduce_to_third__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_less__fewer__A_B

Update pair: `target_reduce_to_third__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__target_reduce_to_third__equal_less__fewer__B_A

Update pair: `target_reduce_to_third__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 18 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 15 coins; Sam has 6. A bank takes two thirds of Alex's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__greater_less__both__A_B

Update pair: `reference_reduce_to_third__greater_less__both__A_B`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__greater_less__both__B_A

Update pair: `reference_reduce_to_third__greater_less__both__B_A`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_greater__more__A_B

Update pair: `reference_reduce_to_third__equal_greater__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_greater__more__B_A

Update pair: `reference_reduce_to_third__equal_greater__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_unequal__more__A_B

Update pair: `reference_reduce_to_third__equal_unequal__more__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_unequal__more__B_A

Update pair: `reference_reduce_to_third__equal_unequal__more__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_unequal__fewer__A_B

Update pair: `reference_reduce_to_third__equal_unequal__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_unequal__fewer__B_A

Update pair: `reference_reduce_to_third__equal_unequal__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_less__fewer__A_B

Update pair: `reference_reduce_to_third__equal_less__fewer__A_B`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## multiplicative_state_updates__final_count__reference_reduce_to_third__equal_less__fewer__B_A

Update pair: `reference_reduce_to_third__equal_less__fewer__B_A`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 18. A bank takes two thirds of Sam's coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

