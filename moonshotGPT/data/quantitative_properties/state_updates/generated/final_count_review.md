# Matched final-count controls

120 control pairs; 240 probes; 6 distinct count-only contexts.
Each control states the update's final counts directly, with the same answer choices and gold.
Controls are separate diagnostics and do not increase the update test's score or core size.
Repeated count-only contexts are shared; control pairs retain one-to-one update links.

## numeric_state_updates__final_count__target_gain__greater_less__both__A_B__plain

Update pair: `target_gain__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__greater_less__both__A_B__explicit_number

Update pair: `target_gain__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__greater_less__both__B_A__plain

Update pair: `target_gain__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__greater_less__both__B_A__explicit_number

Update pair: `target_gain__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_greater__more__A_B__plain

Update pair: `target_gain__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_greater__more__A_B__explicit_number

Update pair: `target_gain__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_greater__more__B_A__plain

Update pair: `target_gain__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_greater__more__B_A__explicit_number

Update pair: `target_gain__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__more__A_B__plain

Update pair: `target_gain__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__more__A_B__explicit_number

Update pair: `target_gain__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__more__B_A__plain

Update pair: `target_gain__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__more__B_A__explicit_number

Update pair: `target_gain__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__fewer__A_B__plain

Update pair: `target_gain__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__fewer__A_B__explicit_number

Update pair: `target_gain__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__fewer__B_A__plain

Update pair: `target_gain__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_unequal__fewer__B_A__explicit_number

Update pair: `target_gain__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_less__fewer__A_B__plain

Update pair: `target_gain__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_less__fewer__A_B__explicit_number

Update pair: `target_gain__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_less__fewer__B_A__plain

Update pair: `target_gain__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_gain__equal_less__fewer__B_A__explicit_number

Update pair: `target_gain__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__target_loss__greater_less__both__A_B__plain

Update pair: `target_loss__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__greater_less__both__A_B__explicit_number

Update pair: `target_loss__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__greater_less__both__B_A__plain

Update pair: `target_loss__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__greater_less__both__B_A__explicit_number

Update pair: `target_loss__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_greater__more__A_B__plain

Update pair: `target_loss__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_greater__more__A_B__explicit_number

Update pair: `target_loss__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_greater__more__B_A__plain

Update pair: `target_loss__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_greater__more__B_A__explicit_number

Update pair: `target_loss__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__more__A_B__plain

Update pair: `target_loss__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__more__A_B__explicit_number

Update pair: `target_loss__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__more__B_A__plain

Update pair: `target_loss__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__more__B_A__explicit_number

Update pair: `target_loss__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__fewer__A_B__plain

Update pair: `target_loss__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__fewer__A_B__explicit_number

Update pair: `target_loss__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__fewer__B_A__plain

Update pair: `target_loss__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_unequal__fewer__B_A__explicit_number

Update pair: `target_loss__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_less__fewer__A_B__plain

Update pair: `target_loss__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_less__fewer__A_B__explicit_number

Update pair: `target_loss__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_less__fewer__B_A__plain

Update pair: `target_loss__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_loss__equal_less__fewer__B_A__explicit_number

Update pair: `target_loss__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_gain__greater_less__both__A_B__plain

Update pair: `reference_gain__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__greater_less__both__A_B__explicit_number

Update pair: `reference_gain__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__greater_less__both__B_A__plain

Update pair: `reference_gain__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__greater_less__both__B_A__explicit_number

Update pair: `reference_gain__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 9 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_greater__more__A_B__plain

Update pair: `reference_gain__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_greater__more__A_B__explicit_number

Update pair: `reference_gain__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_greater__more__B_A__plain

Update pair: `reference_gain__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_greater__more__B_A__explicit_number

Update pair: `reference_gain__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__more__A_B__plain

Update pair: `reference_gain__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__more__A_B__explicit_number

Update pair: `reference_gain__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__more__B_A__plain

Update pair: `reference_gain__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__more__B_A__explicit_number

Update pair: `reference_gain__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 9 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__fewer__A_B__plain

Update pair: `reference_gain__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__fewer__A_B__explicit_number

Update pair: `reference_gain__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__fewer__B_A__plain

Update pair: `reference_gain__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_unequal__fewer__B_A__explicit_number

Update pair: `reference_gain__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_less__fewer__A_B__plain

Update pair: `reference_gain__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_less__fewer__A_B__explicit_number

Update pair: `reference_gain__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_less__fewer__B_A__plain

Update pair: `reference_gain__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_gain__equal_less__fewer__B_A__explicit_number

Update pair: `reference_gain__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 8 coins; Sam has 8.

**Update C2:** Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 8.

## numeric_state_updates__final_count__reference_loss__greater_less__both__A_B__plain

Update pair: `reference_loss__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__greater_less__both__A_B__explicit_number

Update pair: `reference_loss__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__greater_less__both__B_A__plain

Update pair: `reference_loss__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__greater_less__both__B_A__explicit_number

Update pair: `reference_loss__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_greater__more__A_B__plain

Update pair: `reference_loss__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_greater__more__A_B__explicit_number

Update pair: `reference_loss__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_greater__more__B_A__plain

Update pair: `reference_loss__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_greater__more__B_A__explicit_number

Update pair: `reference_loss__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__more__A_B__plain

Update pair: `reference_loss__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__more__A_B__explicit_number

Update pair: `reference_loss__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__more__B_A__plain

Update pair: `reference_loss__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__more__B_A__explicit_number

Update pair: `reference_loss__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__fewer__A_B__plain

Update pair: `reference_loss__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__fewer__A_B__explicit_number

Update pair: `reference_loss__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__fewer__B_A__plain

Update pair: `reference_loss__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_unequal__fewer__B_A__explicit_number

Update pair: `reference_loss__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_less__fewer__A_B__plain

Update pair: `reference_loss__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_less__fewer__A_B__explicit_number

Update pair: `reference_loss__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_less__fewer__B_A__plain

Update pair: `reference_loss__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_loss__equal_less__fewer__B_A__explicit_number

Update pair: `reference_loss__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__greater_less__both__A_B__plain

Update pair: `reference_to_target__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__greater_less__both__A_B__explicit_number

Update pair: `reference_to_target__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__greater_less__both__B_A__plain

Update pair: `reference_to_target__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__greater_less__both__B_A__explicit_number

Update pair: `reference_to_target__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_greater__more__A_B__plain

Update pair: `reference_to_target__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_greater__more__A_B__explicit_number

Update pair: `reference_to_target__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_greater__more__B_A__plain

Update pair: `reference_to_target__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_greater__more__B_A__explicit_number

Update pair: `reference_to_target__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__more__A_B__plain

Update pair: `reference_to_target__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__more__A_B__explicit_number

Update pair: `reference_to_target__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__more__B_A__plain

Update pair: `reference_to_target__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__more__B_A__explicit_number

Update pair: `reference_to_target__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__fewer__A_B__plain

Update pair: `reference_to_target__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__fewer__A_B__explicit_number

Update pair: `reference_to_target__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__fewer__B_A__plain

Update pair: `reference_to_target__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_unequal__fewer__B_A__explicit_number

Update pair: `reference_to_target__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_less__fewer__A_B__plain

Update pair: `reference_to_target__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_less__fewer__A_B__explicit_number

Update pair: `reference_to_target__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_less__fewer__B_A__plain

Update pair: `reference_to_target__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__reference_to_target__equal_less__fewer__B_A__explicit_number

Update pair: `reference_to_target__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__greater_less__both__A_B__plain

Update pair: `target_to_reference__greater_less__both__A_B__plain`

**T1:** Alex has more coins than Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__greater_less__both__A_B__explicit_number

Update pair: `target_to_reference__greater_less__both__A_B__explicit_number`

**T1:** Alex has a greater number of coins than Sam.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__greater_less__both__B_A__plain

Update pair: `target_to_reference__greater_less__both__B_A__plain`

**T1:** Sam has fewer coins than Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__greater_less__both__B_A__explicit_number

Update pair: `target_to_reference__greater_less__both__B_A__explicit_number`

**T1:** Sam has a smaller number of coins than Alex.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 7 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_greater__more__A_B__plain

Update pair: `target_to_reference__equal_greater__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has more coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_greater__more__A_B__explicit_number

Update pair: `target_to_reference__equal_greater__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a greater number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_greater__more__B_A__plain

Update pair: `target_to_reference__equal_greater__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has fewer coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_greater__more__B_A__explicit_number

Update pair: `target_to_reference__equal_greater__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a smaller number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__more__A_B__plain

Update pair: `target_to_reference__equal_unequal__more__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__more__A_B__explicit_number

Update pair: `target_to_reference__equal_unequal__more__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__more__B_A__plain

Update pair: `target_to_reference__equal_unequal__more__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__more__B_A__explicit_number

Update pair: `target_to_reference__equal_unequal__more__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 7 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__fewer__A_B__plain

Update pair: `target_to_reference__equal_unequal__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has a different number of coins from Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__fewer__A_B__explicit_number

Update pair: `target_to_reference__equal_unequal__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex and Sam have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__fewer__B_A__plain

Update pair: `target_to_reference__equal_unequal__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has a different number of coins from Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_unequal__fewer__B_A__explicit_number

Update pair: `target_to_reference__equal_unequal__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam and Alex have unequal numbers of coins.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_less__fewer__A_B__plain

Update pair: `target_to_reference__equal_less__fewer__A_B__plain`

**T1:** Alex has the same number of coins as Sam.

**T2:** Alex has fewer coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_less__fewer__A_B__explicit_number

Update pair: `target_to_reference__equal_less__fewer__A_B__explicit_number`

**T1:** Alex and Sam have equal numbers of coins.

**T2:** Alex has a smaller number of coins than Sam.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_less__fewer__B_A__plain

Update pair: `target_to_reference__equal_less__fewer__B_A__plain`

**T1:** Sam has the same number of coins as Alex.

**T2:** Sam has more coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

## numeric_state_updates__final_count__target_to_reference__equal_less__fewer__B_A__explicit_number

Update pair: `target_to_reference__equal_less__fewer__B_A__explicit_number`

**T1:** Sam and Alex have equal numbers of coins.

**T2:** Sam has a greater number of coins than Alex.

**Update C1:** Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C1 (correct Target1):** Alex has 6 coins; Sam has 6.

**Update C2:** Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

**Final-count C2 (correct Target2):** Alex has 5 coins; Sam has 6.

