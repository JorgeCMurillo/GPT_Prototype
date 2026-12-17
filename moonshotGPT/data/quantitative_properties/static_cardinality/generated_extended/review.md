# Static cardinality v2: complete review

992 pairs; 1984 context records; 172 distinct contexts.
All gold labels are programmatically checked; natural-language entailment still requires review.

## coins_small_gap__digits__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 6 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 11 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 9 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 15 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 13 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has six coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has eight coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has six coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has eleven coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has nine coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 9}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has fifteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Alex has more coins than Sam. (`gt`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a greater number of coins than Sam. (`gt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex and Sam have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex has the same number of coins as Sam. (`eq`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Alex and Sam have equal numbers of coins. (`eq`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Alex has a greater number of coins than Sam. (`gt`)

**T2:** Alex has a smaller number of coins than Sam. (`lt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Sam has more coins than Alex. (`gt`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has thirteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 13}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam and Alex have unequal numbers of coins. (`ne`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam has the same number of coins as Alex. (`eq`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__coins_small_gap__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Sam and Alex have equal numbers of coins. (`eq`)

**T2:** Sam has a greater number of coins than Alex. (`gt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Sam has a greater number of coins than Alex. (`gt`)

**T2:** Sam has a smaller number of coins than Alex. (`lt`)

**C1 (8 words; Target1):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 12 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 3 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 15 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 6 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has 19 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 10 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has twelve stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has three stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 3}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 12}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has fifteen stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has six stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 15}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Maya has nineteen stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Maya has more stickers than Leo. (`gt`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has more stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a greater number of stickers than Leo. (`gt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has a different number of stickers from Leo. (`ne`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya and Leo have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya has the same number of stickers as Leo. (`eq`)

**T2:** Maya has fewer stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Maya and Leo have equal numbers of stickers. (`eq`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Maya has a greater number of stickers than Leo. (`gt`)

**T2:** Maya has a smaller number of stickers than Leo. (`lt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Leo has more stickers than Maya. (`gt`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has fewer stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_greater__more__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__more__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has ten stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 10}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has a different number of stickers from Maya. (`ne`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo and Maya have unequal numbers of stickers. (`ne`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo has the same number of stickers as Maya. (`eq`)

**T2:** Leo has more stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Leo and Maya have equal numbers of stickers. (`eq`)

**T2:** Leo has a greater number of stickers than Maya. (`gt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 19}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Leo has a greater number of stickers than Maya. (`gt`)

**T2:** Leo has a smaller number of stickers than Maya. (`lt`)

**C1 (8 words; Target1):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 4 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 7 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has 11 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 0 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__digits__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__digits__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has four shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has seven shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_3__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 7}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_A_B__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Nora has eleven shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_A_B__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has more shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a greater number of shells than Omar. (`gt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has a different number of shells from Omar. (`ne`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora and Omar have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora has fewer shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_A_B__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Nora and Omar have equal numbers of shells. (`eq`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Nora has a greater number of shells than Omar. (`gt`)

**T2:** Nora has a smaller number of shells than Omar. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_B_A__more_fewer

greater_less / explicit_cardinality / affirmative

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has fewer shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_greater / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__more__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__same_different

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has a different number of shells from Nora. (`ne`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__equal_unequal

equal_unequal / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar and Nora have unequal numbers of shells. (`ne`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__same_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar has more shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_7__context_B_A__target_B_A__equal_comparative

equal_less / explicit_cardinality / affirmative

**T1:** Omar and Nora have equal numbers of shells. (`eq`)

**T2:** Omar has a greater number of shells than Nora. (`gt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 11}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

greater_less / explicit_cardinality / affirmative

**T1:** Omar has a greater number of shells than Nora. (`gt`)

**T2:** Omar has a smaller number of shells than Nora. (`lt`)

**C1 (8 words; Target1):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more jars than lids. (`gt`)

**T2:** There are fewer jars than lids. (`lt`)

**C1 (12 words; Target1):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of jars as lids. (`eq`)

**T2:** There are more jars than lids. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of jars and lids are equal. (`eq`)

**T2:** There is a greater number of jars than lids. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of jars as lids. (`eq`)

**T2:** The number of jars is different from the number of lids. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of jars and lids are equal. (`eq`)

**T2:** The numbers of jars and lids are unequal. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of jars as lids. (`eq`)

**T2:** The number of jars is different from the number of lids. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of jars and lids are equal. (`eq`)

**T2:** The numbers of jars and lids are unequal. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of jars as lids. (`eq`)

**T2:** There are fewer jars than lids. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of jars and lids are equal. (`eq`)

**T2:** There is a smaller number of jars than lids. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of jars than lids. (`gt`)

**T2:** There is a smaller number of jars than lids. (`lt`)

**C1 (12 words; Target1):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more lids than jars. (`gt`)

**T2:** There are fewer lids than jars. (`lt`)

**C1 (12 words; Target1):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of lids as jars. (`eq`)

**T2:** There are fewer lids than jars. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of lids and jars are equal. (`eq`)

**T2:** There is a smaller number of lids than jars. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of lids as jars. (`eq`)

**T2:** The number of lids is different from the number of jars. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of lids and jars are equal. (`eq`)

**T2:** The numbers of lids and jars are unequal. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of lids as jars. (`eq`)

**T2:** The number of lids is different from the number of jars. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of lids and jars are equal. (`eq`)

**T2:** The numbers of lids and jars are unequal. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of lids as jars. (`eq`)

**T2:** There are more lids than jars. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of lids and jars are equal. (`eq`)

**T2:** There is a greater number of lids than jars. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of lids than jars. (`gt`)

**T2:** There is a smaller number of lids than jars. (`lt`)

**C1 (12 words; Target1):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more guests than chairs. (`gt`)

**T2:** There are fewer guests than chairs. (`lt`)

**C1 (11 words; Target1):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_greater__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of guests as chairs. (`eq`)

**T2:** There are more guests than chairs. (`gt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of guests and chairs are equal. (`eq`)

**T2:** There is a greater number of guests than chairs. (`gt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of guests as chairs. (`eq`)

**T2:** The number of guests is different from the number of chairs. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of guests and chairs are equal. (`eq`)

**T2:** The numbers of guests and chairs are unequal. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of guests as chairs. (`eq`)

**T2:** The number of guests is different from the number of chairs. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of guests and chairs are equal. (`eq`)

**T2:** The numbers of guests and chairs are unequal. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of guests as chairs. (`eq`)

**T2:** There are fewer guests than chairs. (`lt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of guests and chairs are equal. (`eq`)

**T2:** There is a smaller number of guests than chairs. (`lt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of guests than chairs. (`gt`)

**T2:** There is a smaller number of guests than chairs. (`lt`)

**C1 (11 words; Target1):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more chairs than guests. (`gt`)

**T2:** There are fewer chairs than guests. (`lt`)

**C1 (10 words; Target1):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of chairs as guests. (`eq`)

**T2:** There are fewer chairs than guests. (`lt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of chairs and guests are equal. (`eq`)

**T2:** There is a smaller number of chairs than guests. (`lt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of chairs as guests. (`eq`)

**T2:** The number of chairs is different from the number of guests. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of chairs and guests are equal. (`eq`)

**T2:** The numbers of chairs and guests are unequal. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of chairs as guests. (`eq`)

**T2:** The number of chairs is different from the number of guests. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of chairs and guests are equal. (`eq`)

**T2:** The numbers of chairs and guests are unequal. (`ne`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of chairs as guests. (`eq`)

**T2:** There are more chairs than guests. (`gt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of chairs and guests are equal. (`eq`)

**T2:** There is a greater number of chairs than guests. (`gt`)

**C1 (12 words; Target1):** Every guest occupies a separate chair, and every chair seats a guest.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of chairs than guests. (`gt`)

**T2:** There is a smaller number of chairs than guests. (`lt`)

**C1 (10 words; Target1):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (11 words; Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more coats than hooks. (`gt`)

**T2:** There are fewer coats than hooks. (`lt`)

**C1 (10 words; Target1):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_greater__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of coats as hooks. (`eq`)

**T2:** There are more coats than hooks. (`gt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of coats and hooks are equal. (`eq`)

**T2:** There is a greater number of coats than hooks. (`gt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of coats as hooks. (`eq`)

**T2:** The number of coats is different from the number of hooks. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of coats and hooks are equal. (`eq`)

**T2:** The numbers of coats and hooks are unequal. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of coats as hooks. (`eq`)

**T2:** The number of coats is different from the number of hooks. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of coats and hooks are equal. (`eq`)

**T2:** The numbers of coats and hooks are unequal. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of coats as hooks. (`eq`)

**T2:** There are fewer coats than hooks. (`lt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of coats and hooks are equal. (`eq`)

**T2:** There is a smaller number of coats than hooks. (`lt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of coats than hooks. (`gt`)

**T2:** There is a smaller number of coats than hooks. (`lt`)

**C1 (10 words; Target1):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more hooks than coats. (`gt`)

**T2:** There are fewer hooks than coats. (`lt`)

**C1 (11 words; Target1):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of hooks as coats. (`eq`)

**T2:** There are fewer hooks than coats. (`lt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of hooks and coats are equal. (`eq`)

**T2:** There is a smaller number of hooks than coats. (`lt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of hooks as coats. (`eq`)

**T2:** The number of hooks is different from the number of coats. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of hooks and coats are equal. (`eq`)

**T2:** The numbers of hooks and coats are unequal. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of hooks as coats. (`eq`)

**T2:** The number of hooks is different from the number of coats. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of hooks and coats are equal. (`eq`)

**T2:** The numbers of hooks and coats are unequal. (`ne`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of hooks as coats. (`eq`)

**T2:** There are more hooks than coats. (`gt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of hooks and coats are equal. (`eq`)

**T2:** There is a greater number of hooks than coats. (`gt`)

**C1 (15 words; Target1):** Coats hang one per hook. Every coat is hanging, and every hook holds a coat.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (11 words; Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of hooks than coats. (`gt`)

**T2:** There is a smaller number of hooks than coats. (`lt`)

**C1 (11 words; Target1):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (10 words; Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more envelopes than stamps. (`gt`)

**T2:** There are fewer envelopes than stamps. (`lt`)

**C1 (10 words; Target1):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_greater__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of envelopes as stamps. (`eq`)

**T2:** There are more envelopes than stamps. (`gt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of envelopes and stamps are equal. (`eq`)

**T2:** There is a greater number of envelopes than stamps. (`gt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of envelopes as stamps. (`eq`)

**T2:** The number of envelopes is different from the number of stamps. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of envelopes and stamps are equal. (`eq`)

**T2:** The numbers of envelopes and stamps are unequal. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of envelopes as stamps. (`eq`)

**T2:** The number of envelopes is different from the number of stamps. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of envelopes and stamps are equal. (`eq`)

**T2:** The numbers of envelopes and stamps are unequal. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of envelopes as stamps. (`eq`)

**T2:** There are fewer envelopes than stamps. (`lt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of envelopes and stamps are equal. (`eq`)

**T2:** There is a smaller number of envelopes than stamps. (`lt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of envelopes than stamps. (`gt`)

**T2:** There is a smaller number of envelopes than stamps. (`lt`)

**C1 (10 words; Target1):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** There are more stamps than envelopes. (`gt`)

**T2:** There are fewer stamps than envelopes. (`lt`)

**C1 (10 words; Target1):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** There is the same number of stamps as envelopes. (`eq`)

**T2:** There are fewer stamps than envelopes. (`lt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** The numbers of stamps and envelopes are equal. (`eq`)

**T2:** There is a smaller number of stamps than envelopes. (`lt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of stamps as envelopes. (`eq`)

**T2:** The number of stamps is different from the number of envelopes. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of stamps and envelopes are equal. (`eq`)

**T2:** The numbers of stamps and envelopes are unequal. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** There is the same number of stamps as envelopes. (`eq`)

**T2:** The number of stamps is different from the number of envelopes. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_unequal__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** The numbers of stamps and envelopes are equal. (`eq`)

**T2:** The numbers of stamps and envelopes are unequal. (`ne`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** There is the same number of stamps as envelopes. (`eq`)

**T2:** There are more stamps than envelopes. (`gt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_less__fewer__envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** The numbers of stamps and envelopes are equal. (`eq`)

**T2:** There is a greater number of stamps than envelopes. (`gt`)

**C1 (12 words; Target1):** Each envelope bears one distinct stamp; every stamp is on an envelope.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (10 words; Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** There is a greater number of stamps than envelopes. (`gt`)

**T2:** There is a smaller number of stamps than envelopes. (`lt`)

**C1 (10 words; Target1):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (10 words; Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Carton A holds more marbles than carton B. (`gt`)

**T2:** Carton A holds fewer marbles than carton B. (`lt`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds more marbles than carton B. (`gt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A holds a greater number of marbles than carton B. (`gt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds a different number of marbles from carton B. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A and carton B hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds a different number of marbles from carton B. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A and carton B hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds fewer marbles than carton B. (`lt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A holds a smaller number of marbles than carton B. (`lt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Carton A holds a greater number of marbles than carton B. (`gt`)

**T2:** Carton A holds a smaller number of marbles than carton B. (`lt`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Carton B holds more marbles than carton A. (`gt`)

**T2:** Carton B holds fewer marbles than carton A. (`lt`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds fewer marbles than carton A. (`lt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B holds a smaller number of marbles than carton A. (`lt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds a different number of marbles from carton A. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B and carton A hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds a different number of marbles from carton A. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B and carton A hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds more marbles than carton A. (`gt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B holds a greater number of marbles than carton A. (`gt`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Carton B holds a greater number of marbles than carton A. (`gt`)

**T2:** Carton B holds a smaller number of marbles than carton A. (`lt`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Carton A holds more marbles than carton B. (`gt`)

**T2:** Carton A holds fewer marbles than carton B. (`lt`)

**C1 (20 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds more marbles than carton B. (`gt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A holds a greater number of marbles than carton B. (`gt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds a different number of marbles from carton B. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A and carton B hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds a different number of marbles from carton B. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A and carton B hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A holds fewer marbles than carton B. (`lt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton A and carton B hold equal numbers of marbles. (`eq`)

**T2:** Carton A holds a smaller number of marbles than carton B. (`lt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Carton A holds a greater number of marbles than carton B. (`gt`)

**T2:** Carton A holds a smaller number of marbles than carton B. (`lt`)

**C1 (20 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Carton B holds more marbles than carton A. (`gt`)

**T2:** Carton B holds fewer marbles than carton A. (`lt`)

**C1 (20 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds fewer marbles than carton A. (`lt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B holds a smaller number of marbles than carton A. (`lt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds a different number of marbles from carton A. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B and carton A hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds a different number of marbles from carton A. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B and carton A hold unequal numbers of marbles. (`ne`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B holds more marbles than carton A. (`gt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Carton B and carton A hold equal numbers of marbles. (`eq`)

**T2:** Carton B holds a greater number of marbles than carton A. (`gt`)

**C1 (19 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Carton B holds a greater number of marbles than carton A. (`gt`)

**T2:** Carton B holds a smaller number of marbles than carton A. (`lt`)

**C1 (20 words; Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Tray A holds more pencils than tray B. (`gt`)

**T2:** Tray A holds fewer pencils than tray B. (`lt`)

**C1 (20 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds more pencils than tray B. (`gt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A holds a greater number of pencils than tray B. (`gt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds a different number of pencils from tray B. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A and tray B hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds a different number of pencils from tray B. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A and tray B hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds fewer pencils than tray B. (`lt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A holds a smaller number of pencils than tray B. (`lt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Tray A holds a greater number of pencils than tray B. (`gt`)

**T2:** Tray A holds a smaller number of pencils than tray B. (`lt`)

**C1 (20 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Tray B holds more pencils than tray A. (`gt`)

**T2:** Tray B holds fewer pencils than tray A. (`lt`)

**C1 (20 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds fewer pencils than tray A. (`lt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B holds a smaller number of pencils than tray A. (`lt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds a different number of pencils from tray A. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B and tray A hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds a different number of pencils from tray A. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B and tray A hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds more pencils than tray A. (`gt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B holds a greater number of pencils than tray A. (`gt`)

**C1 (18 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Tray B holds a greater number of pencils than tray A. (`gt`)

**T2:** Tray B holds a smaller number of pencils than tray A. (`lt`)

**C1 (20 words; Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Tray A holds more pencils than tray B. (`gt`)

**T2:** Tray A holds fewer pencils than tray B. (`lt`)

**C1 (20 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds more pencils than tray B. (`gt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A holds a greater number of pencils than tray B. (`gt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds a different number of pencils from tray B. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A and tray B hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds a different number of pencils from tray B. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A and tray B hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray A holds the same number of pencils as tray B. (`eq`)

**T2:** Tray A holds fewer pencils than tray B. (`lt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray A and tray B hold equal numbers of pencils. (`eq`)

**T2:** Tray A holds a smaller number of pencils than tray B. (`lt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Tray A holds a greater number of pencils than tray B. (`gt`)

**T2:** Tray A holds a smaller number of pencils than tray B. (`lt`)

**C1 (20 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Tray B holds more pencils than tray A. (`gt`)

**T2:** Tray B holds fewer pencils than tray A. (`lt`)

**C1 (20 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds fewer pencils than tray A. (`lt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B holds a smaller number of pencils than tray A. (`lt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds a different number of pencils from tray A. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B and tray A hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds a different number of pencils from tray A. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B and tray A hold unequal numbers of pencils. (`ne`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray B holds the same number of pencils as tray A. (`eq`)

**T2:** Tray B holds more pencils than tray A. (`gt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Tray B and tray A hold equal numbers of pencils. (`eq`)

**T2:** Tray B holds a greater number of pencils than tray A. (`gt`)

**C1 (18 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot. Both trays are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Tray B holds a greater number of pencils than tray A. (`gt`)

**T2:** Tray B holds a smaller number of pencils than tray A. (`lt`)

**C1 (20 words; Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Sheet A holds more cards than sheet B. (`gt`)

**T2:** Sheet A holds fewer cards than sheet B. (`lt`)

**C1 (20 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds more cards than sheet B. (`gt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A holds a greater number of cards than sheet B. (`gt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds a different number of cards from sheet B. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A and sheet B hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds a different number of cards from sheet B. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A and sheet B hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds fewer cards than sheet B. (`lt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A holds a smaller number of cards than sheet B. (`lt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Sheet A holds a greater number of cards than sheet B. (`gt`)

**T2:** Sheet A holds a smaller number of cards than sheet B. (`lt`)

**C1 (20 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Sheet B holds more cards than sheet A. (`gt`)

**T2:** Sheet B holds fewer cards than sheet A. (`lt`)

**C1 (20 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds fewer cards than sheet A. (`lt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B holds a smaller number of cards than sheet A. (`lt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds a different number of cards from sheet A. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B and sheet A hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds a different number of cards from sheet A. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B and sheet A hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds more cards than sheet A. (`gt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B holds a greater number of cards than sheet A. (`gt`)

**C1 (18 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Sheet B holds a greater number of cards than sheet A. (`gt`)

**T2:** Sheet B holds a smaller number of cards than sheet A. (`lt`)

**C1 (20 words; Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Sheet A holds more cards than sheet B. (`gt`)

**T2:** Sheet A holds fewer cards than sheet B. (`lt`)

**C1 (20 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds more cards than sheet B. (`gt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A holds a greater number of cards than sheet B. (`gt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds a different number of cards from sheet B. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A and sheet B hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds a different number of cards from sheet B. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A and sheet B hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet A holds the same number of cards as sheet B. (`eq`)

**T2:** Sheet A holds fewer cards than sheet B. (`lt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet A and sheet B hold equal numbers of cards. (`eq`)

**T2:** Sheet A holds a smaller number of cards than sheet B. (`lt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Sheet A holds a greater number of cards than sheet B. (`gt`)

**T2:** Sheet A holds a smaller number of cards than sheet B. (`lt`)

**C1 (20 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Sheet B holds more cards than sheet A. (`gt`)

**T2:** Sheet B holds fewer cards than sheet A. (`lt`)

**C1 (20 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds fewer cards than sheet A. (`lt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B holds a smaller number of cards than sheet A. (`lt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds a different number of cards from sheet A. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B and sheet A hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds a different number of cards from sheet A. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B and sheet A hold unequal numbers of cards. (`ne`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet B holds the same number of cards as sheet A. (`eq`)

**T2:** Sheet B holds more cards than sheet A. (`gt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Sheet B and sheet A hold equal numbers of cards. (`eq`)

**T2:** Sheet B holds a greater number of cards than sheet A. (`gt`)

**C1 (18 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, and both sheets are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Sheet B holds a greater number of cards than sheet A. (`gt`)

**T2:** Sheet B holds a smaller number of cards than sheet A. (`lt`)

**C1 (20 words; Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Row A holds more cars than row B. (`gt`)

**T2:** Row A holds fewer cars than row B. (`lt`)

**C1 (19 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds more cars than row B. (`gt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A holds a greater number of cars than row B. (`gt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds a different number of cars from row B. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A and row B hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds a different number of cars from row B. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A and row B hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds fewer cars than row B. (`lt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A holds a smaller number of cars than row B. (`lt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Row A holds a greater number of cars than row B. (`gt`)

**T2:** Row A holds a smaller number of cars than row B. (`lt`)

**C1 (19 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Row B holds more cars than row A. (`gt`)

**T2:** Row B holds fewer cars than row A. (`lt`)

**C1 (19 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds fewer cars than row A. (`lt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B holds a smaller number of cars than row A. (`lt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds a different number of cars from row A. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B and row A hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds a different number of cars from row A. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B and row A hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds more cars than row A. (`gt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B holds a greater number of cars than row A. (`gt`)

**C1 (18 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Row B holds a greater number of cars than row A. (`gt`)

**T2:** Row B holds a smaller number of cars than row A. (`lt`)

**C1 (19 words; Target1):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (19 words; Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Row A holds more cars than row B. (`gt`)

**T2:** Row A holds fewer cars than row B. (`lt`)

**C1 (19 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds more cars than row B. (`gt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A holds a greater number of cars than row B. (`gt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds a different number of cars from row B. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A and row B hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds a different number of cars from row B. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A and row B hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row A holds the same number of cars as row B. (`eq`)

**T2:** Row A holds fewer cars than row B. (`lt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row A and row B hold equal numbers of cars. (`eq`)

**T2:** Row A holds a smaller number of cars than row B. (`lt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Row A holds a greater number of cars than row B. (`gt`)

**T2:** Row A holds a smaller number of cars than row B. (`lt`)

**C1 (19 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

greater_less / structural_cardinality / affirmative

**T1:** Row B holds more cars than row A. (`gt`)

**T2:** Row B holds fewer cars than row A. (`lt`)

**C1 (19 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds fewer cars than row A. (`lt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_greater / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B holds a smaller number of cars than row A. (`lt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds a different number of cars from row A. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__more__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B and row A hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__same_different

equal_unequal / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds a different number of cars from row A. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_unequal__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__equal_unequal

equal_unequal / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B and row A hold unequal numbers of cars. (`ne`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__same_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row B holds the same number of cars as row A. (`eq`)

**T2:** Row B holds more cars than row A. (`gt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__equal_comparative

equal_less / structural_cardinality / affirmative

**T1:** Row B and row A hold equal numbers of cars. (`eq`)

**T2:** Row B holds a greater number of cars than row A. (`gt`)

**C1 (18 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; both rows are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

greater_less / structural_cardinality / affirmative

**T1:** Row B holds a greater number of cars than row A. (`gt`)

**T2:** Row B holds a smaller number of cars than row A. (`lt`)

**C1 (19 words; Target1):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (19 words; Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_0__context_A_B__target_A_B__negation_first

greater_less / explicit_cardinality / negated

**T1:** Alex does not have fewer coins than Sam. (`ge`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__negation_first

equal_greater / explicit_cardinality / negated

**T1:** Alex does not have more coins than Sam. (`le`)

**T2:** Alex has more coins than Sam. (`gt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_A_B__negation_first

equal_unequal / explicit_cardinality / negated

**T1:** Alex does not have a different number of coins from Sam. (`eq`)

**T2:** Alex has a different number of coins from Sam. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_A_B__negation_first

equal_less / explicit_cardinality / negated

**T1:** Alex does not have fewer coins than Sam. (`ge`)

**T2:** Alex has fewer coins than Sam. (`lt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_B_A__negation_first

greater_less / explicit_cardinality / negated

**T1:** Sam does not have fewer coins than Alex. (`ge`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_greater__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__negation_first

equal_greater / explicit_cardinality / negated

**T1:** Sam does not have fewer coins than Alex. (`ge`)

**T2:** Sam has fewer coins than Alex. (`lt`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_unequal__more__coins_small_gap__digits__offset_0__context_A_B__target_B_A__negation_first

equal_unequal / explicit_cardinality / negated

**T1:** Sam does not have a different number of coins from Alex. (`eq`)

**T2:** Sam has a different number of coins from Alex. (`ne`)

**C1 (8 words; Target1):** Alex has 6 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 6}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## equal_less__fewer__coins_small_gap__digits__offset_0__context_A_B__target_B_A__negation_first

equal_less / explicit_cardinality / negated

**T1:** Sam does not have more coins than Alex. (`le`)

**T2:** Sam has more coins than Alex. (`gt`)

**C1 (8 words; Target1):** Alex has 8 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 8}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_A_B__negation_second

greater_less / explicit_cardinality / negated

**T1:** Nora has more shells than Omar. (`gt`)

**T2:** Nora does not have more shells than Omar. (`le`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__negation_second

equal_greater / explicit_cardinality / negated

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora does not have the same number of shells as Omar. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__negation_second

equal_unequal / explicit_cardinality / negated

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora does not have the same number of shells as Omar. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_A_B__negation_second

equal_less / explicit_cardinality / negated

**T1:** Nora has the same number of shells as Omar. (`eq`)

**T2:** Nora does not have the same number of shells as Omar. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_B_A__negation_second

greater_less / explicit_cardinality / negated

**T1:** Omar has more shells than Nora. (`gt`)

**T2:** Omar does not have more shells than Nora. (`le`)

**C1 (8 words; Target1):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_greater__more__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__negation_second

equal_greater / explicit_cardinality / negated

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar does not have the same number of shells as Nora. (`ne`)

**C1 (8 words; Target1):** Omar has zero shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 0}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## equal_unequal__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__negation_second

equal_unequal / explicit_cardinality / negated

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar does not have the same number of shells as Nora. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## equal_less__fewer__shells_empty_set__number_words__offset_0__context_B_A__target_B_A__negation_second

equal_less / explicit_cardinality / negated

**T1:** Omar has the same number of shells as Nora. (`eq`)

**T2:** Omar does not have the same number of shells as Nora. (`ne`)

**C1 (8 words; Target1):** Omar has four shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 4}, "relation_A_to_B": "equal"}`

**C2 (8 words; Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__negation_first

greater_less / structural_cardinality / negated

**T1:** There are not fewer jars than lids. (`ge`)

**T2:** There are fewer jars than lids. (`lt`)

**C1 (12 words; Target1):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__negation_first

equal_greater / structural_cardinality / negated

**T1:** There are not more jars than lids. (`le`)

**T2:** There are more jars than lids. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__negation_first

equal_unequal / structural_cardinality / negated

**T1:** The number of jars is not different from the number of lids. (`eq`)

**T2:** The number of jars is different from the number of lids. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__negation_first

equal_less / structural_cardinality / negated

**T1:** There are not fewer jars than lids. (`ge`)

**T2:** There are fewer jars than lids. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__negation_first

greater_less / structural_cardinality / negated

**T1:** There are not fewer lids than jars. (`ge`)

**T2:** There are fewer lids than jars. (`lt`)

**C1 (12 words; Target1):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_greater__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__negation_first

equal_greater / structural_cardinality / negated

**T1:** There are not fewer lids than jars. (`ge`)

**T2:** There are fewer lids than jars. (`lt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_unequal__more__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__negation_first

equal_unequal / structural_cardinality / negated

**T1:** The number of lids is not different from the number of jars. (`eq`)

**T2:** The number of lids is different from the number of jars. (`ne`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## equal_less__fewer__jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__negation_first

equal_less / structural_cardinality / negated

**T1:** There are not more lids than jars. (`le`)

**T2:** There are more lids than jars. (`gt`)

**C1 (14 words; Target1):** Jars and lids are paired one to one, with nothing unpaired on either side.

Gold: `{"basis": "bijective_matching", "distinct_matches": true, "every_A_element_matched": true, "every_B_element_matched": true, "no_unmatched_elements": true, "relation_A_to_B": "equal"}`

**C2 (12 words; Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__negation_second

greater_less / structural_cardinality / negated

**T1:** Carton A holds more marbles than carton B. (`gt`)

**T2:** Carton A does not hold more marbles than carton B. (`le`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__negation_second

equal_greater / structural_cardinality / negated

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A does not hold the same number of marbles as carton B. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__negation_second

equal_unequal / structural_cardinality / negated

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A does not hold the same number of marbles as carton B. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__negation_second

equal_less / structural_cardinality / negated

**T1:** Carton A holds the same number of marbles as carton B. (`eq`)

**T2:** Carton A does not hold the same number of marbles as carton B. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__negation_second

greater_less / structural_cardinality / negated

**T1:** Carton B holds more marbles than carton A. (`gt`)

**T2:** Carton B does not hold more marbles than carton A. (`le`)

**C1 (20 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_greater__more__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__negation_second

equal_greater / structural_cardinality / negated

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B does not hold the same number of marbles as carton A. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## equal_unequal__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__negation_second

equal_unequal / structural_cardinality / negated

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B does not hold the same number of marbles as carton A. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## equal_less__fewer__cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__negation_second

equal_less / structural_cardinality / negated

**T1:** Carton B holds the same number of marbles as carton A. (`eq`)

**T2:** Carton B does not hold the same number of marbles as carton A. (`ne`)

**C1 (19 words; Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_full_occupancy", "both_collections_full": true, "equal_slot_counts": true, "objects_per_occupied_slot": 1, "relation_A_to_B": "equal"}`

**C2 (20 words; Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

