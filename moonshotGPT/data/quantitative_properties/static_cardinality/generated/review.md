# Static cardinality comparison: complete review

192 paired rows, 384 context records, 96 distinct contexts, 11 authored cases.
Contexts are reused across target templates and entity reversals; variants are not independent cases.
Gold is checked from structured constraints; natural-language entailment still requires human review.

## coins_small_gap__digits__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 6 coins. Sam has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 8 coins. Sam has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 8 coins. Alex has 6 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 6 coins. Alex has 8 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 9 coins. Sam has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 11 coins. Sam has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 11 coins. Alex has 9 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 9 coins. Alex has 11 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has 13 coins. Sam has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has 15 coins. Sam has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__digits__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has 15 coins. Alex has 13 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has 13 coins. Alex has 15 coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has six coins. Sam has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has eight coins. Sam has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has eight coins. Alex has six coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 8}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has six coins. Alex has eight coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 8, "B": 6}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has nine coins. Sam has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has eleven coins. Sam has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has eleven coins. Alex has nine coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 9, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has nine coins. Alex has eleven coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 9}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Alex has thirteen coins. Sam has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Alex has fifteen coins. Sam has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has more coins than Sam.

**Target2:** Alex has fewer coins than Sam.

**Context1 (8 words; correct Target1):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Alex has a greater number of coins than Sam.

**Target2:** Alex has a smaller number of coins than Sam.

**Context1 (8 words; correct Target1):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has more coins than Alex.

**Target2:** Sam has fewer coins than Alex.

**Context1 (8 words; correct Target1):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## coins_small_gap__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / small_cardinality_gap

**Target1:** Sam has a greater number of coins than Alex.

**Target2:** Sam has a smaller number of coins than Alex.

**Context1 (8 words; correct Target1):** Sam has fifteen coins. Alex has thirteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 13, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Sam has thirteen coins. Alex has fifteen coins.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 13}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 3 stickers. Leo has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 12 stickers. Leo has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 12 stickers. Maya has 3 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 3 stickers. Maya has 12 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 6 stickers. Leo has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 15 stickers. Leo has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 15 stickers. Maya has 6 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 6 stickers. Maya has 15 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has 10 stickers. Leo has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has 19 stickers. Leo has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has 19 stickers. Maya has 10 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has 10 stickers. Maya has 19 stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has three stickers. Leo has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has twelve stickers. Leo has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has twelve stickers. Maya has three stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 3, "B": 12}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has three stickers. Maya has twelve stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 12, "B": 3}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has six stickers. Leo has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has fifteen stickers. Leo has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has fifteen stickers. Maya has six stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 6, "B": 15}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has six stickers. Maya has fifteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 15, "B": 6}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Maya has ten stickers. Leo has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Maya has nineteen stickers. Leo has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has more stickers than Leo.

**Target2:** Maya has fewer stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Maya has a greater number of stickers than Leo.

**Target2:** Maya has a smaller number of stickers than Leo.

**Context1 (8 words; correct Target1):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has more stickers than Maya.

**Target2:** Leo has fewer stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## stickers_large_gap__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / large_cardinality_gap

**Target1:** Leo has a greater number of stickers than Maya.

**Target2:** Leo has a smaller number of stickers than Maya.

**Context1 (8 words; correct Target1):** Leo has nineteen stickers. Maya has ten stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 10, "B": 19}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Leo has ten stickers. Maya has nineteen stickers.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 19, "B": 10}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 4 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 4 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 4 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 7 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 7 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 7 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has 0 shells. Omar has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has 11 shells. Omar has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__digits__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__digits__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has 11 shells. Nora has 0 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has 0 shells. Nora has 11 shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has four shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_0__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has four shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 4}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has four shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 4, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has seven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_3__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has seven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 7}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has seven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 7, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Nora has zero shells. Omar has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Nora has eleven shells. Omar has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_A_B__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has more shells than Omar.

**Target2:** Nora has fewer shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Nora has a greater number of shells than Omar.

**Target2:** Nora has a smaller number of shells than Omar.

**Context1 (8 words; correct Target1):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

**Context2 (8 words; correct Target2):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_B_A__more_fewer

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has more shells than Nora.

**Target2:** Omar has fewer shells than Nora.

**Context1 (8 words; correct Target1):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## shells_empty_set__number_words__offset_7__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** explicit_cardinality / empty_set_boundary

**Target1:** Omar has a greater number of shells than Nora.

**Target2:** Omar has a smaller number of shells than Nora.

**Context1 (8 words; correct Target1):** Omar has eleven shells. Nora has zero shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 0, "B": 11}, "relation_A_to_B": "fewer"}`

**Context2 (8 words; correct Target2):** Omar has zero shells. Nora has eleven shells.

Gold: `{"basis": "explicit_cardinality", "cardinalities": {"A": 11, "B": 0}, "relation_A_to_B": "more"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more jars than lids.

**Target2:** There are fewer jars than lids.

**Context1 (12 words; correct Target1):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (12 words; correct Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of jars than lids.

**Target2:** There is a smaller number of jars than lids.

**Context1 (12 words; correct Target1):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (12 words; correct Target2):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more lids than jars.

**Target2:** There are fewer lids than jars.

**Context1 (12 words; correct Target1):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (12 words; correct Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## jars_lids__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of lids than jars.

**Target2:** There is a smaller number of lids than jars.

**Context1 (12 words; correct Target1):** Each jar is paired with a different lid; some lids remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (12 words; correct Target2):** Each lid is paired with a different jar; some jars remain unpaired.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more guests than chairs.

**Target2:** There are fewer guests than chairs.

**Context1 (11 words; correct Target1):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (10 words; correct Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of guests than chairs.

**Target2:** There is a smaller number of guests than chairs.

**Context1 (11 words; correct Target1):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (10 words; correct Target2):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more chairs than guests.

**Target2:** There are fewer chairs than guests.

**Context1 (10 words; correct Target1):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (11 words; correct Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## guests_chairs__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of chairs than guests.

**Target2:** There is a smaller number of chairs than guests.

**Context1 (10 words; correct Target1):** Every guest has a separate chair; some chairs are unoccupied.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (11 words; correct Target2):** Every chair seats a different guest; some guests have no chair.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more coats than hooks.

**Target2:** There are fewer coats than hooks.

**Context1 (10 words; correct Target1):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (11 words; correct Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of coats than hooks.

**Target2:** There is a smaller number of coats than hooks.

**Context1 (10 words; correct Target1):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (11 words; correct Target2):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more hooks than coats.

**Target2:** There are fewer hooks than coats.

**Context1 (11 words; correct Target1):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (10 words; correct Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## coats_hooks__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of hooks than coats.

**Target2:** There is a smaller number of hooks than coats.

**Context1 (11 words; correct Target1):** Each coat hangs from a different hook; some hooks remain unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (10 words; correct Target2):** Each hook holds a different coat; some coats remain unhooked.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more envelopes than stamps.

**Target2:** There are fewer envelopes than stamps.

**Context1 (10 words; correct Target1):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (10 words; correct Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of envelopes than stamps.

**Target2:** There is a smaller number of envelopes than stamps.

**Context1 (10 words; correct Target1):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

**Context2 (10 words; correct Target2):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There are more stamps than envelopes.

**Target2:** There are fewer stamps than envelopes.

**Context1 (10 words; correct Target1):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (10 words; correct Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## envelopes_stamps__not_applicable__no_offset__context_not_applicable__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / injective_matching

**Target1:** There is a greater number of stamps than envelopes.

**Target2:** There is a smaller number of stamps than envelopes.

**Context1 (10 words; correct Target1):** Envelopes each bear one distinct stamp, leaving some stamps unused.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "A", "nonempty_unmatched_remainder": true, "relation_A_to_B": "fewer", "remainder_collection": "B"}`

**Context2 (10 words; correct Target2):** Stamps each mark a distinct envelope, with some envelopes unstamped.

Gold: `{"basis": "injective_matching", "distinct_matches": true, "every_exhausted_element_matched": true, "exhausted_collection": "B", "nonempty_unmatched_remainder": true, "relation_A_to_B": "more", "remainder_collection": "A"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton A holds more marbles than carton B.

**Target2:** Carton A holds fewer marbles than carton B.

**Context1 (20 words; correct Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton A holds a greater number of marbles than carton B.

**Target2:** Carton A holds a smaller number of marbles than carton B.

**Context1 (20 words; correct Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton B holds more marbles than carton A.

**Target2:** Carton B holds fewer marbles than carton A.

**Context1 (20 words; correct Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## cartons_marbles__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton B holds a greater number of marbles than carton A.

**Target2:** Carton B holds a smaller number of marbles than carton A.

**Context1 (20 words; correct Target1):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton A holds more marbles than carton B.

**Target2:** Carton A holds fewer marbles than carton B.

**Context1 (20 words; correct Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton A holds a greater number of marbles than carton B.

**Target2:** Carton A holds a smaller number of marbles than carton B.

**Context1 (20 words; correct Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton B holds more marbles than carton A.

**Target2:** Carton B holds fewer marbles than carton A.

**Context1 (20 words; correct Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## cartons_marbles__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Carton B holds a greater number of marbles than carton A.

**Target2:** Carton B holds a smaller number of marbles than carton A.

**Context1 (20 words; correct Target1):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Cartons B and A have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray A holds more pencils than tray B.

**Target2:** Tray A holds fewer pencils than tray B.

**Context1 (20 words; correct Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray A holds a greater number of pencils than tray B.

**Target2:** Tray A holds a smaller number of pencils than tray B.

**Context1 (20 words; correct Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray B holds more pencils than tray A.

**Target2:** Tray B holds fewer pencils than tray A.

**Context1 (20 words; correct Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray B holds a greater number of pencils than tray A.

**Target2:** Tray B holds a smaller number of pencils than tray A.

**Context1 (20 words; correct Target1):** Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray A holds more pencils than tray B.

**Target2:** Tray A holds fewer pencils than tray B.

**Context1 (20 words; correct Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray A holds a greater number of pencils than tray B.

**Target2:** Tray A holds a smaller number of pencils than tray B.

**Context1 (20 words; correct Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray B holds more pencils than tray A.

**Target2:** Tray B holds fewer pencils than tray A.

**Context1 (20 words; correct Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## trays_pencils__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Tray B holds a greater number of pencils than tray A.

**Target2:** Tray B holds a smaller number of pencils than tray A.

**Context1 (20 words; correct Target1):** Trays B and A have equal slot counts. All pencils sit one per slot: B is full, A has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Trays B and A have equal slot counts. All pencils sit one per slot: A is full, B has gaps.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet A holds more cards than sheet B.

**Target2:** Sheet A holds fewer cards than sheet B.

**Context1 (20 words; correct Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet A holds a greater number of cards than sheet B.

**Target2:** Sheet A holds a smaller number of cards than sheet B.

**Context1 (20 words; correct Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet B holds more cards than sheet A.

**Target2:** Sheet B holds fewer cards than sheet A.

**Context1 (20 words; correct Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet B holds a greater number of cards than sheet A.

**Target2:** Sheet B holds a smaller number of cards than sheet A.

**Context1 (20 words; correct Target1):** Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet A holds more cards than sheet B.

**Target2:** Sheet A holds fewer cards than sheet B.

**Context1 (20 words; correct Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet A holds a greater number of cards than sheet B.

**Target2:** Sheet A holds a smaller number of cards than sheet B.

**Context1 (20 words; correct Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (20 words; correct Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet B holds more cards than sheet A.

**Target2:** Sheet B holds fewer cards than sheet A.

**Context1 (20 words; correct Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## sheets_cards__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Sheet B holds a greater number of cards than sheet A.

**Target2:** Sheet B holds a smaller number of cards than sheet A.

**Context1 (20 words; correct Target1):** Sheets B and A have matching slot counts. Cards sit one per slot, with B full and A partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (20 words; correct Target2):** Sheets B and A have matching slot counts. Cards sit one per slot, with A full and B partly filled.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row A holds more cars than row B.

**Target2:** Row A holds fewer cars than row B.

**Context1 (19 words; correct Target1):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (19 words; correct Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row A holds a greater number of cars than row B.

**Target2:** Row A holds a smaller number of cars than row B.

**Context1 (19 words; correct Target1):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (19 words; correct Target2):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row B holds more cars than row A.

**Target2:** Row B holds fewer cars than row A.

**Context1 (19 words; correct Target1):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (19 words; correct Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_A_B__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row B holds a greater number of cars than row A.

**Target2:** Row B holds a smaller number of cars than row A.

**Context1 (19 words; correct Target1):** Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (19 words; correct Target2):** Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row A holds more cars than row B.

**Target2:** Row A holds fewer cars than row B.

**Context1 (19 words; correct Target1):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (19 words; correct Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_A_B__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row A holds a greater number of cars than row B.

**Target2:** Row A holds a smaller number of cars than row B.

**Context1 (19 words; correct Target1):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

**Context2 (19 words; correct Target2):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__more_fewer

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row B holds more cars than row A.

**Target2:** Row B holds fewer cars than row A.

**Context1 (19 words; correct Target1):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (19 words; correct Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

## parking_rows_cars__not_applicable__no_offset__context_B_A__target_B_A__greater_smaller_number

**Branch/subtype:** structural_cardinality / equal_capacity_occupancy

**Target1:** Row B holds a greater number of cars than row A.

**Target2:** Row B holds a smaller number of cars than row A.

**Context1 (19 words; correct Target1):** Rows B and A have equally many spaces. All cars park one per space; only A has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "B", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "A", "partial_collection_has_empty_slots": true, "relation_A_to_B": "fewer"}`

**Context2 (19 words; correct Target2):** Rows B and A have equally many spaces. All cars park one per space; only B has empty spaces.

Gold: `{"all_objects_slotted": true, "basis": "equal_capacity_occupancy", "equal_slot_counts": true, "full_collection": "A", "full_collection_has_no_empty_slots": true, "objects_per_occupied_slot": 1, "partial_collection": "B", "partial_collection_has_empty_slots": true, "relation_A_to_B": "more"}`

