# Numeric state updates: all 18 underlying contexts

Draft core: 120 paired rows, 240 context records, 18 distinct context texts.
Each operation changes two coins, with no other changes. Canonical A is Alex; B is Sam.
Within each operation, only Alex's starting count varies. Each context has at most 20 words.
Three closure phrasings are distributed across operations; each stays fixed within its three-outcome set.
Each operation covers staying on the same side, reaching equality and crossing the reference.

## target_gain

**fewer (preserves_order; 18 words)**

Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Initial Alex/Sam: 5/8; final: 7/8.

**equal (reaches_equality; 18 words)**

Alex has 6 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Initial Alex/Sam: 6/8; final: 8/8.

**more (crosses_order; 18 words)**

Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.

Initial Alex/Sam: 7/8; final: 9/8.

## target_loss

**fewer (crosses_order; 16 words)**

Alex has 7 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Initial Alex/Sam: 7/6; final: 5/6.

**equal (reaches_equality; 16 words)**

Alex has 8 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Initial Alex/Sam: 8/6; final: 6/6.

**more (preserves_order; 16 words)**

Alex has 9 coins; Sam has 6. Alex gives a banker 2 coins. Nothing else changes.

Initial Alex/Sam: 9/6; final: 7/6.

## reference_gain

**fewer (crosses_order; 18 words)**

Alex has 7 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Initial Alex/Sam: 7/6; final: 7/8.

**equal (reaches_equality; 18 words)**

Alex has 8 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Initial Alex/Sam: 8/6; final: 8/8.

**more (preserves_order; 18 words)**

Alex has 9 coins; Sam has 6. Sam receives 2 coins from a bank. Neither count changes otherwise.

Initial Alex/Sam: 9/6; final: 9/8.

## reference_loss

**fewer (preserves_order; 17 words)**

Alex has 5 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Initial Alex/Sam: 5/8; final: 5/6.

**equal (reaches_equality; 17 words)**

Alex has 6 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Initial Alex/Sam: 6/8; final: 6/6.

**more (crosses_order; 17 words)**

Alex has 7 coins; Sam has 8. Sam gives a banker 2 coins. No other changes occur.

Initial Alex/Sam: 7/8; final: 7/6.

## reference_to_target

**fewer (preserves_order; 15 words)**

Alex has 3 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Initial Alex/Sam: 3/8; final: 5/6.

**equal (reaches_equality; 15 words)**

Alex has 4 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Initial Alex/Sam: 4/8; final: 6/6.

**more (crosses_order; 15 words)**

Alex has 5 coins; Sam has 8. Sam gives Alex 2 coins. Nothing else changes.

Initial Alex/Sam: 5/8; final: 7/6.

## target_to_reference

**fewer (crosses_order; 16 words)**

Alex has 7 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Initial Alex/Sam: 7/4; final: 5/6.

**equal (reaches_equality; 16 words)**

Alex has 8 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Initial Alex/Sam: 8/4; final: 6/6.

**more (preserves_order; 16 words)**

Alex has 9 coins; Sam has 4. Alex gives Sam 2 coins. Neither count changes otherwise.

Initial Alex/Sam: 9/4; final: 7/6.

## Target and pair construction

Each three-outcome set supports greater/less, equal/greater, equal/less, and equal/unequal in both unequal directions.
Each of those five pairs has both target perspectives and both target wordings: 6 × 5 × 2 × 2 = 120.

Examples: Alex has more/fewer coins than Sam; Alex has a greater/smaller number of coins than Sam;
Alex has the same/a different number of coins as/from Sam; Alex and Sam have equal/unequal numbers of coins.

## Matched final-count controls

An additional 120 control pairs (240 probes) state the computed final counts directly.
They reuse six distinct count-only contexts, with identical target choices, perspective and correct answers.
Controls are exported separately and do not enter the core score. Join on source_pair_id.
Inspect [each update alongside its control](final_count_review.md).

