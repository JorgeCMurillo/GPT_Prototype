# Static cardinality v2: equality and sparse negation

Affirmative comparisons are fully crossed; eight additional negation pairs appear in each contrast block.
Context text stays within 20 words. The original v1 release remains in generated/.

## greater_less

**Numeric:**

- C1: Alex has 8 coins. Sam has 6 coins.
- C2: Alex has 6 coins. Sam has 8 coins.
- T1: Alex has more coins than Sam.
- T2: Alex has fewer coins than Sam.

**Matching:**

- C1: Each lid is paired with a different jar; some jars remain unpaired.
- C2: Each jar is paired with a different lid; some lids remain unpaired.
- T1: There are more jars than lids.
- T2: There are fewer jars than lids.

**Occupancy:**

- C1: Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.
- C2: Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.
- T1: Carton A holds more marbles than carton B.
- T2: Carton A holds fewer marbles than carton B.

**Sparse negation examples:**

- Alex does not have fewer coins than Sam. / Alex has fewer coins than Sam.
- Nora has more shells than Omar. / Nora does not have more shells than Omar.

## equal_greater

**Numeric:**

- C1: Alex has 6 coins. Sam has 6 coins.
- C2: Alex has 8 coins. Sam has 6 coins.
- T1: Alex has the same number of coins as Sam.
- T2: Alex has more coins than Sam.

**Matching:**

- C1: Jars and lids are paired one to one, with nothing unpaired on either side.
- C2: Each lid is paired with a different jar; some jars remain unpaired.
- T1: There is the same number of jars as lids.
- T2: There are more jars than lids.

**Occupancy:**

- C1: Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.
- C2: Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.
- T1: Carton A holds the same number of marbles as carton B.
- T2: Carton A holds more marbles than carton B.

**Sparse negation examples:**

- Alex does not have more coins than Sam. / Alex has more coins than Sam.
- Nora has the same number of shells as Omar. / Nora does not have the same number of shells as Omar.

## equal_unequal

**Numeric:**

- C1: Alex has 6 coins. Sam has 6 coins.
- C2: Alex has 8 coins. Sam has 6 coins.
- T1: Alex has the same number of coins as Sam.
- T2: Alex has a different number of coins from Sam.

**Matching:**

- C1: Jars and lids are paired one to one, with nothing unpaired on either side.
- C2: Each lid is paired with a different jar; some jars remain unpaired.
- T1: There is the same number of jars as lids.
- T2: The number of jars is different from the number of lids.

**Occupancy:**

- C1: Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.
- C2: Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots.
- T1: Carton A holds the same number of marbles as carton B.
- T2: Carton A holds a different number of marbles from carton B.

**Sparse negation examples:**

- Alex does not have a different number of coins from Sam. / Alex has a different number of coins from Sam.
- Nora has the same number of shells as Omar. / Nora does not have the same number of shells as Omar.

## equal_less

**Numeric:**

- C1: Alex has 8 coins. Sam has 8 coins.
- C2: Alex has 6 coins. Sam has 8 coins.
- T1: Alex has the same number of coins as Sam.
- T2: Alex has fewer coins than Sam.

**Matching:**

- C1: Jars and lids are paired one to one, with nothing unpaired on either side.
- C2: Each jar is paired with a different lid; some lids remain unpaired.
- T1: There is the same number of jars as lids.
- T2: There are fewer jars than lids.

**Occupancy:**

- C1: Cartons A and B have equally many slots. All marbles occupy slots, one per slot. Both cartons are full.
- C2: Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots.
- T1: Carton A holds the same number of marbles as carton B.
- T2: Carton A holds fewer marbles than carton B.

**Sparse negation examples:**

- Alex does not have fewer coins than Sam. / Alex has fewer coins than Sam.
- Nora has the same number of shells as Omar. / Nora does not have the same number of shells as Omar.

