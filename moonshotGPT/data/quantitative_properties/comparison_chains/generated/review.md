# Comparison chains: the 19 basic paired designs

Draft for review: 15 determined-comparison pairs and four determinacy pairs, using nine distinct contexts.
A = Alex; B = Sam; C = Lee. Count coins throughout; no quantities change.
Each pair uses the same two targets for both contexts. C1 supports T1; C2 supports T2.
No surface expansion, aggregate scorer, controls or model evaluation are included in this draft.

## All nine underlying premise patterns

| Pattern | Premises | Possible Alex–Lee relations |
| --- | --- | --- |
| strict_greater | A > B; B > C | > |
| strict_less | A < B; B < C | < |
| equal_first_greater | A = B; B > C | > |
| equal_first_less | A = B; B < C | < |
| equal_second_greater | A > B; B = C | > |
| equal_second_less | A < B; B = C | < |
| all_equal | A = B; B = C | = |
| undetermined_above_middle | A > B; B < C | <, =, > |
| undetermined_below_middle | A < B; B > C | <, =, > |

## Determined comparison

### 1. greater_less / strict / both

ID: `chain_basic__greater_less__strict__both`

**Context 1:** Alex has more coins than Sam. Sam has more coins than Lee.

**Context 2:** Sam has more coins than Alex. Lee has more coins than Sam.

**Target 1:** Alex has more coins than Lee.

**Target 2:** Alex has fewer coins than Lee.

C1: Alex > Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 2. greater_less / equal_first / both

ID: `chain_basic__greater_less__equal_first__both`

**Context 1:** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.

**Context 2:** Alex and Sam have equal numbers of coins. Lee has more coins than Sam.

**Target 1:** Alex has more coins than Lee.

**Target 2:** Alex has fewer coins than Lee.

C1: Alex > Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 3. greater_less / equal_second / both

ID: `chain_basic__greater_less__equal_second__both`

**Context 1:** Alex has more coins than Sam. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Sam and Lee have equal numbers of coins.

**Target 1:** Alex has more coins than Lee.

**Target 2:** Alex has fewer coins than Lee.

C1: Alex > Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 4. equal_greater / strict / greater

ID: `chain_basic__equal_greater__strict__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex has more coins than Sam. Sam has more coins than Lee.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is greater than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 5. equal_greater / equal_first / greater

ID: `chain_basic__equal_greater__equal_first__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is greater than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 6. equal_greater / equal_second / greater

ID: `chain_basic__equal_greater__equal_second__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex has more coins than Sam. Sam and Lee have equal numbers of coins.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is greater than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 7. equal_less / strict / less

ID: `chain_basic__equal_less__strict__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Lee has more coins than Sam.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is less than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 8. equal_less / equal_first / less

ID: `chain_basic__equal_less__equal_first__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex and Sam have equal numbers of coins. Lee has more coins than Sam.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is less than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 9. equal_less / equal_second / less

ID: `chain_basic__equal_less__equal_second__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Sam and Lee have equal numbers of coins.

**Target 1:** Alex's coin count is equal to Lee's.

**Target 2:** Alex's coin count is less than Lee's.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 10. equal_unequal / strict / greater

ID: `chain_basic__equal_unequal__strict__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex has more coins than Sam. Sam has more coins than Lee.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 11. equal_unequal / strict / less

ID: `chain_basic__equal_unequal__strict__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Lee has more coins than Sam.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 12. equal_unequal / equal_first / greater

ID: `chain_basic__equal_unequal__equal_first__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 13. equal_unequal / equal_first / less

ID: `chain_basic__equal_unequal__equal_first__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex and Sam have equal numbers of coins. Lee has more coins than Sam.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.

### 14. equal_unequal / equal_second / greater

ID: `chain_basic__equal_unequal__equal_second__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex has more coins than Sam. Sam and Lee have equal numbers of coins.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex > Lee; supports Target2.

### 15. equal_unequal / equal_second / less

ID: `chain_basic__equal_unequal__equal_second__less`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Sam and Lee have equal numbers of coins.

**Target 1:** Alex and Lee have equal numbers of coins.

**Target 2:** Alex and Lee have unequal numbers of coins.

C1: Alex = Lee; supports Target1.

C2: Alex < Lee; supports Target2.


## Determinacy

### 16. determined_undetermined / strict / greater

ID: `chain_basic__determined_undetermined__strict__greater`

**Context 1:** Alex has more coins than Sam. Sam has more coins than Lee.

**Context 2:** Alex has more coins than Sam. Lee has more coins than Sam.

**Target 1:** These facts tell us how Alex's and Lee's counts compare.

**Target 2:** These facts don't tell us how Alex's and Lee's counts compare.

C1: Alex > Lee; supports Target1.

C2: Alex can have fewer, equal or more coins than Lee; the premises do not fix the comparison; supports Target2.

### 17. determined_undetermined / equal_first / greater

ID: `chain_basic__determined_undetermined__equal_first__greater`

**Context 1:** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.

**Context 2:** Sam has more coins than Alex. Sam has more coins than Lee.

**Target 1:** These facts tell us how Alex's and Lee's counts compare.

**Target 2:** These facts don't tell us how Alex's and Lee's counts compare.

C1: Alex > Lee; supports Target1.

C2: Alex can have fewer, equal or more coins than Lee; the premises do not fix the comparison; supports Target2.

### 18. determined_undetermined / equal_second / less

ID: `chain_basic__determined_undetermined__equal_second__less`

**Context 1:** Sam has more coins than Alex. Sam and Lee have equal numbers of coins.

**Context 2:** Sam has more coins than Alex. Sam has more coins than Lee.

**Target 1:** These facts tell us how Alex's and Lee's counts compare.

**Target 2:** These facts don't tell us how Alex's and Lee's counts compare.

C1: Alex < Lee; supports Target1.

C2: Alex can have fewer, equal or more coins than Lee; the premises do not fix the comparison; supports Target2.

### 19. determined_undetermined / all_equal / equal

ID: `chain_basic__determined_undetermined__all_equal__equal`

**Context 1:** Alex and Sam have equal numbers of coins. Sam and Lee have equal numbers of coins.

**Context 2:** Alex has more coins than Sam. Lee has more coins than Sam.

**Target 1:** These facts tell us how Alex's and Lee's counts compare.

**Target 2:** These facts don't tell us how Alex's and Lee's counts compare.

C1: Alex = Lee; supports Target1.

C2: Alex can have fewer, equal or more coins than Lee; the premises do not fix the comparison; supports Target2.

