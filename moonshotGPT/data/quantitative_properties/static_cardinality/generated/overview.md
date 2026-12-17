# Static cardinality comparison: representative cases

All 11 authored cases are shown below. See review.md for all 192 paired rows.
All contexts have at most 20 whitespace-delimited words. Not yet evaluated or human-approved.

## coins_small_gap

explicit_cardinality / small_cardinality_gap; 48 paired variants.

Targets: **Alex has more coins than Sam.** / **Alex has fewer coins than Sam.**

Alternative wording: **Alex has a greater number of coins than Sam.** / **Alex has a smaller number of coins than Sam.**

- C1 (8 words): Alex has 8 coins. Sam has 6 coins. → Target1
- C2 (8 words): Alex has 6 coins. Sam has 8 coins. → Target2

## stickers_large_gap

explicit_cardinality / large_cardinality_gap; 48 paired variants.

Targets: **Maya has more stickers than Leo.** / **Maya has fewer stickers than Leo.**

Alternative wording: **Maya has a greater number of stickers than Leo.** / **Maya has a smaller number of stickers than Leo.**

- C1 (8 words): Maya has 12 stickers. Leo has 3 stickers. → Target1
- C2 (8 words): Maya has 3 stickers. Leo has 12 stickers. → Target2

## shells_empty_set

explicit_cardinality / empty_set_boundary; 48 paired variants.

Targets: **Nora has more shells than Omar.** / **Nora has fewer shells than Omar.**

Alternative wording: **Nora has a greater number of shells than Omar.** / **Nora has a smaller number of shells than Omar.**

- C1 (8 words): Nora has 4 shells. Omar has 0 shells. → Target1
- C2 (8 words): Nora has 0 shells. Omar has 4 shells. → Target2

## jars_lids

structural_cardinality / injective_matching; 4 paired variants.

Targets: **There are more jars than lids.** / **There are fewer jars than lids.**

Alternative wording: **There is a greater number of jars than lids.** / **There is a smaller number of jars than lids.**

- C1 (12 words): Each lid is paired with a different jar; some jars remain unpaired. → Target1
- C2 (12 words): Each jar is paired with a different lid; some lids remain unpaired. → Target2

## guests_chairs

structural_cardinality / injective_matching; 4 paired variants.

Targets: **There are more guests than chairs.** / **There are fewer guests than chairs.**

Alternative wording: **There is a greater number of guests than chairs.** / **There is a smaller number of guests than chairs.**

- C1 (11 words): Every chair seats a different guest; some guests have no chair. → Target1
- C2 (10 words): Every guest has a separate chair; some chairs are unoccupied. → Target2

## coats_hooks

structural_cardinality / injective_matching; 4 paired variants.

Targets: **There are more coats than hooks.** / **There are fewer coats than hooks.**

Alternative wording: **There is a greater number of coats than hooks.** / **There is a smaller number of coats than hooks.**

- C1 (10 words): Each hook holds a different coat; some coats remain unhooked. → Target1
- C2 (11 words): Each coat hangs from a different hook; some hooks remain unused. → Target2

## envelopes_stamps

structural_cardinality / injective_matching; 4 paired variants.

Targets: **There are more envelopes than stamps.** / **There are fewer envelopes than stamps.**

Alternative wording: **There is a greater number of envelopes than stamps.** / **There is a smaller number of envelopes than stamps.**

- C1 (10 words): Stamps each mark a distinct envelope, with some envelopes unstamped. → Target1
- C2 (10 words): Envelopes each bear one distinct stamp, leaving some stamps unused. → Target2

## cartons_marbles

structural_cardinality / equal_capacity_occupancy; 8 paired variants.

Targets: **Carton A holds more marbles than carton B.** / **Carton A holds fewer marbles than carton B.**

Alternative wording: **Carton A holds a greater number of marbles than carton B.** / **Carton A holds a smaller number of marbles than carton B.**

- C1 (20 words): Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only B has empty slots. → Target1
- C2 (20 words): Cartons A and B have equally many slots. All marbles occupy slots, one per slot; only A has empty slots. → Target2

## trays_pencils

structural_cardinality / equal_capacity_occupancy; 8 paired variants.

Targets: **Tray A holds more pencils than tray B.** / **Tray A holds fewer pencils than tray B.**

Alternative wording: **Tray A holds a greater number of pencils than tray B.** / **Tray A holds a smaller number of pencils than tray B.**

- C1 (20 words): Trays A and B have equal slot counts. All pencils sit one per slot: A is full, B has gaps. → Target1
- C2 (20 words): Trays A and B have equal slot counts. All pencils sit one per slot: B is full, A has gaps. → Target2

## sheets_cards

structural_cardinality / equal_capacity_occupancy; 8 paired variants.

Targets: **Sheet A holds more cards than sheet B.** / **Sheet A holds fewer cards than sheet B.**

Alternative wording: **Sheet A holds a greater number of cards than sheet B.** / **Sheet A holds a smaller number of cards than sheet B.**

- C1 (20 words): Sheets A and B have matching slot counts. Cards sit one per slot, with A full and B partly filled. → Target1
- C2 (20 words): Sheets A and B have matching slot counts. Cards sit one per slot, with B full and A partly filled. → Target2

## parking_rows_cars

structural_cardinality / equal_capacity_occupancy; 8 paired variants.

Targets: **Row A holds more cars than row B.** / **Row A holds fewer cars than row B.**

Alternative wording: **Row A holds a greater number of cars than row B.** / **Row A holds a smaller number of cars than row B.**

- C1 (19 words): Rows A and B have equally many spaces. All cars park one per space; only B has empty spaces. → Target1
- C2 (19 words): Rows A and B have equally many spaces. All cars park one per space; only A has empty spaces. → Target2

