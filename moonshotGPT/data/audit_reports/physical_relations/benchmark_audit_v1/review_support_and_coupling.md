# Shortcut review for support_and_coupling

These tables include only pairs with at least one decisive judgment. A mixed result means one direction was correct and one was wrong. Partial results have one tie or unavailable judgment.

## Completion Choice

| Rule | Both correct | Both wrong | Mixed | Partial |
|---|---:|---:|---:|---:|
| first_mention | 32 | 36 | 13 | 0 |
| last_mention | 39 | 33 | 9 | 0 |
| entity_order | 15 | 15 | 0 | 0 |
| unigram_overlap | 1 | 4 | 40 | 5 |
| bigram_overlap | 4 | 8 | 8 | 2 |
| negation_match | 0 | 0 | 16 | 0 |
| comparative_match | 0 | 0 | 0 | 0 |
| smaller_number | 0 | 0 | 0 | 0 |
| nearest_verb | 16 | 27 | 6 | 10 |
| subject_overlap | 5 | 13 | 7 | 4 |
| final_clause | 8 | 10 | 13 | 7 |
| adjective_outcome | 4 | 0 | 12 | 6 |
| shorter_text | 0 | 0 | 29 | 0 |
| verb_in_sentence | 13 | 23 | 6 | 10 |
| logistic | 42 | 33 | 85 | 4 |
| tree | 31 | 30 | 15 | 7 |

### first_mention

**Both correct**  G02e, G03f, G06b, G06e, A01f, A03f, A05c, A05g, A06a, A07b, A08c, A09a, A10a, A10b, A10d, A12a, A12b, B04a, B04b, B04e, B05b, B07a, B07b, B07c, B10a, B10b, B11a, C01h, C04g, C07c, C07d, C08c

**Both wrong**  G02b, G06c, G06h, A02e, A02f, A02g, A03b, A04c, A04d, A05a, A06e, A08b, A09c, A10c, A10f, A11a, A11c, A12d, A12e, B04c, B05f, B07d, B07e, B07g, B10c, B10d, B11b, B11c, B11d, C01g, C02f, C04f, C04h, C07a, C07b, C08f

**Mixed**  G01c, G01e, G01h, G02c, G04b, G05a, G05b, G05c, G05d, G05e, G06g, C06b, C06c

### last_mention

**Both correct**  G01h, G02b, G04b, G05b, G06c, G06h, A02e, A02f, A02g, A03b, A04c, A04d, A05a, A06e, A08b, A09c, A10c, A10f, A11a, A11c, A12d, A12e, B04c, B05f, B07d, B07e, B07g, B10c, B10d, B11b, B11c, B11d, C01g, C02f, C04f, C04h, C07a, C07b, C08f

**Both wrong**  G01c, G02e, G03f, G06b, G06e, A01f, A03f, A05c, A05g, A06a, A07b, A08c, A09a, A10a, A10b, A10d, A12a, A12b, B04a, B04b, B04e, B05b, B07a, B07b, B07c, B10a, B10b, B11a, C01h, C04g, C07c, C07d, C08c

**Mixed**  G01e, G02c, G05a, G05c, G05d, G05e, G06g, C06b, C06c

### entity_order

**Both correct**  G01c, G02e, G03f, G06e, A01f, A05g, B04a, B04b, B04e, B07a, B07b, B07c, B10a, B11a, C07d

**Both wrong**  G01h, G02b, A02e, A02f, A02g, A11c, B04c, B07d, B07e, B07g, B10c, B11c, C02f, C04h, C07a

### unigram_overlap

**Both correct**  B05e

**Both wrong**  B05a, B05c, B05d, B09b

**Mixed**  G01b, G01f, G01g, G01i, G03a, G03c, G03g, G04c, G04d, G04f, G04i, A01b, A01g, A01h, A03a, A03c, A04e, A05d, A05f, A08a, A08d, A08f, A11d, B03a, B03b, B03c, B03d, B03e, B03f, B09a, B09c, B09d, C02b, C02c, C02d, C03b, C05e, C06a, C06d, C09c

**Partial**  A04a, A04b, A05b, A11b, B06f

### bigram_overlap

**Both correct**  G04b, G05b, A03f, B05e

**Both wrong**  G01f, G01i, A03b, B05a, B05c, B05d, B11b, B11d

**Mixed**  G01b, G01g, G03a, G03c, G03g, G06g, C06a, C06d

**Partial**  A08a, A08f

### negation_match

**Mixed**  G02d, G03e, G04g, G06d, A02d, A04e, A05e, A11d, B01e, B02d, B06e, B08d, C01e, C03c, C04e, C08d

### nearest_verb

**Both correct**  G05b, G06h, A03f, A05a, A08c, A10f, B04b, B07a, B07b, B07c, B10d, B11a, B11b, B11d, C04g, C08f

**Both wrong**  G06b, G06c, G06e, A01f, A02e, A02f, A02g, A03b, A05g, A10a, A11a, A11c, A12a, A12b, A12d, A12e, B04a, B04c, B04e, B07d, B07e, B07g, B10b, B11c, C04f, C04h, C08c

**Mixed**  G05a, G05c, G05d, G05e, C06b, C06c

**Partial**  G01e, G02c, G04b, G06g, A04c, A04d, B05b, B05f, C07b, C07c

### subject_overlap

**Both correct**  G02b, A03f, A10f, B04a, B04e

**Both wrong**  G02e, G03f, A03b, A10a, A10c, A10d, A11a, A11c, A12a, A12b, A12d, A12e, B05c

**Mixed**  G01e, G01g, G02c, C06a, C06b, C06c, C06d

**Partial**  B11b, B11d, C07b, C07c

### final_clause

**Both correct**  G04b, G05b, A05a, A06e, B05e, B05f, C04f, C08f

**Both wrong**  A05c, A06a, A07b, A10b, B05a, B05b, B05c, B05d, C04g, C08c

**Mixed**  G06g, A01h, A03a, A03c, A03e, A04a, A04b, A04e, A11b, A11d, C02a, C02c, C05e

**Partial**  G01b, G01f, G01g, G01i, B06f, C06a, C06d

### adjective_outcome

**Both correct**  A02a, A02c, C09a, C09b

**Mixed**  G04c, G04d, G04g, G06a, G06d, G06f, A12c, C05a, C05d, C05e, C07e, C09d

**Partial**  A01a, A04a, A04b, A04e, B02f, C09c

### shorter_text

**Mixed**  G02d, G03a, G03c, G03e, G04g, G06d, A01c, A01e, A01h, A02d, A04e, A05e, A06c, A08d, A08e, A11d, B01e, B02d, B06e, B08d, C01e, C02a, C02c, C03b, C03c, C04e, C05e, C08d, C09c

### verb_in_sentence

**Both correct**  G06h, A03f, A05a, A08c, A10f, B04b, B07a, B07b, B07c, B10d, B11a, C04g, C08f

**Both wrong**  G06b, G06c, G06e, A01f, A02e, A02f, A02g, A03b, A05g, A10a, A11a, A11c, A12a, A12b, B04c, B07d, B07e, B07g, B10b, B11c, C04f, C04h, C08c

**Mixed**  G05a, G05c, G05d, G05e, C06b, C06c

**Partial**  G01e, G02c, G04b, G06g, A04c, A04d, B05b, B05f, C07b, C07c

### logistic

**Both correct**  G02e, G03f, G06c, G06e, G06h, A02a, A02c, A02e, A03b, A05g, A06a, A08b, A09c, A10a, A10c, A10d, A11a, A11c, A12a, A12b, A12d, A12e, B04c, B05a, B05b, B05c, B05d, B07a, B07b, B07d, B09b, B10b, B10c, B11c, C01g, C04f, C04h, C07a, C07b, C08c, C09a, C09b

**Both wrong**  G02b, G06b, A01f, A02f, A02g, A03f, A04c, A04d, A05a, A05c, A06e, A07b, A08c, A09a, A10b, A10f, B04a, B04b, B04e, B05e, B05f, B07c, B07e, B07g, B10a, B10d, B11a, C01h, C02f, C04g, C07c, C07d, C08f

**Mixed**  G01b, G01c, G01e, G01f, G01g, G01h, G01i, G02c, G02d, G03a, G03c, G03e, G03g, G04b, G04c, G04d, G04f, G04g, G04i, G05a, G05b, G05c, G05d, G05e, G06a, G06d, G06f, G06g, A01b, A01c, A01e, A01g, A01h, A02d, A03a, A03c, A03e, A04a, A04b, A04e, A05d, A05e, A05f, A06c, A08a, A08d, A08e, A08f, A11b, A11d, A12c, B01e, B02d, B03a, B03b, B03c, B03d, B03e, B03f, B06e, B08d, B09a, B09c, B09d, B11b, B11d, C01e, C02a, C02b, C02c, C02d, C03b, C03c, C04e, C05a, C05d, C05e, C06a, C06b, C06c, C06d, C07e, C08d, C09c, C09d

**Partial**  A01a, A05b, B02f, B06f

### tree

**Both correct**  G02e, G06c, G06h, A02e, A02f, A02g, A03b, A06a, A10a, A10c, A11a, A11c, A12a, A12b, A12d, A12e, B04c, B05c, B07d, B07e, B07g, B10b, B10c, B11c, C01g, C02f, C04g, C04h, C07a, C07b, C08c

**Both wrong**  G01e, G02b, G03f, G05b, G06b, G06e, A01f, A03f, A05c, A06e, A07b, A10b, A10d, A10f, B04a, B04b, B04e, B07a, B07b, B07c, B10a, B10d, B11a, B11b, B11d, C01h, C04f, C07c, C07d, C08f

**Mixed**  G01g, G02c, G04b, G05a, G05c, G05d, G05e, A01h, A03a, A03c, A12c, C06a, C06b, C06c, C06d

**Partial**  A04a, A04b, A04c, A04d, A04e, B02f, C09c

## Context Sensitivity

| Rule | Both correct | Both wrong | Mixed | Partial |
|---|---:|---:|---:|---:|
| first_mention | 32 | 36 | 0 | 0 |
| last_mention | 39 | 33 | 0 | 0 |
| entity_order | 15 | 15 | 0 | 0 |
| unigram_overlap | 1 | 4 | 5 | 8 |
| bigram_overlap | 4 | 12 | 4 | 2 |
| negation_match | 0 | 0 | 16 | 0 |
| comparative_match | 0 | 0 | 0 | 0 |
| smaller_number | 0 | 0 | 0 | 0 |
| nearest_verb | 16 | 27 | 0 | 10 |
| subject_overlap | 5 | 13 | 11 | 4 |
| final_clause | 8 | 10 | 11 | 7 |
| adjective_outcome | 0 | 0 | 0 | 10 |
| shorter_text | 0 | 0 | 62 | 0 |
| verb_in_sentence | 13 | 23 | 0 | 10 |
| logistic | 44 | 39 | 73 | 8 |
| tree | 21 | 19 | 16 | 5 |

### first_mention

**Both correct**  G02e, G03f, G06b, G06e, A01f, A03f, A05c, A05g, A06a, A07b, A08c, A09a, A10a, A10b, A10d, A12a, A12b, B04a, B04b, B04e, B05b, B07a, B07b, B07c, B10a, B10b, B11a, C01h, C04g, C07c, C07d, C08c

**Both wrong**  G02b, G06c, G06h, A02e, A02f, A02g, A03b, A04c, A04d, A05a, A06e, A08b, A09c, A10c, A10f, A11a, A11c, A12d, A12e, B04c, B05f, B07d, B07e, B07g, B10c, B10d, B11b, B11c, B11d, C01g, C02f, C04f, C04h, C07a, C07b, C08f

### last_mention

**Both correct**  G01h, G02b, G04b, G05b, G06c, G06h, A02e, A02f, A02g, A03b, A04c, A04d, A05a, A06e, A08b, A09c, A10c, A10f, A11a, A11c, A12d, A12e, B04c, B05f, B07d, B07e, B07g, B10c, B10d, B11b, B11c, B11d, C01g, C02f, C04f, C04h, C07a, C07b, C08f

**Both wrong**  G01c, G02e, G03f, G06b, G06e, A01f, A03f, A05c, A05g, A06a, A07b, A08c, A09a, A10a, A10b, A10d, A12a, A12b, B04a, B04b, B04e, B05b, B07a, B07b, B07c, B10a, B10b, B11a, C01h, C04g, C07c, C07d, C08c

### entity_order

**Both correct**  G01c, G02e, G03f, G06e, A01f, A05g, B04a, B04b, B04e, B07a, B07b, B07c, B10a, B11a, C07d

**Both wrong**  G01h, G02b, A02e, A02f, A02g, A11c, B04c, B07d, B07e, B07g, B10c, B11c, C02f, C04h, C07a

### unigram_overlap

**Both correct**  B05e

**Both wrong**  B05a, B05c, B05d, B09b

**Mixed**  G07a, G07c, G07d, C01d, C06b

**Partial**  G03g, A04a, A04b, A05b, A08a, A08f, A11b, B06f

### bigram_overlap

**Both correct**  G04b, G05b, A03f, B05e

**Both wrong**  G01b, G01f, G01g, G01i, A03b, B05a, B05c, B05d, B11b, B11d, C06a, C06d

**Mixed**  A03c, A11b, A11d, C04b

**Partial**  A08a, A08f

### negation_match

**Mixed**  G01e, G02c, G03d, G06g, A01e, A03e, A05d, A06d, B01d, B03c, B06d, B09c, C01d, C02d, C04d, C06c

### nearest_verb

**Both correct**  G05b, G06h, A03f, A05a, A08c, A10f, B04b, B07a, B07b, B07c, B10d, B11a, B11b, B11d, C04g, C08f

**Both wrong**  G06b, G06c, G06e, A01f, A02e, A02f, A02g, A03b, A05g, A10a, A11a, A11c, A12a, A12b, A12d, A12e, B04a, B04c, B04e, B07d, B07e, B07g, B10b, B11c, C04f, C04h, C08c

**Partial**  G01e, G02c, G04b, G06g, A04c, A04d, B05b, B05f, C07b, C07c

### subject_overlap

**Both correct**  G02b, A03f, A10f, B04a, B04e

**Both wrong**  G02e, G03f, A03b, A10a, A10c, A10d, A11a, A11c, A12a, A12b, A12d, A12e, B05c

**Mixed**  G01d, G01g, A03a, A03c, A03d, A10e, A12c, B03c, B04d, C01d, C07e

**Partial**  B11b, B11d, C07b, C07c

### final_clause

**Both correct**  G04b, G05b, A05a, A06e, B05e, B05f, C04f, C08f

**Both wrong**  A05c, A06a, A07b, A10b, B05a, B05b, B05c, B05d, C04g, C08c

**Mixed**  G07a, G07c, G07d, A05f, B07f, C01b, C01d, C04b, C04i, C06b, C08g

**Partial**  G01b, G01f, G01g, G01i, B06f, C06a, C06d

### adjective_outcome

**Partial**  A01a, A02a, A02c, A04a, A04b, A04e, B02f, C09a, C09b, C09c

### shorter_text

**Mixed**  G01b, G01e, G01g, G02c, G03a, G03b, G03c, G03d, G03e, G03g, G06g, G07a, G07c, G07d, A01c, A03a, A03d, A03e, A05d, A06b, A06c, A06d, A11b, A11d, B01a, B01c, B01d, B01e, B01f, B02a, B02b, B02c, B02d, B02e, B02f, B03c, B06d, B08a, B08b, B08c, B08d, B08e, B09c, C01d, C02a, C02c, C02d, C02e, C03a, C03c, C03d, C04d, C05a, C05d, C05e, C06a, C06b, C06c, C06d, C09a, C09b, C09c

### verb_in_sentence

**Both correct**  G06h, A03f, A05a, A08c, A10f, B04b, B07a, B07b, B07c, B10d, B11a, C04g, C08f

**Both wrong**  G06b, G06c, G06e, A01f, A02e, A02f, A02g, A03b, A05g, A10a, A11a, A11c, A12a, A12b, B04c, B07d, B07e, B07g, B10b, B11c, C04f, C04h, C08c

**Partial**  G01e, G02c, G04b, G06g, A04c, A04d, B05b, B05f, C07b, C07c

### logistic

**Both correct**  G01f, G01h, G01i, G02e, G03f, G04b, G05b, G06c, G06e, G06h, A02e, A03b, A05g, A06a, A08b, A09c, A10a, A10c, A10d, A11a, A11c, A12a, A12b, A12d, A12e, B04c, B05a, B05b, B05c, B05d, B07a, B07b, B07d, B10b, B10c, B11c, C01g, C04f, C04h, C07b, C07d, C08c, C09a, C09b

**Both wrong**  G01c, G01e, G02b, G02c, G03g, G06b, A01f, A02f, A02g, A03f, A04c, A04d, A05a, A05c, A06e, A07b, A08c, A09a, A10b, A10f, B04a, B04b, B04e, B05e, B05f, B07c, B07e, B07g, B09b, B10a, B10d, B11a, C01h, C02f, C04g, C07a, C07c, C08f, C09c

**Mixed**  G01b, G01d, G01g, G03a, G03b, G03c, G03d, G03e, G06g, G07a, G07c, G07d, A01c, A01e, A03a, A03c, A03d, A03e, A04a, A04b, A05d, A05f, A06b, A06c, A06d, A10e, A11b, A11d, A12c, B01a, B01c, B01d, B01e, B01f, B02a, B02b, B02c, B02d, B02e, B02f, B03c, B04d, B06d, B07f, B08a, B08b, B08c, B08d, B08e, B09c, B11b, B11d, C01b, C01d, C02a, C02c, C02d, C02e, C03a, C03c, C03d, C04b, C04d, C04i, C05a, C05d, C05e, C06a, C06b, C06c, C06d, C07e, C08g

**Partial**  A01a, A02a, A02c, A04e, A05b, A08a, A08f, B06f

### tree

**Both correct**  G02e, A03b, A06a, A09c, A11a, A11c, A12a, A12b, A12d, A12e, B05a, B05b, B05c, B05d, B07d, B10b, B10c, B11c, C04g, C04h, C08c

**Both wrong**  G02b, G05b, A01f, A03f, A05g, A06e, A09a, B04a, B04e, B05e, B05f, B07c, B10a, B10d, B11a, B11b, B11d, C04f, C08f

**Mixed**  G01d, G01g, G04b, G07a, G07c, G07d, A03c, A11b, A11d, A12c, B03c, B04d, C01d, C04i, C06b, C08g

**Partial**  G01e, A04c, A04d, A08a, A08f
