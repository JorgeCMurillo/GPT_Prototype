# Area wording revisions implemented in v0.7

These reviewed revisions are active in `0.7-size-area-wording-pilot`.
The seven affected pairs are S06e, S06h, S07d, S08a, S08b, S08o and S08p.
All contexts remain within 20 words, paired context lengths differ by at most
two words, and targets remain within 12 words. The suite retains 85 pairs,
the same gold evidence and answer keys, and identical item weights.
The [v0.6 inputs](archive/v0_6_target_voice/README.md) are archived for comparison.

## Paint coverage: S06e and S06h

The previous phrase "one even coat" did not fix paint thickness across
different tabletops. State equal coat thickness directly in plain language,
keeping the diameter comparison and both target-subject perspectives.

- C1: Both flat circular tabletops get the same thickness of paint. Ana's tabletop is wider than Ben's.
- C2: Both flat circular tabletops get the same thickness of paint. Ben's tabletop is wider than Ana's.

For S06e, retain:

- T1: Ben's tabletop needs less paint for one even coat than Ana's tabletop.
- T2: Ben's tabletop needs more paint for one even coat than Ana's tabletop.

S06h retains its reversed target subject and corresponding more/less
alternatives. No additional paint target-swap pairs were added.

## Usable tray area: S07d

Exterior dimensions do not determine space inside tray rims. The implemented
wording specifies rectangular inside-bottom dimensions and directly queries
inside bottom area, avoiding an interpretation in terms of cup arrangements.

- C1: Both trays have rectangular inside bottoms of equal length and width. The blue tray is thicker than the gray tray.
- C2: Both trays have rectangular inside bottoms of equal length. The blue tray's inside bottom is narrower than the gray tray's.
- T1: Both trays have the same inside bottom area.
- T2: The blue tray has less inside bottom area.

The thickness contrast remains an irrelevant dimension. The new targets
remove an interpretation in terms of how many particular cups fit.

## Non-overlapping rearrangement: S08a and S08o

Preserving covered area requires the tiles to stay flat with no overlap in the
final square as well as in the original row.

Active (`S08a`):

- C1: Keeping matching square tiles flat with no overlap, Sam moves them all from a long row into a square.
- C2: Keeping matching square tiles flat with no overlap, Sam lays them in a long row, then removes one.
- T1: The total covered area stays the same.
- T2: The total covered area becomes smaller.

Passive counterpart (`S08o`):

- C1: Matching square tiles are moved by Sam from a long row into a square, staying flat with no overlap.
- C2: Matching square tiles are laid by Sam in a long row, staying flat with no overlap, then one is removed.
- T1: The total covered area stays the same.
- T2: The total covered area becomes smaller.

This also makes explicit an assumption in S08a, whose earlier annotation
recorded its intended ordinary reading as entailed.

## Area versus layout length: S08b and S08p

Both contexts state the same rearrangement with matching square tiles kept
flat and without overlap. Only the queried property changes. The passive
puts the agent immediately after the verb. Both forms say "a row" to keep
the complete geometric conditions and natural passive wording within the cap.

Active (`S08b`):

- C1: Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the covered area.
- C2: Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the overall length.
- T1: That measurement stays the same.
- T2: That measurement becomes smaller.

Passive counterpart (`S08p`):

- C1: Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks covered area.
- C2: Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks overall length.
- T1: That measurement stays the same.
- T2: That measurement becomes smaller.

Each context is within the 20-word cap (`S08b`: 19/19 words; `S08p`: 20/20 words).
S08b and S08p now have provisional entailed annotations, as do the revised
paint and tray pairs, because the previously missing conditions are stated.
