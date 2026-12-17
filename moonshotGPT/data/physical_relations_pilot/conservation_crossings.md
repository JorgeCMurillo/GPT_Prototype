# Four proposed conservation comparisons

These are draft additions for discussion. The scored benchmark is unchanged.

The 12 existing Size pairs tagged `query_switch` cover seven scenes. Each changes the measurement being asked about while keeping the physical action fixed. In all 12, the first measurement stays the same. The four proposals below each add one action that reverses which measurement stays the same. That makes it possible to test whether an answer follows both the action and the measurement.

| Existing pair | Measurements in order | Existing action | Proposed action | Result of existing action | Result of proposed action |
| --- | --- | --- | --- | --- | --- |
| S08t | Paper area remaining / desk area covered | Stack both sheets | Remove the top sheet | Same / decreases | Decreases / same |
| S08b | Tiled area / overall length | Rearrange a row into a square | Remove a full row along the long side of a wide rectangle | Same / decreases | Decreases / same |
| S11h | Clay volume / end-to-end length | Roll a ball into a rod | Add clay around the middle | Same / increases | Increases / same |
| S11m | Total cube volume / stack height | Restack a tower into a slab | Remove one of two equal-height columns | Same / decreases | Decreases / same |

## Suggested companion pairs

Each numbered context appears with its keyed outcome. The targets reuse the existing pair's wording in reverse order.

### Sheets · S08t

1. Mia removes the top sheet from two identical sheets stacked neatly on a desk, checking the total paper area remaining.  
   **That area decreases.**
2. Mia removes the top sheet from two identical sheets stacked neatly on a desk, checking the desk area covered.  
   **That area stays the same.**

### Tiles · S08b

1. Maya removes the bottom row from a wide rectangle of matching square tiles, checking the covered area.  
   **That measurement becomes smaller.**
2. Maya removes the bottom row from a wide rectangle of matching square tiles, checking the overall length.  
   **That measurement stays the same.**

### Clay · S11h

1. Leo wraps extra clay around the middle of a clay rod without extending either end, checking total volume.  
   **That measurement becomes greater.**
2. Leo wraps extra clay around the middle of a clay rod without extending either end, checking overall length.  
   **That measurement stays the same.**

### Cubes · S11m

1. Nia removes one of two equally tall columns of wooden cubes from a table, checking the remaining cubes' total volume.  
   **That measurement becomes smaller.**
2. Nia removes one of two equally tall columns of wooden cubes from a table, checking the remaining stack's height.  
   **That measurement stays the same.**

## What to check in a pilot

Score the original and its companion together. Require both directions correct on both pairs and inspect ties separately. Keep their combined weight within the existing scene. Check whether the model can solve the companions from a verb alone by comparing its answers across the two measurements for each action.

I would defer the pencil, milk and wax scenes. Holding pencil height fixed during a length change requires care about orientation. Keeping liquid depth constant while changing volume requires carefully matched containers or a stated fill level. Preserving wax surface area while changing volume is difficult to express naturally in one short action.
