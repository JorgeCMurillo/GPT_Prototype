# Physical Relations review queue

**2 pairs in 2 scenes** await a decision. Variants of a scene appear together. The first flag remains visible even when the second reviewer accepts the pair.

A means strongly supported, B means an ordinary expectation, C means a plausible alternative and D means a possible error. A key disagreement records the reviewer's choice. The outcomes below follow the original key.

Enter decisions in `human_grade` and comments in `human_note` in [review_labels.csv](../review_labels.csv). Run `python -m data.physical_relations_pilot.review_queue` from the repository root to refresh this page.

The table covers the active benchmark. A human grade takes precedence over the second review, then the first. These grades leave the benchmark annotations and scoring unchanged.

| Category | A | B | C | D | Unreviewed | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 69 | 74 | 1 | 0 | 0 | 144 |
| Size | 164 | 17 | 0 | 0 | 0 | 181 |
| Support and coupling | 188 | 64 | 1 | 0 | 0 | 253 |
| All | 421 | 155 | 2 | 0 | 0 | 578 |

## Still ambiguous · 2 pairs

### Fit · coin slot · F09c

**Suggested edit**  
Specify that the coin stays upright in either orientation. Make passage or blockage the observation from one attempt.

**F09c · C → C**

- First review — An edge-first coin held horizontally also fails to fit. The angle is unspecified.
- Second review — The wording can mean that both orientations work or both fail. Say the coin is held in one unspecified orientation, with its diameter vertical when edge-first.

1. Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it can slide through.  
   **The coin is held edge-first against the slot.**
2. Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it cannot slide through.  
   **The coin is held face-first against the slot.**

### Support and coupling · trays tilt reverse · G02c

**G02c · B → C**

- First review — Sliding off places steel on top. No slide suggests steel was underneath, assuming a free upper tray would slide.
- Second review — The steel tray could stay still underneath or be held on top by a shallow rim. Lack of sliding alone leaves the order uncertain.

1. Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray slides off.  
   **The steel tray rested on the brass tray.**
2. Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray does not slide.  
   **The brass tray rested on the steel tray.**
