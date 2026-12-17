# Temporal relations pilot, v0.1

Small authored pilot for reviewing temporal scenario design before expansion or model evaluation.
Start with [the complete example review](generated/review.md). Every context, expected target,
and programmatic arithmetic or logical check is shown there.

There are **30 binary context pairs (60 contexts)** across the three foundational temporal
categories (`chronology_order`, `duration_timescale`, `interval_overlap`) plus **3 separate
three-way boundary sets (9 contexts)**. All items are pending user review. No models have been
evaluated. All examples are newly authored; the EWoK-format export (`pairs.jsonl` / `pairs.csv`)
is a compatibility view, not an addition to the official EWoK dataset.

## Scenario coverage

| Category | Family | Pairs | Periodicity / Evidence | Cases |
| --- | --- | ---: | --- | --- |
| `chronology_order` (`before` / `after`) | `static_order_nonperiodic` | 3 | nonperiodic, numeric | Same-meridiem AM baseline, 12-hour AM/PM meridian crossing (`11:00 AM` vs `1:00 PM`), strictly linear calendar years (`2018` vs `2022`) |
| `chronology_order` (`before` / `after`) | `static_order_periodic` | 4 | periodic anchored & frame contrast | Overnight midnight wrap (`11:00 PM` vs `1:00 AM`), Friday–Tuesday week wrap (`Saturday` vs `Monday`), winter year wrap (`December` vs `February`), and same-months linear-vs-periodic frame contrast (`February` vs `November` in Jan–Dec vs Oct–Apr) |
| `chronology_order` (`before` / `after`) | `schedule_updates` | 5 | nonperiodic, numeric | Target crosses reference, reference crosses target, delay without crossing (blocks `delayed -> after`), equal-delay invariance control, both swap |
| `chronology_order` (`before` / `after`) | `relational_inversion` | 1 | nonperiodic, nonnumeric | Argument-swapped anti-echoing (`after` in context entails `before` in target) |
| `chronology_order` (`before` / `after`) | `comparison_chain` | 1 | nonperiodic, nonnumeric | Two-step transitivity with mixed non-iconic connectives |
| `chronology_order` (`before` / `after`) | `indirect_order_cue` | 2 | nonperiodic, nonnumeric | Arrival presence (`already sitting`) and physical trace (`fresh footprints`) with zero `before`/`after` in context |
| `duration_timescale` (`longer` / `shorter`) | `explicit_duration` | 2 | nonperiodic, numeric | Same-unit minutes baseline; mixed units (`2 hours` vs `90 minutes`, opposing raw numerals) |
| `duration_timescale` (`longer` / `shorter`) | `clock_interval_duration` | 2 | nonperiodic & midnight wrap, numeric | Daytime start–end interval subtraction; overnight midnight-wrap interval subtraction |
| `duration_timescale` (`longer` / `shorter`) | `duration_updates` | 2 | nonperiodic, numeric | Extension without crossing (blocks `extended -> longer`); equal window-shift invariance control |
| `duration_timescale` (`longer` / `shorter`) | `interval_containment_duration` | 2 | nonperiodic, nonnumeric | Synchronized start (analog of one-to-one matching) and strict interval containment |
| `interval_overlap` (`during` / `after`) | `static_window_overlap` | 2 | nonperiodic & midnight wrap, numeric | Daytime window containment vs post-window; overnight midnight-wrap window |
| `interval_overlap` (`during` / `after`) | `overlap_updates` | 2 | nonperiodic, numeric | Point event moved across span end; span end extended/shortened across stationary point |
| `interval_overlap` (`during` / `after`) | `nonnumeric_boundaries` | 2 | nonperiodic, nonnumeric | Exact same-word-bag clause sequence swap; `before`-only boundary constraints (zero `during`/`after` in context) |

## Periodic versus non-periodic time

Ordering on a pure cycle (hours of the day, days of the week, months of the year) is ill-posed
without a reference window. Every periodic case therefore specifies a contiguous anchor span
(e.g., *an overnight shift from 10:00 PM to 4:00 AM*, *a five-day trip from Friday through
Tuesday*, or *one winter season running from November through March*), and gold labels are
computed via modular offset from that anchor: `(value - anchor) mod cycle_len`.

Two designs specifically probe whether a model distinguishes periodic wrap-around from raw
linear ordering:
1. **Intra-cycle wrap pairs** (`midnight_wrap`, `week_wrap`, `year_wrap`, plus midnight-wrap
   duration and overlap) where the chronologically earlier event has a *larger* raw clock/calendar
   index than the later event.
2. **Frame contrast** (`order_periodic_vs_linear_frame`), where the exact same events and months
   (`February` and `November`) yield `before` under a January–December calendar year and `after`
   under an October–April winter season.

## Three-way boundary diagnostics

These cases must not be pooled into a forced binary evaluator:

| Set | Category | Manipulation | Outcomes |
| --- | --- | --- | --- |
| `boundary_order_reschedule` | `chronology_order` | Delay quiz (10:00 AM) by 1, 2, or 3 hours vs lab at 12:00 PM | `before`, `same_time`, `after` |
| `boundary_duration_extend` | `duration_timescale` | Extend debate (40 min) by 10, 20, or 30 min vs panel at 60 min | `shorter`, `equal`, `longer` |
| `boundary_interval_point` | `interval_overlap` | Place bell at 1:30 PM, 3:00 PM, or 4:30 PM vs class 2:00–4:00 PM | `before`, `during`, `after` |

## Target symmetry and anti-shortcut checks

- Every binary pair uses a single-word contrasting target (`before`/`after`, `longer`/`shorter`,
  `during`/`after`) with identical word count across `Target1` and `Target2`.
- Non-crossing update families (`order_update_delay_without_crossing`,
  `duration_update_extend_without_crossing`, `overlap_update_point_rescheduled`) keep update
  direction constant across opposing answers.
- Invariance controls (`order_update_both_shift_preserve`,
  `duration_update_window_shift_preserve`) apply uniform shifts that preserve order or duration.
- Anti-echoing and indirect controls (`order_nonnumeric_inversion`, `order_indirect_*`,
  `overlap_nonnumeric_*`) ensure lexical copying from context fails or is unavailable.

## Files and regeneration

- [generate.py](generate.py): authored scenarios, programmatic temporal gold execution, and exports.
- [test_generate.py](test_generate.py): unit tests for linear/cyclic arithmetic, graph closure, and anti-shortcut invariants.
- [generated/review.md](generated/review.md): every example with expected target and gold check.
- [generated/pairs.csv](generated/pairs.csv) & [generated/pairs.jsonl](generated/pairs.jsonl): EWoK-style `Context1`/`Context2` and `Target1`/`Target2` pairs.
- [generated/probes.jsonl](generated/probes.jsonl): 60 individual binary contexts.
- [generated/boundary_probes.jsonl](generated/boundary_probes.jsonl): 9 three-choice boundary contexts.
- [generated/scenarios.jsonl](generated/scenarios.jsonl): all 33 structured scenarios.
- [generated/manifest.json](generated/manifest.json): counts, validation status, and SHA-256 hashes.

Regenerate and test from this directory (Python 3 standard library only):

```bash
python3 generate.py
python3 -m unittest discover -s . -p 'test_generate.py' -v
```
