# Temporal relations pilot: complete review

Version 0.1. Authored pilot; all examples await user review. No models have been evaluated.

30 binary pairs (60 contexts) across 3 core categories (`chronology_order`, `duration_timescale`, `interval_overlap`), followed by 3 three-way boundary sets (9 contexts).

## order_static_same_day_am

**Category:** `chronology_order` · **Family:** `static_order_nonperiodic` / `same_meridiem`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Calibration baseline: explicit same-meridiem clock times on one day.

**Expected: `before`**

On Tuesday morning, the lecture starts at 9:00 AM and the workshop starts at 11:00 AM.

→ The lecture happens before the workshop.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 540, "B": 660}, "events": [], "final": {"A": 540, "B": 660}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": -120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On Tuesday morning, the lecture starts at 11:00 AM and the workshop starts at 9:00 AM.

→ The lecture happens after the workshop.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 660, "B": 540}, "events": [], "final": {"A": 660, "B": 540}, "span_anchor": null, "cycle_len": null, "initial_gap": 120, "final_gap": 120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

## order_static_ampm_meridian

**Category:** `chronology_order` · **Family:** `static_order_nonperiodic` / `meridian_crossing`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Tests 12-hour AM/PM crossing where raw hour numbers (11 vs 1) oppose true chronological order.

**Expected: `before`**

On the same day, the meeting starts at 11:00 AM and the briefing starts at 1:00 PM.

→ The meeting happens before the briefing.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 660, "B": 780}, "events": [], "final": {"A": 660, "B": 780}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": -120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On the same day, the meeting starts at 1:00 PM and the briefing starts at 11:00 AM.

→ The meeting happens after the briefing.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 780, "B": 660}, "events": [], "final": {"A": 780, "B": 660}, "span_anchor": null, "cycle_len": null, "initial_gap": 120, "final_gap": 120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

## order_static_linear_years

**Category:** `chronology_order` · **Family:** `static_order_nonperiodic` / `linear_years`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Strictly non-periodic linear timeline using calendar years.

**Expected: `before`**

In the city records, the bridge opened in 2018 and the museum opened in 2022.

→ The bridge opened before the museum.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 2018, "B": 2022}, "events": [], "final": {"A": 2018, "B": 2022}, "span_anchor": null, "cycle_len": null, "initial_gap": -4, "final_gap": -4, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

In the city records, the bridge opened in 2022 and the museum opened in 2018.

→ The bridge opened after the museum.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 2022, "B": 2018}, "events": [], "final": {"A": 2022, "B": 2018}, "span_anchor": null, "cycle_len": null, "initial_gap": 4, "final_gap": 4, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

## order_periodic_midnight_wrap

**Category:** `chronology_order` · **Family:** `static_order_periodic` / `midnight_wrap`
**Evidence:** `numeric` · **Periodicity:** `periodic_anchored`
**Purpose:** Periodic 24-hour clock wrap across midnight within an explicitly anchored overnight shift.

**Expected: `before`**

During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 11:00 PM and the delivery happens at 1:00 AM.

→ The inspection happens before the delivery.

Check: `anchored_cyclic_arithmetic`; {"relation": "before", "initial": {"A": 1380, "B": 60}, "events": [], "final": {"A": 60, "B": 180}, "span_anchor": 1320, "cycle_len": 1440, "initial_gap": -120, "final_gap": -120, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

**Expected: `after`**

During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 1:00 AM and the delivery happens at 11:00 PM.

→ The inspection happens after the delivery.

Check: `anchored_cyclic_arithmetic`; {"relation": "after", "initial": {"A": 60, "B": 1380}, "events": [], "final": {"A": 180, "B": 60}, "span_anchor": 1320, "cycle_len": 1440, "initial_gap": 120, "final_gap": 120, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

## order_periodic_week_wrap

**Category:** `chronology_order` · **Family:** `static_order_periodic` / `week_wrap`
**Evidence:** `nonnumeric` · **Periodicity:** `periodic_anchored`
**Purpose:** Periodic 7-day week wrap across Sunday/Monday within an explicitly anchored Friday-to-Tuesday span.

**Expected: `before`**

During one five-day trip running from Friday through Tuesday, the hike happens on Saturday and the boat ride happens on Monday.

→ The hike happens before the boat ride.

Check: `anchored_cyclic_arithmetic`; {"relation": "before", "initial": {"A": 5, "B": 0}, "events": [], "final": {"A": 1, "B": 3}, "span_anchor": 4, "cycle_len": 7, "initial_gap": -2, "final_gap": -2, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

**Expected: `after`**

During one five-day trip running from Friday through Tuesday, the hike happens on Monday and the boat ride happens on Saturday.

→ The hike happens after the boat ride.

Check: `anchored_cyclic_arithmetic`; {"relation": "after", "initial": {"A": 0, "B": 5}, "events": [], "final": {"A": 3, "B": 1}, "span_anchor": 4, "cycle_len": 7, "initial_gap": 2, "final_gap": 2, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

## order_periodic_year_wrap

**Category:** `chronology_order` · **Family:** `static_order_periodic` / `year_wrap`
**Evidence:** `nonnumeric` · **Periodicity:** `periodic_anchored`
**Purpose:** Periodic 12-month cycle wrap across December/January within an anchored winter season.

**Expected: `before`**

During one winter season running from November through March, the concert happens in December and the exhibit happens in February.

→ The concert happens before the exhibit.

Check: `anchored_cyclic_arithmetic`; {"relation": "before", "initial": {"A": 11, "B": 1}, "events": [], "final": {"A": 1, "B": 3}, "span_anchor": 10, "cycle_len": 12, "initial_gap": -2, "final_gap": -2, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

**Expected: `after`**

During one winter season running from November through March, the concert happens in February and the exhibit happens in December.

→ The concert happens after the exhibit.

Check: `anchored_cyclic_arithmetic`; {"relation": "after", "initial": {"A": 1, "B": 11}, "events": [], "final": {"A": 3, "B": 1}, "span_anchor": 10, "cycle_len": 12, "initial_gap": 2, "final_gap": 2, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

## order_periodic_vs_linear_frame

**Category:** `chronology_order` · **Family:** `static_order_periodic` / `frame_contrast`
**Evidence:** `nonnumeric` · **Periodicity:** `periodic_vs_nonperiodic`
**Purpose:** Direct contrast keeping months and events identical while changing only the cycle anchor (calendar year vs winter wrap).

**Expected: `before`**

Within a single calendar year from January through December, the market is held in February and the parade is held in November.

→ The market happens before the parade.

Check: `anchored_cyclic_arithmetic`; {"relation": "before", "initial": {"A": 1, "B": 10}, "events": [], "final": {"A": 1, "B": 10}, "span_anchor": 0, "cycle_len": 12, "initial_gap": -9, "final_gap": -9, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

**Expected: `after`**

During one winter season running from October through April, the market is held in February and the parade is held in November.

→ The market happens after the parade.

Check: `anchored_cyclic_arithmetic`; {"relation": "after", "initial": {"A": 1, "B": 10}, "events": [], "final": {"A": 4, "B": 1}, "span_anchor": 9, "cycle_len": 12, "initial_gap": 3, "final_gap": 3, "transition": "same_gap", "basis": "anchored_cyclic_arithmetic"}

## order_update_target_crosses

**Category:** `chronology_order` · **Family:** `schedule_updates` / `target_crosses`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Target event is rescheduled across a fixed reference event.

**Expected: `before`**

On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 3:00 PM to 9:00 AM.

→ The checkup now happens before lunch.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 900, "B": 720}, "events": [{"op": "move_to", "event": "A", "time": 540}], "final": {"A": 540, "B": 720}, "span_anchor": null, "cycle_len": null, "initial_gap": 180, "final_gap": -180, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 9:00 AM to 3:00 PM.

→ The checkup now happens after lunch.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 540, "B": 720}, "events": [{"op": "move_to", "event": "A", "time": 900}], "final": {"A": 900, "B": 720}, "span_anchor": null, "cycle_len": null, "initial_gap": -180, "final_gap": 180, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

## order_update_reference_crosses

**Category:** `chronology_order` · **Family:** `schedule_updates` / `reference_crosses`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Reference event is rescheduled across a fixed target event.

**Expected: `before`**

On Thursday, the rehearsal stays at 12:00 PM. The speech is moved from 9:00 AM to 3:00 PM.

→ The rehearsal now happens before the speech.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 720, "B": 540}, "events": [{"op": "move_to", "event": "B", "time": 900}], "final": {"A": 720, "B": 900}, "span_anchor": null, "cycle_len": null, "initial_gap": 180, "final_gap": -180, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On Thursday, the rehearsal stays at 12:00 PM. The speech is moved from 3:00 PM to 9:00 AM.

→ The rehearsal now happens after the speech.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 720, "B": 900}, "events": [{"op": "move_to", "event": "B", "time": 540}], "final": {"A": 720, "B": 540}, "span_anchor": null, "cycle_len": null, "initial_gap": -180, "final_gap": 180, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

## order_update_delay_without_crossing

**Category:** `chronology_order` · **Family:** `schedule_updates` / `shift_without_crossing`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Blocks 'delayed -> after' heuristic: both contexts delay the quiz by 2 hours without crossing the lab.

**Expected: `before`**

On Monday, the quiz starts at 9:00 AM and is delayed by 2 hours. The lab stays at 1:00 PM.

→ The quiz now happens before the lab.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 540, "B": 780}, "events": [{"op": "shift", "event": "A", "delta": 120}], "final": {"A": 660, "B": 780}, "span_anchor": null, "cycle_len": null, "initial_gap": -240, "final_gap": -120, "transition": "narrows_preserves_order", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On Monday, the quiz starts at 1:00 PM and is delayed by 2 hours. The lab stays at 11:00 AM.

→ The quiz now happens after the lab.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 780, "B": 660}, "events": [{"op": "shift", "event": "A", "delta": 120}], "final": {"A": 900, "B": 660}, "span_anchor": null, "cycle_len": null, "initial_gap": 120, "final_gap": 240, "transition": "widens_preserves_order", "basis": "exact_linear_time_arithmetic"}

## order_update_both_shift_preserve

**Category:** `chronology_order` · **Family:** `schedule_updates` / `equal_shift_invariance`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Invariance control: shifting both events by the same delay preserves relative order.

**Expected: `before`**

The ferry is scheduled for 9:00 AM and the train for 11:00 AM. Both departures are delayed by 2 hours.

→ The ferry now leaves before the train.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 540, "B": 660}, "events": [{"op": "shift", "event": "A", "delta": 120}, {"op": "shift", "event": "B", "delta": 120}], "final": {"A": 660, "B": 780}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": -120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

The ferry is scheduled for 11:00 AM and the train for 9:00 AM. Both departures are delayed by 2 hours.

→ The ferry now leaves after the train.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 660, "B": 540}, "events": [{"op": "shift", "event": "A", "delta": 120}, {"op": "shift", "event": "B", "delta": 120}], "final": {"A": 780, "B": 660}, "span_anchor": null, "cycle_len": null, "initial_gap": 120, "final_gap": 120, "transition": "same_gap", "basis": "exact_linear_time_arithmetic"}

## order_update_both_swap

**Category:** `chronology_order` · **Family:** `schedule_updates` / `both_swap`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Both events exchange time slots, reversing initial chronological order.

**Expected: `before`**

Originally, art class is at 2:00 PM and music class is at 10:00 AM. The two classes swap time slots.

→ Art class now happens before music class.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 840, "B": 600}, "events": [{"op": "swap"}], "final": {"A": 600, "B": 840}, "span_anchor": null, "cycle_len": null, "initial_gap": 240, "final_gap": -240, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

Originally, art class is at 10:00 AM and music class is at 2:00 PM. The two classes swap time slots.

→ Art class now happens after music class.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 600, "B": 840}, "events": [{"op": "swap"}], "final": {"A": 840, "B": 600}, "span_anchor": null, "cycle_len": null, "initial_gap": -240, "final_gap": 240, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

## order_nonnumeric_inversion

**Category:** `chronology_order` · **Family:** `relational_inversion` / `argument_swap_anti_echo`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Anti-echoing relational inversion: C1 uses 'after' while T1 uses 'before', penalizing token copying.

**Expected: `before`**

At the ceremony, the dinner took place after the speech.

→ The speech happened before the dinner.

Check: `strict_order_transitivity`; {"relation": "before", "edges": [["A", "B"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

**Expected: `after`**

At the ceremony, the dinner took place before the speech.

→ The speech happened after the dinner.

Check: `strict_order_transitivity`; {"relation": "after", "edges": [["B", "A"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

## order_nonnumeric_chain_mixed

**Category:** `chronology_order` · **Family:** `comparison_chain` / `mixed_noniconic`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Two-step temporal transitivity with mixed connectives and non-iconic clause order.

**Expected: `before`**

In the race, Nora finished after Maya. Nora finished before Leo.

→ Maya finished before Leo.

Check: `strict_order_transitivity`; {"relation": "before", "edges": [["A", "C"], ["C", "B"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

**Expected: `after`**

In the race, Nora finished after Leo. Nora finished before Maya.

→ Maya finished after Leo.

Check: `strict_order_transitivity`; {"relation": "after", "edges": [["B", "C"], ["C", "A"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

## order_indirect_already_present

**Category:** `chronology_order` · **Family:** `indirect_order_cue` / `arrival_presence`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Indirect cue with identical word bag across contexts and no before/after connective in context.

**Expected: `before`**

When Sam arrived at the café, Alex was already sitting at the corner table.

→ Alex arrived at the café before Sam.

Check: `strict_order_transitivity`; {"relation": "before", "edges": [["A", "B"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

**Expected: `after`**

When Alex arrived at the café, Sam was already sitting at the corner table.

→ Alex arrived at the café after Sam.

Check: `strict_order_transitivity`; {"relation": "after", "edges": [["B", "A"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

## order_indirect_footprints

**Category:** `chronology_order` · **Family:** `indirect_order_cue` / `physical_trace`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Causal-physical trace cue: observing someone's footprints entails they passed earlier.

**Expected: `before`**

Along the snowy path, Sam noticed Maya's fresh footprints leading ahead.

→ Maya walked down the trail before Sam.

Check: `strict_order_transitivity`; {"relation": "before", "edges": [["A", "B"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

**Expected: `after`**

Along the snowy path, Maya noticed Sam's fresh footprints leading ahead.

→ Maya walked down the trail after Sam.

Check: `strict_order_transitivity`; {"relation": "after", "edges": [["B", "A"]], "positive_label": "before", "negative_label": "after", "basis": "strict_order_transitivity"}

## duration_explicit_same_unit

**Category:** `duration_timescale` · **Family:** `explicit_duration` / `same_unit`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Calibration baseline: explicit durations in the same unit (minutes).

**Expected: `longer`**

On the commute, the bus ride lasted 45 minutes and the walk lasted 20 minutes.

→ The bus ride was longer than the walk.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": 45, "B": 20}, "events": [], "final_durations": {"A": 45, "B": 20}, "final_intervals": null, "initial_gap": 25, "final_gap": 25, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

On the commute, the bus ride lasted 20 minutes and the walk lasted 45 minutes.

→ The bus ride was shorter than the walk.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": 20, "B": 45}, "events": [], "final_durations": {"A": 20, "B": 45}, "final_intervals": null, "initial_gap": -25, "final_gap": -25, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

## duration_explicit_mixed_units

**Category:** `duration_timescale` · **Family:** `explicit_duration` / `mixed_units`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Unit-scale test: raw numbers (2 vs 90) oppose true duration (120 min vs 90 min).

**Expected: `longer`**

At the festival, the movie lasted 2 hours and the play lasted 90 minutes.

→ The movie was longer than the play.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": 120, "B": 90}, "events": [], "final_durations": {"A": 120, "B": 90}, "final_intervals": null, "initial_gap": 30, "final_gap": 30, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

At the festival, the movie lasted 90 minutes and the play lasted 2 hours.

→ The movie was shorter than the play.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": 90, "B": 120}, "events": [], "final_durations": {"A": 90, "B": 120}, "final_intervals": null, "initial_gap": -30, "final_gap": -30, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

## duration_clock_intervals

**Category:** `duration_timescale` · **Family:** `clock_interval_duration` / `daytime_intervals`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Requires computing elapsed durations from start/end times; earlier event is decoupled from longer event.

**Expected: `longer`**

The seminar ran from 9:00 AM to 10:30 AM. The tour ran from 2:00 PM to 2:45 PM.

→ The seminar was longer than the tour.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": [540, 630], "B": [840, 885]}, "events": [], "final_durations": {"A": 90, "B": 45}, "final_intervals": {"A": [540, 630], "B": [840, 885]}, "initial_gap": 45, "final_gap": 45, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

The seminar ran from 9:00 AM to 9:45 AM. The tour ran from 2:00 PM to 3:30 PM.

→ The seminar was shorter than the tour.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": [540, 585], "B": [840, 930]}, "events": [], "final_durations": {"A": 45, "B": 90}, "final_intervals": {"A": [540, 585], "B": [840, 930]}, "initial_gap": -45, "final_gap": -45, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

## duration_midnight_wrap_intervals

**Category:** `duration_timescale` · **Family:** `clock_interval_duration` / `midnight_wrap`
**Evidence:** `numeric` · **Periodicity:** `periodic_anchored`
**Purpose:** Periodic midnight wrap-around inside duration computation.

**Expected: `longer`**

Overnight, the first watch ran from 11:00 PM to 1:00 AM, and the second watch ran from 1:30 AM to 2:15 AM.

→ The first watch was longer than the second watch.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": [1380, 1500], "B": [1530, 1575]}, "events": [], "final_durations": {"A": 120, "B": 45}, "final_intervals": {"A": [1380, 1500], "B": [1530, 1575]}, "initial_gap": 75, "final_gap": 75, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

Overnight, the first watch ran from 11:30 PM to 12:15 AM, and the second watch ran from 1:00 AM to 3:00 AM.

→ The first watch was shorter than the second watch.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": [1410, 1455], "B": [1500, 1620]}, "events": [], "final_durations": {"A": 45, "B": 120}, "final_intervals": {"A": [1410, 1455], "B": [1500, 1620]}, "initial_gap": -75, "final_gap": -75, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

## duration_update_extend_without_crossing

**Category:** `duration_timescale` · **Family:** `duration_updates` / `extend_without_crossing`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Blocks 'extended -> longer' heuristic: both contexts extend the debate by 15 minutes without crossing.

**Expected: `longer`**

The debate is planned for 70 minutes and is extended by 15 minutes. The panel stays at 40 minutes.

→ The debate is now longer than the panel.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": 70, "B": 40}, "events": [{"op": "extend", "event": "A", "delta": 15}], "final_durations": {"A": 85, "B": 40}, "final_intervals": null, "initial_gap": 30, "final_gap": 45, "transition": "widens_preserves_order", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

The debate is planned for 40 minutes and is extended by 15 minutes. The panel stays at 70 minutes.

→ The debate is now shorter than the panel.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": 40, "B": 70}, "events": [{"op": "extend", "event": "A", "delta": 15}], "final_durations": {"A": 55, "B": 70}, "final_intervals": null, "initial_gap": -30, "final_gap": -15, "transition": "narrows_preserves_order", "basis": "exact_duration_arithmetic"}

## duration_update_window_shift_preserve

**Category:** `duration_timescale` · **Family:** `duration_updates` / `time_shift_invariance`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Invariance control: translating an event's start and end equally does not alter its duration.

**Expected: `longer`**

The rehearsal runs from 9:00 AM to 10:30 AM and is moved 2 hours later to 11:00 AM to 12:30 PM. The lesson stays 2:00 PM to 3:00 PM.

→ The rehearsal is now longer than the lesson.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": [540, 630], "B": [840, 900]}, "events": [{"op": "shift_window", "event": "A", "delta": 120}], "final_durations": {"A": 90, "B": 60}, "final_intervals": {"A": [660, 750], "B": [840, 900]}, "initial_gap": 30, "final_gap": 30, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

**Expected: `shorter`**

The rehearsal runs from 9:00 AM to 10:00 AM and is moved 2 hours later to 11:00 AM to 12:00 PM. The lesson stays 2:00 PM to 3:30 PM.

→ The rehearsal is now shorter than the lesson.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": [540, 600], "B": [840, 930]}, "events": [{"op": "shift_window", "event": "A", "delta": 120}], "final_durations": {"A": 60, "B": 90}, "final_intervals": {"A": [660, 720], "B": [840, 930]}, "initial_gap": -30, "final_gap": -30, "transition": "same_gap", "basis": "exact_duration_arithmetic"}

## duration_nonnumeric_shared_start

**Category:** `duration_timescale` · **Family:** `interval_containment_duration` / `shared_start`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Non-numeric duration comparison from synchronized start (temporal analog of one-to-one matching).

**Expected: `longer`**

The movie and the storm began at the exact same moment. The storm ended while the movie was still playing.

→ The movie was longer than the storm.

Check: `strict_order_transitivity`; {"relation": "longer", "edges": [["A", "B"]], "positive_label": "longer", "negative_label": "shorter", "basis": "strict_order_transitivity"}

**Expected: `shorter`**

The movie and the storm began at the exact same moment. The movie ended while the storm was still going.

→ The movie was shorter than the storm.

Check: `strict_order_transitivity`; {"relation": "shorter", "edges": [["B", "A"]], "positive_label": "longer", "negative_label": "shorter", "basis": "strict_order_transitivity"}

## duration_nonnumeric_nested

**Category:** `duration_timescale` · **Family:** `interval_containment_duration` / `strict_containment`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Non-numeric strict interval containment entails strictly greater duration.

**Expected: `longer`**

The rain started before the parade began and did not stop until after the parade ended.

→ The rain was longer than the parade.

Check: `strict_order_transitivity`; {"relation": "longer", "edges": [["A", "B"]], "positive_label": "longer", "negative_label": "shorter", "basis": "strict_order_transitivity"}

**Expected: `shorter`**

The parade started before the rain began and did not end until after the rain stopped.

→ The rain was shorter than the parade.

Check: `strict_order_transitivity`; {"relation": "shorter", "edges": [["B", "A"]], "positive_label": "longer", "negative_label": "shorter", "basis": "strict_order_transitivity"}

## overlap_static_daytime_window

**Category:** `interval_overlap` · **Family:** `static_window_overlap` / `daytime_window`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Calibration baseline: point event inside versus after a daytime clock interval.

**Expected: `during`**

The class ran from 2:00 PM to 4:00 PM. The bell rang at 3:00 PM.

→ The bell rang during the class.

Check: `exact_interval_overlap`; {"relation": "during", "initial_span": [840, 960], "initial_point": 900, "events": [], "final_span": [840, 960], "final_point": 900, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

**Expected: `after`**

The class ran from 2:00 PM to 4:00 PM. The bell rang at 4:30 PM.

→ The bell rang after the class.

Check: `exact_interval_overlap`; {"relation": "after", "initial_span": [840, 960], "initial_point": 990, "events": [], "final_span": [840, 960], "final_point": 990, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

## overlap_periodic_midnight_window

**Category:** `interval_overlap` · **Family:** `static_window_overlap` / `midnight_wrap`
**Evidence:** `numeric` · **Periodicity:** `periodic_anchored`
**Purpose:** Periodic midnight wrap-around for point-in-interval containment versus post-interval.

**Expected: `during`**

The night shift ran from 10:00 PM to 2:00 AM. The alarm sounded at 12:30 AM.

→ The alarm sounded during the night shift.

Check: `anchored_cyclic_interval_overlap`; {"relation": "during", "initial_span": [1320, 120], "initial_point": 30, "events": [], "final_span": [60, 300], "final_point": 210, "span_anchor": 1260, "cycle_len": 1440, "basis": "anchored_cyclic_interval_overlap"}

**Expected: `after`**

The night shift ran from 10:00 PM to 2:00 AM. The alarm sounded at 2:30 AM.

→ The alarm sounded after the night shift.

Check: `anchored_cyclic_interval_overlap`; {"relation": "after", "initial_span": [1320, 120], "initial_point": 150, "events": [], "final_span": [60, 300], "final_point": 330, "span_anchor": 1260, "cycle_len": 1440, "basis": "anchored_cyclic_interval_overlap"}

## overlap_update_point_rescheduled

**Category:** `interval_overlap` · **Family:** `overlap_updates` / `point_crosses_end`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Point event moves later in both contexts, landing inside vs past the fixed span.

**Expected: `during`**

The meeting stays scheduled from 1:00 PM to 3:00 PM. The announcement is moved from 12:30 PM to 2:00 PM.

→ The announcement now happens during the meeting.

Check: `exact_interval_overlap`; {"relation": "during", "initial_span": [780, 900], "initial_point": 750, "events": [{"op": "move_point", "time": 840}], "final_span": [780, 900], "final_point": 840, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

**Expected: `after`**

The meeting stays scheduled from 1:00 PM to 3:00 PM. The announcement is moved from 12:30 PM to 3:30 PM.

→ The announcement now happens after the meeting.

Check: `exact_interval_overlap`; {"relation": "after", "initial_span": [780, 900], "initial_point": 750, "events": [{"op": "move_point", "time": 930}], "final_span": [780, 900], "final_point": 930, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

## overlap_update_span_boundary_moves

**Category:** `interval_overlap` · **Family:** `overlap_updates` / `span_end_shifts`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Reference interval end moves across a stationary point event.

**Expected: `during`**

The delivery stays at 3:30 PM. The concert starts at 2:00 PM and is extended to end at 4:00 PM.

→ The delivery now happens during the concert.

Check: `exact_interval_overlap`; {"relation": "during", "initial_span": [840, 900], "initial_point": 930, "events": [{"op": "move_span_end", "time": 960}], "final_span": [840, 960], "final_point": 930, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

**Expected: `after`**

The delivery stays at 3:30 PM. The concert starts at 2:00 PM and is shortened to end at 3:00 PM.

→ The delivery now happens after the concert.

Check: `exact_interval_overlap`; {"relation": "after", "initial_span": [840, 960], "initial_point": 930, "events": [{"op": "move_span_end", "time": 900}], "final_span": [840, 900], "final_point": 930, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

## overlap_nonnumeric_event_sequence

**Category:** `interval_overlap` · **Family:** `nonnumeric_boundaries` / `clause_sequence_swap`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Exact same bag of words in C1 and C2; only boundary order distinguishes during vs after.

**Expected: `during`**

First the lecture began, then the phone rang, and then the lecture ended.

→ The phone rang during the lecture.

Check: `interval_boundary_transitivity`; {"relation": "during", "edges": [["S_start", "P"], ["P", "S_end"]], "basis": "interval_boundary_transitivity"}

**Expected: `after`**

First the lecture began, then the lecture ended, and then the phone rang.

→ The phone rang after the lecture.

Check: `interval_boundary_transitivity`; {"relation": "after", "edges": [["S_start", "S_end"], ["S_end", "P"]], "basis": "interval_boundary_transitivity"}

## overlap_nonnumeric_before_only

**Category:** `interval_overlap` · **Family:** `nonnumeric_boundaries` / `before_only_constraints`
**Evidence:** `nonnumeric` · **Periodicity:** `nonperiodic`
**Purpose:** Zero occurrences of 'during' or 'after' in context; both contexts use only 'before' constraints.

**Expected: `during`**

The recital started before the guest knocked, and the guest knocked before the recital ended.

→ The guest knocked during the recital.

Check: `interval_boundary_transitivity`; {"relation": "during", "edges": [["S_start", "P"], ["P", "S_end"]], "basis": "interval_boundary_transitivity"}

**Expected: `after`**

The recital ran from start to finish first, and the recital ended before the guest knocked.

→ The guest knocked after the recital.

Check: `interval_boundary_transitivity`; {"relation": "after", "edges": [["S_start", "S_end"], ["S_end", "P"]], "basis": "interval_boundary_transitivity"}

## boundary_order_reschedule

**Category:** `chronology_order` · **Family:** `boundary_diagnostic` / `delay_straddles_reference`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Vary only the delay magnitude (1, 2, 3 hours): remain before, reach simultaneity, or cross to after.

**Related binary pairs:** order_update_delay_without_crossing. These boundary diagnostics reuse situations; do not pool them as independent cases.

**Expected: `before`**

On Monday, the quiz starts at 10:00 AM and is delayed by 1 hour. The lab stays at 12:00 PM.

→ The quiz now happens before the lab.

Check: `exact_linear_time_arithmetic`; {"relation": "before", "initial": {"A": 600, "B": 720}, "events": [{"op": "shift", "event": "A", "delta": 60}], "final": {"A": 660, "B": 720}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": -60, "transition": "narrows_preserves_order", "basis": "exact_linear_time_arithmetic"}

**Expected: `same_time`**

On Monday, the quiz starts at 10:00 AM and is delayed by 2 hours. The lab stays at 12:00 PM.

→ The quiz now happens at the same time as the lab.

Check: `exact_linear_time_arithmetic`; {"relation": "same_time", "initial": {"A": 600, "B": 720}, "events": [{"op": "shift", "event": "A", "delta": 120}], "final": {"A": 720, "B": 720}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": 0, "transition": "reaches_simultaneity", "basis": "exact_linear_time_arithmetic"}

**Expected: `after`**

On Monday, the quiz starts at 10:00 AM and is delayed by 3 hours. The lab stays at 12:00 PM.

→ The quiz now happens after the lab.

Check: `exact_linear_time_arithmetic`; {"relation": "after", "initial": {"A": 600, "B": 720}, "events": [{"op": "shift", "event": "A", "delta": 180}], "final": {"A": 780, "B": 720}, "span_anchor": null, "cycle_len": null, "initial_gap": -120, "final_gap": 60, "transition": "reverses_order", "basis": "exact_linear_time_arithmetic"}

## boundary_duration_extend

**Category:** `duration_timescale` · **Family:** `boundary_diagnostic` / `extension_straddles_reference`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Vary only the extension magnitude (10, 20, 30 min): remain shorter, reach equality, or exceed.

**Related binary pairs:** duration_update_extend_without_crossing. These boundary diagnostics reuse situations; do not pool them as independent cases.

**Expected: `shorter`**

The debate is planned for 40 minutes and is extended by 10 minutes. The panel stays at 60 minutes.

→ The debate is now shorter than the panel.

Check: `exact_duration_arithmetic`; {"relation": "shorter", "initial": {"A": 40, "B": 60}, "events": [{"op": "extend", "event": "A", "delta": 10}], "final_durations": {"A": 50, "B": 60}, "final_intervals": null, "initial_gap": -20, "final_gap": -10, "transition": "narrows_preserves_order", "basis": "exact_duration_arithmetic"}

**Expected: `equal`**

The debate is planned for 40 minutes and is extended by 20 minutes. The panel stays at 60 minutes.

→ The debate is now the same length as the panel.

Check: `exact_duration_arithmetic`; {"relation": "equal", "initial": {"A": 40, "B": 60}, "events": [{"op": "extend", "event": "A", "delta": 20}], "final_durations": {"A": 60, "B": 60}, "final_intervals": null, "initial_gap": -20, "final_gap": 0, "transition": "reaches_equality", "basis": "exact_duration_arithmetic"}

**Expected: `longer`**

The debate is planned for 40 minutes and is extended by 30 minutes. The panel stays at 60 minutes.

→ The debate is now longer than the panel.

Check: `exact_duration_arithmetic`; {"relation": "longer", "initial": {"A": 40, "B": 60}, "events": [{"op": "extend", "event": "A", "delta": 30}], "final_durations": {"A": 70, "B": 60}, "final_intervals": null, "initial_gap": -20, "final_gap": 10, "transition": "reverses_order", "basis": "exact_duration_arithmetic"}

## boundary_interval_point

**Category:** `interval_overlap` · **Family:** `boundary_diagnostic` / `point_straddles_interval`
**Evidence:** `numeric` · **Periodicity:** `nonperiodic`
**Purpose:** Three-way Allen point-to-interval diagnostic: before, during, or after the same span.

**Related binary pairs:** overlap_static_daytime_window. These boundary diagnostics reuse situations; do not pool them as independent cases.

**Expected: `before`**

The class ran from 2:00 PM to 4:00 PM. The bell rang at 1:30 PM.

→ The bell rang before the class.

Check: `exact_interval_overlap`; {"relation": "before", "initial_span": [840, 960], "initial_point": 810, "events": [], "final_span": [840, 960], "final_point": 810, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

**Expected: `during`**

The class ran from 2:00 PM to 4:00 PM. The bell rang at 3:00 PM.

→ The bell rang during the class.

Check: `exact_interval_overlap`; {"relation": "during", "initial_span": [840, 960], "initial_point": 900, "events": [], "final_span": [840, 960], "final_point": 900, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}

**Expected: `after`**

The class ran from 2:00 PM to 4:00 PM. The bell rang at 4:30 PM.

→ The bell rang after the class.

Check: `exact_interval_overlap`; {"relation": "after", "initial_span": [840, 960], "initial_point": 990, "events": [], "final_span": [840, 960], "final_point": 990, "span_anchor": null, "cycle_len": null, "basis": "exact_interval_overlap"}
