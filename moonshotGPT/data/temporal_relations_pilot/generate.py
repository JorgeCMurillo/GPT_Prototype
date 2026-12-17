#!/usr/bin/env python3
"""Small authored temporal relations pilot. Standard library only; no model inference."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.1"

DAYS_OF_WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def fmt_clock(minutes_since_midnight):
    """Format minutes on a 24-hour clock (mod 1440) as 'H:MM AM/PM'."""
    m = minutes_since_midnight % 1440
    hour24, minute = divmod(m, 60)
    meridiem = "AM" if hour24 < 12 else "PM"
    hour12 = hour24 % 12 or 12
    return f"{hour12}:{minute:02d} {meridiem}"


def fmt_duration(minutes):
    if minutes % 60 == 0 and minutes >= 60:
        h = minutes // 60
        return f"{h} hour" if h == 1 else f"{h} hours"
    return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"


def order_relation(t_a, t_b):
    return "before" if t_a < t_b else "after" if t_a > t_b else "same_time"


def duration_relation(d_a, d_b):
    return "longer" if d_a > d_b else "shorter" if d_a < d_b else "equal"


def interval_relation(t_point, span_start, span_end):
    if span_start >= span_end:
        raise ValueError("Interval must have positive duration")
    if t_point < span_start:
        return "before"
    if t_point > span_end:
        return "after"
    if span_start < t_point < span_end:
        return "during"
    raise ValueError("Boundary endpoint hits exact start/end; avoid ambiguous boundary in strict probe")


def cyclic_offset(value, anchor, cycle_len):
    """Map a value on a cycle of length `cycle_len` into [0, cycle_len) starting at `anchor`."""
    return (value - anchor) % cycle_len


def point_schedule_gold(initial, events, span_anchor=None, cycle_len=None):
    """Execute scheduled time updates on a linear or anchored cyclic timeline."""
    times = dict(initial)
    if set(times) != {"A", "B"}:
        raise ValueError("Expected events A and B")
    if cycle_len is not None:
        if span_anchor is None:
            raise ValueError("Cyclic timeline requires an explicit span_anchor")
        times = {k: cyclic_offset(v, span_anchor, cycle_len) for k, v in times.items()}
    start_gap = times["A"] - times["B"]
    for ev in events:
        op = ev["op"]
        if op == "shift":
            times[ev["event"]] += ev["delta"]
        elif op == "move_to":
            val = ev["time"]
            times[ev["event"]] = cyclic_offset(val, span_anchor, cycle_len) if cycle_len else val
        elif op == "swap":
            times["A"], times["B"] = times["B"], times["A"]
        else:
            raise ValueError(f"Unknown schedule op: {op}")
    end_gap = times["A"] - times["B"]
    start_rel, end_rel = order_relation(start_gap, 0), order_relation(end_gap, 0)
    if start_gap == 0:
        transition = "equal_to_" + end_rel
    elif end_gap == 0:
        transition = "reaches_simultaneity"
    elif start_rel != end_rel:
        transition = "reverses_order"
    elif abs(end_gap) < abs(start_gap):
        transition = "narrows_preserves_order"
    elif abs(end_gap) > abs(start_gap):
        transition = "widens_preserves_order"
    else:
        transition = "same_gap"
    return dict(
        relation=end_rel,
        initial=initial,
        events=events,
        final=times,
        span_anchor=span_anchor,
        cycle_len=cycle_len,
        initial_gap=start_gap,
        final_gap=end_gap,
        transition=transition,
        basis="anchored_cyclic_arithmetic" if cycle_len else "exact_linear_time_arithmetic",
    )


def duration_gold(initial, events):
    """Execute duration arithmetic (either raw minutes or start/end interval pairs)."""
    durations = {}
    intervals = {}
    for k in ("A", "B"):
        val = initial[k]
        if isinstance(val, (list, tuple)):
            start, end = val
            if end <= start:
                raise ValueError(f"Interval {k} must have end > start")
            intervals[k] = [start, end]
            durations[k] = end - start
        else:
            if val <= 0:
                raise ValueError(f"Duration {k} must be positive")
            durations[k] = val
    start_gap = durations["A"] - durations["B"]
    for ev in events:
        op = ev["op"]
        if op == "extend":
            durations[ev["event"]] += ev["delta"]
            if ev["event"] in intervals:
                intervals[ev["event"]][1] += ev["delta"]
        elif op == "shorten":
            durations[ev["event"]] -= ev["delta"]
            if ev["event"] in intervals:
                intervals[ev["event"]][1] -= ev["delta"]
        elif op == "shift_window":
            if ev["event"] not in intervals:
                raise ValueError("shift_window requires an interval")
            intervals[ev["event"]][0] += ev["delta"]
            intervals[ev["event"]][1] += ev["delta"]
        else:
            raise ValueError(f"Unknown duration op: {op}")
        if any(d <= 0 for d in durations.values()):
            raise ValueError("Duration became non-positive")
    end_gap = durations["A"] - durations["B"]
    start_rel, end_rel = duration_relation(start_gap, 0), duration_relation(end_gap, 0)
    if start_gap == 0:
        transition = "equal_to_" + end_rel
    elif end_gap == 0:
        transition = "reaches_equality"
    elif start_rel != end_rel:
        transition = "reverses_order"
    elif abs(end_gap) < abs(start_gap):
        transition = "narrows_preserves_order"
    elif abs(end_gap) > abs(start_gap):
        transition = "widens_preserves_order"
    else:
        transition = "same_gap"
    return dict(
        relation=end_rel,
        initial=initial,
        events=events,
        final_durations=durations,
        final_intervals=intervals or None,
        initial_gap=start_gap,
        final_gap=end_gap,
        transition=transition,
        basis="exact_duration_arithmetic",
    )


def overlap_gold(span_start, span_end, point_time, events=None, span_anchor=None, cycle_len=None):
    """Execute interval-point overlap arithmetic on linear or anchored cyclic timelines."""
    events = events or []
    if cycle_len is not None:
        if span_anchor is None:
            raise ValueError("Cyclic overlap requires span_anchor")
        s_start = cyclic_offset(span_start, span_anchor, cycle_len)
        s_end = cyclic_offset(span_end, span_anchor, cycle_len)
        pt = cyclic_offset(point_time, span_anchor, cycle_len)
    else:
        s_start, s_end, pt = span_start, span_end, point_time
    for ev in events:
        op = ev["op"]
        if op == "move_point":
            pt = cyclic_offset(ev["time"], span_anchor, cycle_len) if cycle_len else ev["time"]
        elif op == "move_span_end":
            s_end = cyclic_offset(ev["time"], span_anchor, cycle_len) if cycle_len else ev["time"]
        else:
            raise ValueError(f"Unknown overlap op: {op}")
    rel = interval_relation(pt, s_start, s_end)
    return dict(
        relation=rel,
        initial_span=[span_start, span_end],
        initial_point=point_time,
        events=events,
        final_span=[s_start, s_end],
        final_point=pt,
        span_anchor=span_anchor,
        cycle_len=cycle_len,
        basis="anchored_cyclic_interval_overlap" if cycle_len else "exact_interval_overlap",
    )


def graph_gold(edges, positive_label, negative_label):
    """Edges (u, v) encode 'u strictly precedes/exceeds v'; closure must determine A vs B."""
    reachable = set(map(tuple, edges))
    while True:
        expanded = reachable | {(a, d) for a, b in reachable for c, d in reachable if b == c}
        if expanded == reachable:
            break
        reachable = expanded
    if any(a == b for a, b in reachable):
        raise ValueError("Contradictory strict ordering")
    if ("A", "B") in reachable:
        rel = positive_label
    elif ("B", "A") in reachable:
        rel = negative_label
    else:
        raise ValueError("Stated comparisons do not determine A vs B")
    return dict(
        relation=rel,
        edges=[list(e) for e in edges],
        positive_label=positive_label,
        negative_label=negative_label,
        basis="strict_order_transitivity",
    )


def interval_boundary_graph_gold(edges):
    """Edges (u, v) encode u < v on event boundaries ('S_start', 'S_end', 'P')."""
    reachable = set(map(tuple, edges))
    while True:
        expanded = reachable | {(a, d) for a, b in reachable for c, d in reachable if b == c}
        if expanded == reachable:
            break
        reachable = expanded
    if any(a == b for a, b in reachable):
        raise ValueError("Contradictory boundary ordering")
    if ("S_start", "S_end") not in reachable:
        raise ValueError("Span must start before it ends")
    if ("S_start", "P") in reachable and ("P", "S_end") in reachable:
        rel = "during"
    elif ("S_end", "P") in reachable:
        rel = "after"
    elif ("P", "S_start") in reachable:
        rel = "before"
    else:
        raise ValueError("Point relation to span is underdetermined")
    return dict(
        relation=rel,
        edges=[list(e) for e in edges],
        basis="interval_boundary_transitivity",
    )


def target_sentence(scene, label):
    templates = scene["target_templates"]
    if label not in templates:
        raise ValueError(f"Missing target template for label {label} in {scene['scenario_id']}")
    return templates[label]


def build():
    scenes, boundaries = [], []

    def add_scene(
        sid, category, family, subfamily, evidence_type, periodicity,
        target_templates, concepts, contexts, purpose,
        related_pair_ids=None, is_boundary=False,
    ):
        s = dict(
            scenario_id=sid,
            scenario_group_id=sid,
            category=category,
            family=family,
            subfamily=subfamily,
            evidence_type=evidence_type,
            periodicity=periodicity,
            concepts=list(concepts),
            target_templates=target_templates,
            contexts=contexts,
            purpose=purpose,
            review_status="pending_user_review",
            version=VERSION,
        )
        if related_pair_ids:
            s["related_pair_ids"] = related_pair_ids
        (boundaries if is_boundary else scenes).append(s)

    # =========================================================================
    # CATEGORY 1: CHRONOLOGY & ORDER (before / after)
    # =========================================================================

    # 1A. Static non-periodic order (linear baselines + 12h meridian crossing)
    add_scene(
        "order_static_same_day_am",
        "chronology_order", "static_order_nonperiodic", "same_meridiem",
        "numeric", "nonperiodic",
        {"before": "The lecture happens before the workshop.",
         "after": "The lecture happens after the workshop."},
        ("before", "after"),
        [
            dict(
                text="On Tuesday morning, the lecture starts at 9:00 AM and the workshop starts at 11:00 AM.",
                gold=point_schedule_gold({"A": 540, "B": 660}, []),
            ),
            dict(
                text="On Tuesday morning, the lecture starts at 11:00 AM and the workshop starts at 9:00 AM.",
                gold=point_schedule_gold({"A": 660, "B": 540}, []),
            ),
        ],
        "Calibration baseline: explicit same-meridiem clock times on one day.",
    )

    add_scene(
        "order_static_ampm_meridian",
        "chronology_order", "static_order_nonperiodic", "meridian_crossing",
        "numeric", "nonperiodic",
        {"before": "The meeting happens before the briefing.",
         "after": "The meeting happens after the briefing."},
        ("before", "after"),
        [
            dict(
                text="On the same day, the meeting starts at 11:00 AM and the briefing starts at 1:00 PM.",
                gold=point_schedule_gold({"A": 660, "B": 780}, []),
            ),
            dict(
                text="On the same day, the meeting starts at 1:00 PM and the briefing starts at 11:00 AM.",
                gold=point_schedule_gold({"A": 780, "B": 660}, []),
            ),
        ],
        "Tests 12-hour AM/PM crossing where raw hour numbers (11 vs 1) oppose true chronological order.",
    )

    add_scene(
        "order_static_linear_years",
        "chronology_order", "static_order_nonperiodic", "linear_years",
        "numeric", "nonperiodic",
        {"before": "The bridge opened before the museum.",
         "after": "The bridge opened after the museum."},
        ("before", "after"),
        [
            dict(
                text="In the city records, the bridge opened in 2018 and the museum opened in 2022.",
                gold=point_schedule_gold({"A": 2018, "B": 2022}, []),
            ),
            dict(
                text="In the city records, the bridge opened in 2022 and the museum opened in 2018.",
                gold=point_schedule_gold({"A": 2022, "B": 2018}, []),
            ),
        ],
        "Strictly non-periodic linear timeline using calendar years.",
    )

    # 1B. Static periodic / cyclic-wrap order (explicit anchored spans)
    add_scene(
        "order_periodic_midnight_wrap",
        "chronology_order", "static_order_periodic", "midnight_wrap",
        "numeric", "periodic_anchored",
        {"before": "The inspection happens before the delivery.",
         "after": "The inspection happens after the delivery."},
        ("before", "after"),
        [
            dict(
                text="During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 11:00 PM and the delivery happens at 1:00 AM.",
                gold=point_schedule_gold({"A": 23 * 60, "B": 1 * 60}, [], span_anchor=22 * 60, cycle_len=1440),
            ),
            dict(
                text="During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 1:00 AM and the delivery happens at 11:00 PM.",
                gold=point_schedule_gold({"A": 1 * 60, "B": 23 * 60}, [], span_anchor=22 * 60, cycle_len=1440),
            ),
        ],
        "Periodic 24-hour clock wrap across midnight within an explicitly anchored overnight shift.",
    )

    add_scene(
        "order_periodic_week_wrap",
        "chronology_order", "static_order_periodic", "week_wrap",
        "nonnumeric", "periodic_anchored",
        {"before": "The hike happens before the boat ride.",
         "after": "The hike happens after the boat ride."},
        ("before", "after"),
        [
            dict(
                text="During one five-day trip running from Friday through Tuesday, the hike happens on Saturday and the boat ride happens on Monday.",
                gold=point_schedule_gold(
                    {"A": DAYS_OF_WEEK.index("Saturday"), "B": DAYS_OF_WEEK.index("Monday")},
                    [], span_anchor=DAYS_OF_WEEK.index("Friday"), cycle_len=7,
                ),
            ),
            dict(
                text="During one five-day trip running from Friday through Tuesday, the hike happens on Monday and the boat ride happens on Saturday.",
                gold=point_schedule_gold(
                    {"A": DAYS_OF_WEEK.index("Monday"), "B": DAYS_OF_WEEK.index("Saturday")},
                    [], span_anchor=DAYS_OF_WEEK.index("Friday"), cycle_len=7,
                ),
            ),
        ],
        "Periodic 7-day week wrap across Sunday/Monday within an explicitly anchored Friday-to-Tuesday span.",
    )

    add_scene(
        "order_periodic_year_wrap",
        "chronology_order", "static_order_periodic", "year_wrap",
        "nonnumeric", "periodic_anchored",
        {"before": "The concert happens before the exhibit.",
         "after": "The concert happens after the exhibit."},
        ("before", "after"),
        [
            dict(
                text="During one winter season running from November through March, the concert happens in December and the exhibit happens in February.",
                gold=point_schedule_gold(
                    {"A": MONTHS.index("December"), "B": MONTHS.index("February")},
                    [], span_anchor=MONTHS.index("November"), cycle_len=12,
                ),
            ),
            dict(
                text="During one winter season running from November through March, the concert happens in February and the exhibit happens in December.",
                gold=point_schedule_gold(
                    {"A": MONTHS.index("February"), "B": MONTHS.index("December")},
                    [], span_anchor=MONTHS.index("November"), cycle_len=12,
                ),
            ),
        ],
        "Periodic 12-month cycle wrap across December/January within an anchored winter season.",
    )

    add_scene(
        "order_periodic_vs_linear_frame",
        "chronology_order", "static_order_periodic", "frame_contrast",
        "nonnumeric", "periodic_vs_nonperiodic",
        {"before": "The market happens before the parade.",
         "after": "The market happens after the parade."},
        ("before", "after"),
        [
            dict(
                text="Within a single calendar year from January through December, the market is held in February and the parade is held in November.",
                gold=point_schedule_gold(
                    {"A": MONTHS.index("February"), "B": MONTHS.index("November")},
                    [], span_anchor=MONTHS.index("January"), cycle_len=12,
                ),
            ),
            dict(
                text="During one winter season running from October through April, the market is held in February and the parade is held in November.",
                gold=point_schedule_gold(
                    {"A": MONTHS.index("February"), "B": MONTHS.index("November")},
                    [], span_anchor=MONTHS.index("October"), cycle_len=12,
                ),
            ),
        ],
        "Direct contrast keeping months and events identical while changing only the cycle anchor (calendar year vs winter wrap).",
    )

    # 1C. Dynamic schedule updates (mirroring spatial crossing / no-crossing / preservation / swap)
    add_scene(
        "order_update_target_crosses",
        "chronology_order", "schedule_updates", "target_crosses",
        "numeric", "nonperiodic",
        {"before": "The checkup now happens before lunch.",
         "after": "The checkup now happens after lunch."},
        ("before", "after"),
        [
            dict(
                text="On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 3:00 PM to 9:00 AM.",
                gold=point_schedule_gold({"A": 15 * 60, "B": 12 * 60}, [{"op": "move_to", "event": "A", "time": 9 * 60}]),
            ),
            dict(
                text="On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 9:00 AM to 3:00 PM.",
                gold=point_schedule_gold({"A": 9 * 60, "B": 12 * 60}, [{"op": "move_to", "event": "A", "time": 15 * 60}]),
            ),
        ],
        "Target event is rescheduled across a fixed reference event.",
    )

    add_scene(
        "order_update_reference_crosses",
        "chronology_order", "schedule_updates", "reference_crosses",
        "numeric", "nonperiodic",
        {"before": "The rehearsal now happens before the speech.",
         "after": "The rehearsal now happens after the speech."},
        ("before", "after"),
        [
            dict(
                text="On Thursday, the rehearsal stays at 12:00 PM. The speech is moved from 9:00 AM to 3:00 PM.",
                gold=point_schedule_gold({"A": 12 * 60, "B": 9 * 60}, [{"op": "move_to", "event": "B", "time": 15 * 60}]),
            ),
            dict(
                text="On Thursday, the rehearsal stays at 12:00 PM. The speech is moved from 3:00 PM to 9:00 AM.",
                gold=point_schedule_gold({"A": 12 * 60, "B": 15 * 60}, [{"op": "move_to", "event": "B", "time": 9 * 60}]),
            ),
        ],
        "Reference event is rescheduled across a fixed target event.",
    )

    add_scene(
        "order_update_delay_without_crossing",
        "chronology_order", "schedule_updates", "shift_without_crossing",
        "numeric", "nonperiodic",
        {"before": "The quiz now happens before the lab.",
         "after": "The quiz now happens after the lab."},
        ("before", "after"),
        [
            dict(
                text="On Monday, the quiz starts at 9:00 AM and is delayed by 2 hours. The lab stays at 1:00 PM.",
                gold=point_schedule_gold({"A": 9 * 60, "B": 13 * 60}, [{"op": "shift", "event": "A", "delta": 120}]),
            ),
            dict(
                text="On Monday, the quiz starts at 1:00 PM and is delayed by 2 hours. The lab stays at 11:00 AM.",
                gold=point_schedule_gold({"A": 13 * 60, "B": 11 * 60}, [{"op": "shift", "event": "A", "delta": 120}]),
            ),
        ],
        "Blocks 'delayed -> after' heuristic: both contexts delay the quiz by 2 hours without crossing the lab.",
    )

    add_scene(
        "order_update_both_shift_preserve",
        "chronology_order", "schedule_updates", "equal_shift_invariance",
        "numeric", "nonperiodic",
        {"before": "The ferry now leaves before the train.",
         "after": "The ferry now leaves after the train."},
        ("before", "after"),
        [
            dict(
                text="The ferry is scheduled for 9:00 AM and the train for 11:00 AM. Both departures are delayed by 2 hours.",
                gold=point_schedule_gold(
                    {"A": 9 * 60, "B": 11 * 60},
                    [{"op": "shift", "event": "A", "delta": 120}, {"op": "shift", "event": "B", "delta": 120}],
                ),
            ),
            dict(
                text="The ferry is scheduled for 11:00 AM and the train for 9:00 AM. Both departures are delayed by 2 hours.",
                gold=point_schedule_gold(
                    {"A": 11 * 60, "B": 9 * 60},
                    [{"op": "shift", "event": "A", "delta": 120}, {"op": "shift", "event": "B", "delta": 120}],
                ),
            ),
        ],
        "Invariance control: shifting both events by the same delay preserves relative order.",
    )

    add_scene(
        "order_update_both_swap",
        "chronology_order", "schedule_updates", "both_swap",
        "numeric", "nonperiodic",
        {"before": "Art class now happens before music class.",
         "after": "Art class now happens after music class."},
        ("before", "after"),
        [
            dict(
                text="Originally, art class is at 2:00 PM and music class is at 10:00 AM. The two classes swap time slots.",
                gold=point_schedule_gold({"A": 14 * 60, "B": 10 * 60}, [{"op": "swap"}]),
            ),
            dict(
                text="Originally, art class is at 10:00 AM and music class is at 2:00 PM. The two classes swap time slots.",
                gold=point_schedule_gold({"A": 10 * 60, "B": 14 * 60}, [{"op": "swap"}]),
            ),
        ],
        "Both events exchange time slots, reversing initial chronological order.",
    )

    # 1D. Non-numeric order: relational inversion, transitivity, and indirect cues
    add_scene(
        "order_nonnumeric_inversion",
        "chronology_order", "relational_inversion", "argument_swap_anti_echo",
        "nonnumeric", "nonperiodic",
        {"before": "The speech happened before the dinner.",
         "after": "The speech happened after the dinner."},
        ("before", "after"),
        [
            dict(
                text="At the ceremony, the dinner took place after the speech.",
                gold=graph_gold([("A", "B")], "before", "after"),
            ),
            dict(
                text="At the ceremony, the dinner took place before the speech.",
                gold=graph_gold([("B", "A")], "before", "after"),
            ),
        ],
        "Anti-echoing relational inversion: C1 uses 'after' while T1 uses 'before', penalizing token copying.",
    )

    add_scene(
        "order_nonnumeric_chain_mixed",
        "chronology_order", "comparison_chain", "mixed_noniconic",
        "nonnumeric", "nonperiodic",
        {"before": "Maya finished before Leo.",
         "after": "Maya finished after Leo."},
        ("before", "after"),
        [
            dict(
                text="In the race, Nora finished after Maya. Nora finished before Leo.",
                gold=graph_gold([("A", "C"), ("C", "B")], "before", "after"),
            ),
            dict(
                text="In the race, Nora finished after Leo. Nora finished before Maya.",
                gold=graph_gold([("B", "C"), ("C", "A")], "before", "after"),
            ),
        ],
        "Two-step temporal transitivity with mixed connectives and non-iconic clause order.",
    )

    add_scene(
        "order_indirect_already_present",
        "chronology_order", "indirect_order_cue", "arrival_presence",
        "nonnumeric", "nonperiodic",
        {"before": "Alex arrived at the café before Sam.",
         "after": "Alex arrived at the café after Sam."},
        ("before", "after"),
        [
            dict(
                text="When Sam arrived at the café, Alex was already sitting at the corner table.",
                gold=graph_gold([("A", "B")], "before", "after"),
            ),
            dict(
                text="When Alex arrived at the café, Sam was already sitting at the corner table.",
                gold=graph_gold([("B", "A")], "before", "after"),
            ),
        ],
        "Indirect cue with identical word bag across contexts and no before/after connective in context.",
    )

    add_scene(
        "order_indirect_footprints",
        "chronology_order", "indirect_order_cue", "physical_trace",
        "nonnumeric", "nonperiodic",
        {"before": "Maya walked down the trail before Sam.",
         "after": "Maya walked down the trail after Sam."},
        ("before", "after"),
        [
            dict(
                text="Along the snowy path, Sam noticed Maya's fresh footprints leading ahead.",
                gold=graph_gold([("A", "B")], "before", "after"),
            ),
            dict(
                text="Along the snowy path, Maya noticed Sam's fresh footprints leading ahead.",
                gold=graph_gold([("B", "A")], "before", "after"),
            ),
        ],
        "Causal-physical trace cue: observing someone's footprints entails they passed earlier.",
    )

    # =========================================================================
    # CATEGORY 2: DURATION & TIMESCALE (longer / shorter)
    # =========================================================================

    add_scene(
        "duration_explicit_same_unit",
        "duration_timescale", "explicit_duration", "same_unit",
        "numeric", "nonperiodic",
        {"longer": "The bus ride was longer than the walk.",
         "shorter": "The bus ride was shorter than the walk."},
        ("longer", "shorter"),
        [
            dict(
                text="On the commute, the bus ride lasted 45 minutes and the walk lasted 20 minutes.",
                gold=duration_gold({"A": 45, "B": 20}, []),
            ),
            dict(
                text="On the commute, the bus ride lasted 20 minutes and the walk lasted 45 minutes.",
                gold=duration_gold({"A": 20, "B": 45}, []),
            ),
        ],
        "Calibration baseline: explicit durations in the same unit (minutes).",
    )

    add_scene(
        "duration_explicit_mixed_units",
        "duration_timescale", "explicit_duration", "mixed_units",
        "numeric", "nonperiodic",
        {"longer": "The movie was longer than the play.",
         "shorter": "The movie was shorter than the play."},
        ("longer", "shorter"),
        [
            dict(
                text="At the festival, the movie lasted 2 hours and the play lasted 90 minutes.",
                gold=duration_gold({"A": 120, "B": 90}, []),
            ),
            dict(
                text="At the festival, the movie lasted 90 minutes and the play lasted 2 hours.",
                gold=duration_gold({"A": 90, "B": 120}, []),
            ),
        ],
        "Unit-scale test: raw numbers (2 vs 90) oppose true duration (120 min vs 90 min).",
    )

    add_scene(
        "duration_clock_intervals",
        "duration_timescale", "clock_interval_duration", "daytime_intervals",
        "numeric", "nonperiodic",
        {"longer": "The seminar was longer than the tour.",
         "shorter": "The seminar was shorter than the tour."},
        ("longer", "shorter"),
        [
            dict(
                text="The seminar ran from 9:00 AM to 10:30 AM. The tour ran from 2:00 PM to 2:45 PM.",
                gold=duration_gold({"A": (9 * 60, 10 * 60 + 30), "B": (14 * 60, 14 * 60 + 45)}, []),
            ),
            dict(
                text="The seminar ran from 9:00 AM to 9:45 AM. The tour ran from 2:00 PM to 3:30 PM.",
                gold=duration_gold({"A": (9 * 60, 9 * 60 + 45), "B": (14 * 60, 15 * 60 + 30)}, []),
            ),
        ],
        "Requires computing elapsed durations from start/end times; earlier event is decoupled from longer event.",
    )

    add_scene(
        "duration_midnight_wrap_intervals",
        "duration_timescale", "clock_interval_duration", "midnight_wrap",
        "numeric", "periodic_anchored",
        {"longer": "The first watch was longer than the second watch.",
         "shorter": "The first watch was shorter than the second watch."},
        ("longer", "shorter"),
        [
            dict(
                text="Overnight, the first watch ran from 11:00 PM to 1:00 AM, and the second watch ran from 1:30 AM to 2:15 AM.",
                gold=duration_gold({"A": (23 * 60, 25 * 60), "B": (25 * 60 + 30, 26 * 60 + 15)}, []),
            ),
            dict(
                text="Overnight, the first watch ran from 11:30 PM to 12:15 AM, and the second watch ran from 1:00 AM to 3:00 AM.",
                gold=duration_gold({"A": (23 * 60 + 30, 24 * 60 + 15), "B": (25 * 60, 27 * 60)}, []),
            ),
        ],
        "Periodic midnight wrap-around inside duration computation.",
    )

    add_scene(
        "duration_update_extend_without_crossing",
        "duration_timescale", "duration_updates", "extend_without_crossing",
        "numeric", "nonperiodic",
        {"longer": "The debate is now longer than the panel.",
         "shorter": "The debate is now shorter than the panel."},
        ("longer", "shorter"),
        [
            dict(
                text="The debate is planned for 70 minutes and is extended by 15 minutes. The panel stays at 40 minutes.",
                gold=duration_gold({"A": 70, "B": 40}, [{"op": "extend", "event": "A", "delta": 15}]),
            ),
            dict(
                text="The debate is planned for 40 minutes and is extended by 15 minutes. The panel stays at 70 minutes.",
                gold=duration_gold({"A": 40, "B": 70}, [{"op": "extend", "event": "A", "delta": 15}]),
            ),
        ],
        "Blocks 'extended -> longer' heuristic: both contexts extend the debate by 15 minutes without crossing.",
    )

    add_scene(
        "duration_update_window_shift_preserve",
        "duration_timescale", "duration_updates", "time_shift_invariance",
        "numeric", "nonperiodic",
        {"longer": "The rehearsal is now longer than the lesson.",
         "shorter": "The rehearsal is now shorter than the lesson."},
        ("longer", "shorter"),
        [
            dict(
                text="The rehearsal runs from 9:00 AM to 10:30 AM and is moved 2 hours later to 11:00 AM to 12:30 PM. The lesson stays 2:00 PM to 3:00 PM.",
                gold=duration_gold(
                    {"A": (9 * 60, 10 * 60 + 30), "B": (14 * 60, 15 * 60)},
                    [{"op": "shift_window", "event": "A", "delta": 120}],
                ),
            ),
            dict(
                text="The rehearsal runs from 9:00 AM to 10:00 AM and is moved 2 hours later to 11:00 AM to 12:00 PM. The lesson stays 2:00 PM to 3:30 PM.",
                gold=duration_gold(
                    {"A": (9 * 60, 10 * 60), "B": (14 * 60, 15 * 60 + 30)},
                    [{"op": "shift_window", "event": "A", "delta": 120}],
                ),
            ),
        ],
        "Invariance control: translating an event's start and end equally does not alter its duration.",
    )

    add_scene(
        "duration_nonnumeric_shared_start",
        "duration_timescale", "interval_containment_duration", "shared_start",
        "nonnumeric", "nonperiodic",
        {"longer": "The movie was longer than the storm.",
         "shorter": "The movie was shorter than the storm."},
        ("longer", "shorter"),
        [
            dict(
                text="The movie and the storm began at the exact same moment. The storm ended while the movie was still playing.",
                gold=graph_gold([("A", "B")], "longer", "shorter"),
            ),
            dict(
                text="The movie and the storm began at the exact same moment. The movie ended while the storm was still going.",
                gold=graph_gold([("B", "A")], "longer", "shorter"),
            ),
        ],
        "Non-numeric duration comparison from synchronized start (temporal analog of one-to-one matching).",
    )

    add_scene(
        "duration_nonnumeric_nested",
        "duration_timescale", "interval_containment_duration", "strict_containment",
        "nonnumeric", "nonperiodic",
        {"longer": "The rain was longer than the parade.",
         "shorter": "The rain was shorter than the parade."},
        ("longer", "shorter"),
        [
            dict(
                text="The rain started before the parade began and did not stop until after the parade ended.",
                gold=graph_gold([("A", "B")], "longer", "shorter"),
            ),
            dict(
                text="The parade started before the rain began and did not end until after the rain stopped.",
                gold=graph_gold([("B", "A")], "longer", "shorter"),
            ),
        ],
        "Non-numeric strict interval containment entails strictly greater duration.",
    )

    # =========================================================================
    # CATEGORY 3: INTERVAL OVERLAP & SIMULTANEITY (during / after)
    # =========================================================================

    add_scene(
        "overlap_static_daytime_window",
        "interval_overlap", "static_window_overlap", "daytime_window",
        "numeric", "nonperiodic",
        {"during": "The bell rang during the class.",
         "after": "The bell rang after the class."},
        ("during", "after"),
        [
            dict(
                text="The class ran from 2:00 PM to 4:00 PM. The bell rang at 3:00 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 15 * 60),
            ),
            dict(
                text="The class ran from 2:00 PM to 4:00 PM. The bell rang at 4:30 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 16 * 60 + 30),
            ),
        ],
        "Calibration baseline: point event inside versus after a daytime clock interval.",
    )

    add_scene(
        "overlap_periodic_midnight_window",
        "interval_overlap", "static_window_overlap", "midnight_wrap",
        "numeric", "periodic_anchored",
        {"during": "The alarm sounded during the night shift.",
         "after": "The alarm sounded after the night shift."},
        ("during", "after"),
        [
            dict(
                text="The night shift ran from 10:00 PM to 2:00 AM. The alarm sounded at 12:30 AM.",
                gold=overlap_gold(22 * 60, 2 * 60, 0 * 60 + 30, span_anchor=21 * 60, cycle_len=1440),
            ),
            dict(
                text="The night shift ran from 10:00 PM to 2:00 AM. The alarm sounded at 2:30 AM.",
                gold=overlap_gold(22 * 60, 2 * 60, 2 * 60 + 30, span_anchor=21 * 60, cycle_len=1440),
            ),
        ],
        "Periodic midnight wrap-around for point-in-interval containment versus post-interval.",
    )

    add_scene(
        "overlap_update_point_rescheduled",
        "interval_overlap", "overlap_updates", "point_crosses_end",
        "numeric", "nonperiodic",
        {"during": "The announcement now happens during the meeting.",
         "after": "The announcement now happens after the meeting."},
        ("during", "after"),
        [
            dict(
                text="The meeting stays scheduled from 1:00 PM to 3:00 PM. The announcement is moved from 12:30 PM to 2:00 PM.",
                gold=overlap_gold(13 * 60, 15 * 60, 12 * 60 + 30, [{"op": "move_point", "time": 14 * 60}]),
            ),
            dict(
                text="The meeting stays scheduled from 1:00 PM to 3:00 PM. The announcement is moved from 12:30 PM to 3:30 PM.",
                gold=overlap_gold(13 * 60, 15 * 60, 12 * 60 + 30, [{"op": "move_point", "time": 15 * 60 + 30}]),
            ),
        ],
        "Point event moves later in both contexts, landing inside vs past the fixed span.",
    )

    add_scene(
        "overlap_update_span_boundary_moves",
        "interval_overlap", "overlap_updates", "span_end_shifts",
        "numeric", "nonperiodic",
        {"during": "The delivery now happens during the concert.",
         "after": "The delivery now happens after the concert."},
        ("during", "after"),
        [
            dict(
                text="The delivery stays at 3:30 PM. The concert starts at 2:00 PM and is extended to end at 4:00 PM.",
                gold=overlap_gold(14 * 60, 15 * 60, 15 * 60 + 30, [{"op": "move_span_end", "time": 16 * 60}]),
            ),
            dict(
                text="The delivery stays at 3:30 PM. The concert starts at 2:00 PM and is shortened to end at 3:00 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 15 * 60 + 30, [{"op": "move_span_end", "time": 15 * 60}]),
            ),
        ],
        "Reference interval end moves across a stationary point event.",
    )

    add_scene(
        "overlap_nonnumeric_event_sequence",
        "interval_overlap", "nonnumeric_boundaries", "clause_sequence_swap",
        "nonnumeric", "nonperiodic",
        {"during": "The phone rang during the lecture.",
         "after": "The phone rang after the lecture."},
        ("during", "after"),
        [
            dict(
                text="First the lecture began, then the phone rang, and then the lecture ended.",
                gold=interval_boundary_graph_gold([("S_start", "P"), ("P", "S_end")]),
            ),
            dict(
                text="First the lecture began, then the lecture ended, and then the phone rang.",
                gold=interval_boundary_graph_gold([("S_start", "S_end"), ("S_end", "P")]),
            ),
        ],
        "Exact same bag of words in C1 and C2; only boundary order distinguishes during vs after.",
    )

    add_scene(
        "overlap_nonnumeric_before_only",
        "interval_overlap", "nonnumeric_boundaries", "before_only_constraints",
        "nonnumeric", "nonperiodic",
        {"during": "The guest knocked during the recital.",
         "after": "The guest knocked after the recital."},
        ("during", "after"),
        [
            dict(
                text="The recital started before the guest knocked, and the guest knocked before the recital ended.",
                gold=interval_boundary_graph_gold([("S_start", "P"), ("P", "S_end")]),
            ),
            dict(
                text="The recital ran from start to finish first, and the recital ended before the guest knocked.",
                gold=interval_boundary_graph_gold([("S_start", "S_end"), ("S_end", "P")]),
            ),
        ],
        "Zero occurrences of 'during' or 'after' in context; both contexts use only 'before' constraints.",
    )

    # =========================================================================
    # THREE-WAY BOUNDARY DIAGNOSTICS (do not pool into forced binary eval)
    # =========================================================================

    add_scene(
        "boundary_order_reschedule",
        "chronology_order", "boundary_diagnostic", "delay_straddles_reference",
        "numeric", "nonperiodic",
        {"before": "The quiz now happens before the lab.",
         "same_time": "The quiz now happens at the same time as the lab.",
         "after": "The quiz now happens after the lab."},
        ("before", "same_time", "after"),
        [
            dict(
                text="On Monday, the quiz starts at 10:00 AM and is delayed by 1 hour. The lab stays at 12:00 PM.",
                gold=point_schedule_gold({"A": 10 * 60, "B": 12 * 60}, [{"op": "shift", "event": "A", "delta": 60}]),
            ),
            dict(
                text="On Monday, the quiz starts at 10:00 AM and is delayed by 2 hours. The lab stays at 12:00 PM.",
                gold=point_schedule_gold({"A": 10 * 60, "B": 12 * 60}, [{"op": "shift", "event": "A", "delta": 120}]),
            ),
            dict(
                text="On Monday, the quiz starts at 10:00 AM and is delayed by 3 hours. The lab stays at 12:00 PM.",
                gold=point_schedule_gold({"A": 10 * 60, "B": 12 * 60}, [{"op": "shift", "event": "A", "delta": 180}]),
            ),
        ],
        "Vary only the delay magnitude (1, 2, 3 hours): remain before, reach simultaneity, or cross to after.",
        related_pair_ids=["order_update_delay_without_crossing"],
        is_boundary=True,
    )

    add_scene(
        "boundary_duration_extend",
        "duration_timescale", "boundary_diagnostic", "extension_straddles_reference",
        "numeric", "nonperiodic",
        {"shorter": "The debate is now shorter than the panel.",
         "equal": "The debate is now the same length as the panel.",
         "longer": "The debate is now longer than the panel."},
        ("shorter", "equal", "longer"),
        [
            dict(
                text="The debate is planned for 40 minutes and is extended by 10 minutes. The panel stays at 60 minutes.",
                gold=duration_gold({"A": 40, "B": 60}, [{"op": "extend", "event": "A", "delta": 10}]),
            ),
            dict(
                text="The debate is planned for 40 minutes and is extended by 20 minutes. The panel stays at 60 minutes.",
                gold=duration_gold({"A": 40, "B": 60}, [{"op": "extend", "event": "A", "delta": 20}]),
            ),
            dict(
                text="The debate is planned for 40 minutes and is extended by 30 minutes. The panel stays at 60 minutes.",
                gold=duration_gold({"A": 40, "B": 60}, [{"op": "extend", "event": "A", "delta": 30}]),
            ),
        ],
        "Vary only the extension magnitude (10, 20, 30 min): remain shorter, reach equality, or exceed.",
        related_pair_ids=["duration_update_extend_without_crossing"],
        is_boundary=True,
    )

    add_scene(
        "boundary_interval_point",
        "interval_overlap", "boundary_diagnostic", "point_straddles_interval",
        "numeric", "nonperiodic",
        {"before": "The bell rang before the class.",
         "during": "The bell rang during the class.",
         "after": "The bell rang after the class."},
        ("before", "during", "after"),
        [
            dict(
                text="The class ran from 2:00 PM to 4:00 PM. The bell rang at 1:30 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 13 * 60 + 30),
            ),
            dict(
                text="The class ran from 2:00 PM to 4:00 PM. The bell rang at 3:00 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 15 * 60),
            ),
            dict(
                text="The class ran from 2:00 PM to 4:00 PM. The bell rang at 4:30 PM.",
                gold=overlap_gold(14 * 60, 16 * 60, 16 * 60 + 30),
            ),
        ],
        "Three-way Allen point-to-interval diagnostic: before, during, or after the same span.",
        related_pair_ids=["overlap_static_daytime_window"],
        is_boundary=True,
    )

    return scenes, boundaries


def recompute_gold(gold):
    basis = gold["basis"]
    if basis in ("exact_linear_time_arithmetic", "anchored_cyclic_arithmetic"):
        return point_schedule_gold(
            gold["initial"], gold["events"],
            span_anchor=gold["span_anchor"], cycle_len=gold["cycle_len"],
        )
    if basis == "exact_duration_arithmetic":
        return duration_gold(gold["initial"], gold["events"])
    if basis in ("exact_interval_overlap", "anchored_cyclic_interval_overlap"):
        return overlap_gold(
            gold["initial_span"][0], gold["initial_span"][1], gold["initial_point"],
            gold["events"], span_anchor=gold["span_anchor"], cycle_len=gold["cycle_len"],
        )
    if basis == "strict_order_transitivity":
        return graph_gold(gold["edges"], gold["positive_label"], gold["negative_label"])
    if basis == "interval_boundary_transitivity":
        return interval_boundary_graph_gold(gold["edges"])
    raise ValueError(f"Unknown gold basis: {basis}")


def validate(scenes, boundaries):
    all_scenes = scenes + boundaries
    ids = [s["scenario_id"] for s in all_scenes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate scenario IDs")
    for s in all_scenes:
        labels = [c["gold"]["relation"] for c in s["contexts"]]
        if sorted(labels) != sorted(s["concepts"]):
            raise ValueError(f"Incorrect outcome coverage in {s['scenario_id']}: {labels} vs {s['concepts']}")
        if len({c["text"] for c in s["contexts"]}) != len(labels):
            raise ValueError(f"Identical context texts with different labels in {s['scenario_id']}")
        if len({target_sentence(s, lbl) for lbl in s["concepts"]}) != len(s["concepts"]):
            raise ValueError(f"Duplicate target sentences in {s['scenario_id']}")
        for c in s["contexts"]:
            if recompute_gold(c["gold"]) != c["gold"]:
                raise ValueError(f"Stored gold disagrees with recomputed gold in {s['scenario_id']}")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    scenes, boundaries = build()
    validate(scenes, boundaries)
    OUT.mkdir(exist_ok=True)
    pairs, probes, boundary_probes = [], [], []

    for i, s in enumerate(scenes):
        c_a, c_b = s["concepts"]
        labels = (c_a, c_b) if i % 2 == 0 else (c_b, c_a)
        by_label = {c["gold"]["relation"]: c for c in s["contexts"]}
        row = dict(
            pair_id=s["scenario_id"],
            scene_cluster_id=s["scenario_group_id"],
            scenario_group_id=s["scenario_group_id"],
            category=s["category"],
            family=s["family"],
            subfamily=s["subfamily"],
            evidence_type=s["evidence_type"],
            periodicity=s["periodicity"],
            review_status=s["review_status"],
            Domain="custom-temporal-relations",
            ConceptA=c_a,
            ConceptB=c_b,
            TargetDiff="concept swap",
            Target1=target_sentence(s, labels[0]),
            Target2=target_sentence(s, labels[1]),
            target1_relation=labels[0],
            target2_relation=labels[1],
            correct_target_for_context1="Target1",
            correct_target_for_context2="Target2",
        )
        for j, lbl in enumerate(labels, 1):
            c = by_label[lbl]
            row[f"Context{j}"] = c["text"]
            row[f"gold{j}"] = c["gold"]
            probes.append(dict(
                probe_id=f"{s['scenario_id']}__{lbl}",
                pair_id=s["scenario_id"],
                scenario_group_id=s["scenario_group_id"],
                category=s["category"],
                family=s["family"],
                subfamily=s["subfamily"],
                evidence_type=s["evidence_type"],
                periodicity=s["periodicity"],
                context=c["text"],
                targets=[row["Target1"], row["Target2"]],
                correct_target_index=j - 1,
                correct_relation=lbl,
                gold=c["gold"],
                review_status=s["review_status"],
            ))
        pairs.append(row)

    for s in boundaries:
        labels = list(s["concepts"])
        for c in s["contexts"]:
            lbl = c["gold"]["relation"]
            boundary_probes.append(dict(
                probe_id=f"{s['scenario_id']}__{lbl}",
                boundary_set_id=s["scenario_id"],
                related_pair_ids=s.get("related_pair_ids", []),
                scenario_group_id=s["scenario_group_id"],
                category=s["category"],
                periodicity=s["periodicity"],
                context=c["text"],
                targets=[target_sentence(s, x) for x in labels],
                correct_target_index=labels.index(lbl),
                correct_relation=lbl,
                gold=c["gold"],
                review_status=s["review_status"],
            ))

    write_jsonl(OUT / "scenarios.jsonl", scenes + boundaries)
    write_jsonl(OUT / "pairs.jsonl", pairs)
    write_jsonl(OUT / "probes.jsonl", probes)
    write_jsonl(OUT / "boundary_probes.jsonl", boundary_probes)

    flat = [{k: v for k, v in r.items() if k not in ("gold1", "gold2")} for r in pairs]
    with (OUT / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    review = [
        "# Temporal relations pilot: complete review",
        "",
        f"Version {VERSION}. Authored pilot; all examples await user review. No models have been evaluated.",
        "",
        f"{len(pairs)} binary pairs ({len(probes)} contexts) across 3 core categories "
        f"(`chronology_order`, `duration_timescale`, `interval_overlap`), "
        f"followed by {len(boundaries)} three-way boundary sets ({len(boundary_probes)} contexts).",
        "",
    ]
    for s in scenes + boundaries:
        review += [
            f"## {s['scenario_id']}",
            "",
            f"**Category:** `{s['category']}` · **Family:** `{s['family']}` / `{s['subfamily']}`",
            f"**Evidence:** `{s['evidence_type']}` · **Periodicity:** `{s['periodicity']}`",
            f"**Purpose:** {s['purpose']}",
            "",
        ]
        if s.get("related_pair_ids"):
            review += [
                "**Related binary pairs:** " + ", ".join(s["related_pair_ids"]) +
                ". These boundary diagnostics reuse situations; do not pool them as independent cases.",
                "",
            ]
        for c in s["contexts"]:
            g = c["gold"]
            review += [
                f"**Expected: `{g['relation']}`**",
                "",
                c["text"],
                "",
                f"→ {target_sentence(s, g['relation'])}",
                "",
                f"Check: `{g['basis']}`; " + json.dumps(g, ensure_ascii=False),
                "",
            ]
    (OUT / "review.md").write_text("\n".join(review))

    files = [p for p in OUT.iterdir() if p.name != "manifest.json" and p.is_file()]
    context_ids = {}
    for p in probes + boundary_probes:
        context_ids.setdefault(p["context"], []).append(p["probe_id"])

    manifest = dict(
        version=VERSION,
        status="pilot_awaiting_user_review",
        evaluated=False,
        binary_pairs=len(pairs),
        binary_contexts=len(probes),
        boundary_sets=len(boundaries),
        boundary_contexts=len(boundary_probes),
        pairs_by_category=dict(Counter(s["category"] for s in scenes)),
        pairs_by_family=dict(Counter(s["family"] for s in scenes)),
        pairs_by_evidence_type=dict(Counter(s["evidence_type"] for s in scenes)),
        pairs_by_periodicity=dict(Counter(s["periodicity"] for s in scenes)),
        distinct_context_texts=len(context_ids),
        reused_context_groups=[ids for ids in context_ids.values() if len(ids) > 1],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        validation="passed: outcome coverage, temporal arithmetic, cyclic wrap-around, interval overlap, transitivity, unique IDs",
        file_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        k: manifest[k] for k in (
            "binary_pairs", "binary_contexts", "boundary_sets", "boundary_contexts",
            "pairs_by_category", "pairs_by_evidence_type", "pairs_by_periodicity",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
