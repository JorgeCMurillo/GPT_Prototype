"""Unit tests for the habituality-adverb shortcut and balance audit."""
import pytest

from diagnostics.custom_benchmark_audit import habituality


def test_temporal_habituality_distinguishes_quantifier_every():
    # Universal quantifier "every answer" is NOT a temporal habituality cue.
    assert habituality.extract_habituality_cues("Expert coder Eli knows every answer.") == []
    # Temporal frequency "every evening" IS a temporal habituality cue.
    assert habituality.extract_habituality_cues("Mia studies alone every evening.") == ["every evening"]
    assert habituality.extract_habituality_cues(
        "On free Sundays, Eli usually joins friends."
    ) == ["on free sundays", "usually"]


def test_habituality_rules_are_permutation_equivariant():
    rows, _ = habituality.load_suite_rows("social_properties")
    for row in rows[::max(1, len(rows) // 40)]:
        c = (row["Context1"], row["Context2"])
        t = (row["Target1"], row["Target2"])
        raw = habituality.matrices(c, t)
        for flip_c, flip_t, order in (
            (True, False, (2, 3, 0, 1)),
            (False, True, (1, 0, 3, 2)),
        ):
            alt = habituality.matrices(c[::-1] if flip_c else c, t[::-1] if flip_t else t)
            for rule, values in raw.items():
                assert alt[rule] == [values[i] for i in order], (row["pair_id"], rule)


def test_habituality_detects_synthetic_asymmetry_and_pressure():
    # Synthetic pair where C1 has habituality and C2 has situational pressure,
    # while T1 is affirmative and T2 is negated.
    c = (
        "Maya usually returns borrowed tools on time.",
        "Maya was required once to return tools on time.",
    )
    t = ("Maya is dependable.", "Maya is not dependable.")
    mat = habituality.matrices(c, t)
    for axis in ("completion_choice", "context_sensitivity"):
        assert habituality.judge(mat["habituality_presence"], axis) == (1, 1)
        assert habituality.judge(mat["habituality_vs_pressure"], axis) == (1, 1)


def test_social_properties_passes_zero_strict_grids_on_habituality_rules():
    rows, _ = habituality.load_suite_rows("social_properties")
    res = habituality.audit_rows(rows, "social_properties")
    assert res["total_pairs"] == 647
    for axis in ("completion_choice", "context_sensitivity"):
        for rule in habituality.RULES:
            stats = res["rules"][axis][rule]
            assert stats["grids_total"] == 8
            assert stats["grids_passed"] == 0, (axis, rule, stats["passed_grid_ids"])
