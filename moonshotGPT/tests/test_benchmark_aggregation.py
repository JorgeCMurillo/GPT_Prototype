import pytest

from data.quantitative_properties.report import DEFAULT_SUBCATEGORIES
from evaluation.aggregation import DOMAINS, quantitative_score, with_aggregates


@pytest.mark.parametrize("name", DEFAULT_SUBCATEGORIES)
def test_group_weight(name):
    scores = dict.fromkeys(DEFAULT_SUBCATEGORIES, 0.0)
    scores[name] = 1.0
    scores["additive_number_variants"] = 1.0
    assert quantitative_score(scores) == (1 / 12 if name.startswith("comparison_") else 1 / 6)


def test_incomplete_and_invalid_scores():
    scores = dict.fromkeys(DEFAULT_SUBCATEGORIES, 0.5)
    scores["static_cardinality"] = float("nan")
    with pytest.raises(ValueError):
        quantitative_score(scores)
    del scores["static_cardinality"]
    with pytest.raises(KeyError):
        quantitative_score(scores)


def test_equal_domains_and_original_quantitative_groups():
    def row(n, value):
        return dict(n=n, context=value, choice=1-value, context_both=0, choice_both=0,
                    same_answer=0, context_ties=0)

    assert len(set(DOMAINS)) == len(DOMAINS) == 12
    summary = {name: row(1, 0) for name in DOMAINS if name != "quantitative_properties"}
    summary.update({name: row(1, 1) for name in DEFAULT_SUBCATEGORIES})
    for key in ("additive_updates", "multiplicative_updates", "arithmetic_boundary_properties"):
        summary[key + "_original"] = row(1, 1)
        summary[key] = row(500, 0)
    summary["spatial_six"] = row(16380, 1)
    summary["everyday"] = row(35, 1)
    result = with_aggregates(summary)
    assert "overall" not in summary
    assert result["quantitative_properties"]["context"] == 1
    assert result["quantitative_properties"]["n"] == 7
    assert result["overall"]["context"] == 2/12
    assert result["overall"]["choice"] == 10/12
    assert result["overall"]["n"] == 16380 + 10 + 7
    assert "context_ties" not in result["overall"]
    del summary["temporal"]
    with pytest.raises(KeyError):
        with_aggregates(summary)
