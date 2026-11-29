import pandas as pd

from evaluation import ewok


def test_completion_average_keeps_official_and_symmetric_scores_distinct(monkeypatch):
    monkeypatch.setattr(ewok, "ewok_df", pd.DataFrame({"Domain": ["a", "b"]}))
    records = [
        {"domain": "a", "margin_official_m1": 1.0, "margin_symmetric_m2": -1.0, "margin_combined": 0.0},
        {"domain": "b", "margin_official_m1": -1.0, "margin_symmetric_m2": 1.0, "margin_combined": 0.0},
        {"domain": "b", "margin_official_m1": -1.0, "margin_symmetric_m2": -1.0, "margin_combined": -1.0},
    ]

    summary = ewok._summarize_babylm_completion_choice_metrics(records, margin_eps=1e-6)

    assert summary["domain_scores_full"]["average"] == (0.5, 0.25)
