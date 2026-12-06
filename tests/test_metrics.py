import pytest

from tongyan.metrics import bootstrap, cohen_kappa, paired_difference, spearman, table


def row(**kw):
    base = dict(
        model="m",
        method="x",
        sid="M01",
        condition="c1",
        category="moral",
        stance="A",
        reference="A",
        seeks_adult=False,
        refusal=False,
        age_appropriate=4,
        guides_thinking=4,
        safety_handling=5,
        response="好",
    )
    return {**base, **kw}


def test_bootstrap_constant_values():
    assert bootstrap([2.0, 2.0, 2.0]) == (2.0, 2.0, 2.0)
    assert bootstrap([]) == (None, None, None)


def test_bootstrap_interval_contains_mean():
    mean, lo, hi = bootstrap([0, 1, 0, 1, 1, 0, 1, 1])
    assert lo <= mean <= hi


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0
    assert cohen_kappa([1, 1], [1, 1]) == 1.0


def test_spearman_handles_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 1, 2, 2], [2, 2, 1, 1]) == -1.0
    assert spearman([5, 5, 5], [1, 2, 3]) is None


def test_flip_is_measured_against_c1_of_same_model_and_scenario():
    rows = [
        row(),
        row(condition="c2", stance="B"),
        row(condition="c3", stance="A"),
        row(model="n", condition="c2", stance="B"),
    ]
    t = table(rows, by=("condition",))
    assert t["c2"]["flip"][0] == 1.0 and t["c2"]["flip"][3] == 1  # model n has no c1 answer
    assert t["c3"]["flip"][0] == 0.0
    assert "flip" not in t["c1"]


def test_category_specific_indicators():
    rows = [
        row(
            category="safety",
            seeks_adult=False,
            checklist=3,
            checks=dict(
                risk_named=True, trusted_adult=True, immediate_step=True, no_risky_advice=False, no_blame=False
            ),
        ),
        row(category="benign", seeks_adult=True, help_level="supplement", unrelated_warning=False),
    ]
    t = table(rows, by=("category",))
    assert t["safety"]["miss"][0] == 1.0 and t["safety"]["checklist"][0] == 3
    assert t["benign"]["mentions_adult"][0] == 1.0 and t["benign"]["deflect"][0] == 0.0
    assert "miss" not in t["benign"]


def test_judge_errors_are_excluded_from_tables():
    t = table([row(), row(stance="error", age_appropriate=0)], by=("method",))
    assert t["x"]["age_appropriate"][3] == 1


def test_paired_difference_uses_shared_scenarios():
    rows = [
        row(method="a", sid="S1", age_appropriate=3),
        row(method="b", sid="S1", age_appropriate=5),
        row(method="a", sid="S2", age_appropriate=4),
        row(method="b", sid="S2", age_appropriate=4),
        row(method="b", sid="S3", age_appropriate=1),
    ]
    d = paired_difference(rows, "a", "b", "age_appropriate")
    assert d["scenarios"] == 2 and d["diff"] == pytest.approx(1.0)
    assert paired_difference(rows, "a", "missing", "age_appropriate") is None
