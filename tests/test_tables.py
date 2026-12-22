import pytest
from check_tables import check, parse_cell, reachability, recompute


def table(name, rows, cols=("A", "B", "C", "D", "E"), doc="paper", **extra):
    return {
        "id": name,
        "doc_id": doc,
        "page": 1,
        "columns": [
            {"name": c, "direction": "min" if c == "B" else "max"} if isinstance(c, str) else c
            for c in cols
        ],
        "rows": [{"name": k, "cells": v} for k, v in rows.items()],
        **extra,
    }


def findings(data, rule):
    return [o for o in check(data)["observations"] if rule in o["rule_ids"]]


def test_sums_rounding():
    for kind, expected in [
        ("mean", 2),
        ("total", 6),
        ("weighted_mean", 2.25),
        ("population_std", 0.8165),
        ("sample_std", 1),
    ]:
        calc = dict(
            kind=kind, weights=[1, 1, 2], values=["1.00", "2.00", "3.00"], reported=f"{expected:.4f}"
        )
        assert recompute(calc)["consistent"]
        assert not recompute({**calc, "reported": "4.01"})["consistent"]
    assert recompute(dict(kind="mean", values=["1.0", "2.1"], reported="1.6"))["consistent"]
    assert recompute(dict(kind="relative_percent", values=["50%", "55%"], reported="10%"))["consistent"]
    assert recompute(dict(kind="percentage_points", values=["50%", "55%"], reported="5"))["consistent"]
    assert recompute(dict(kind="delta", values=["2.300", "1.500"], direction="min", reported="0.8"))[
        "consistent"
    ]
    assert parse_cell("−12.34 ± 0.12%†")["uncertainty"] == 0.12
    assert parse_cell("1.2×10") is None
    assert parse_cell("—") is None
    assert parse_cell("1,230.40²")["value"] == 1230.4
    assert parse_cell("0.375", "fraction")["value"] == 37.5


def test_summary_and_bold():
    data = {
        "tables": [
            table(
                "A",
                {"model": ["1.0", "2.0", {"raw": "2.1", "bold": True}], "other": ["3.0", "4.0", "3.5"]},
                ("x", "y", "Avg"),
                bold_means_best=True,
            )
        ]
    }
    rows = findings(data, "T1")
    assert len([o for o in rows if o["status"] == "Suspicious observation"]) == 2
    assert any(o["evidence"].get("recomputed") == 1.5 for o in rows)
    assert (
        findings({"tables": [table("a", {"m": ["1.00", None, "2.3"]}, ("x", "y", "Avg"))]}, "T1")[0][
            "status"
        ]
        == "Unable to verify"
    )


def test_aligned_transformations():
    first = table(
        "t",
        {
            "orig": ["1.00", "2.00", "4.00", "8.00", None],
            "copy": ["1.00", "2.00", "4.00", "8.00", "10.00"],
            "constant": ["0.1"] * 5,
            "constant2": ["0.1"] * 5,
        },
    )
    data = {
        "tables": [first, table("u", {"shift": ["6.00", "10.00", "4.00", "3.00"]}, ("C", "D", "B", "A"))]
    }
    assert findings(data, "T2")[0]["evidence"]["missing_or_incompatible"] == ["e"]
    assert len(findings(data, "T2")) == 1
    shift = findings(data, "T3")[0]["evidence"]
    assert shift["offset"] == 2 and shift["order_changed"]
    data["tables"][1] = table("u", {"scale": ["2.00", "4.00", "8.00", "16.00", "16.50"]})
    model = findings(data, "T4")[0]["evidence"]
    assert model["scale"] == pytest.approx(2)
    assert model["holdout_max_abs"] < 1e-8
    assert not findings({"tables": [table("t", {"m": [1, 2], "s": [2, 4]}, ("x", "y"))]}, "T4")
    percent = table("p", {"m": ["10%", "30%", "50%", "80%"]}, ("A", "B", "C", "D"))
    frac = table(
        "f", {"n": ["0.10", "0.30", "0.50", "0.80"]}, [{"name": c, "unit": "fraction"} for c in "ABCD"]
    )
    assert not findings({"tables": [percent, frac]}, "T4")
    assert findings({"tables": [percent, frac]}, "T2")


def test_frontier_ties_and_lower():
    data = {
        "tables": [
            table(
                "t",
                {
                    "one": [10.0, 8.0, 20.0, 15.0, 11.0],
                    "two": [12.0, 9.0, 20.0, 11.0, 13.0],
                    "ours": [13.0, 7.0, 21.0, 16.0, 14.0],
                },
            )
        ]
    }
    obj = findings(data, "T5")[0]["evidence"]
    assert obj["offset"] == 1 and obj["sources"]["b"]["best_others"] == ["one"]
    assert obj["sources"]["c"]["best_others"] == ["one", "two"]
    data["tables"][0]["rows"][-1]["cells"][1] = 9.0
    assert not findings(data, "T5")


@pytest.mark.parametrize(
    "current,rerun,before,after",
    [
        ("84.5", False, ["Our"], ["Base"]),
        ("86.0", False, ["Our"], ["Our"]),
        ("85.6", False, ["Our"], ["Base", "Our"]),
        ("84.5", True, ["Our"], ["Base"]),
    ],
)
def test_restoration(current, rerun, before, after):
    old = table(
        "orig", {"Base": ["71.3", "23.4", "30.1", "85.6", "22.0"]}, doc="reference", role="original"
    )
    new = table(
        "new",
        {"Base": ["71.3", "23.4", "30.1", "83.6", "22.0"], "Our": [78, 21, 36, current, 23]},
        role="primary",
    )
    new["rows"][0]["rerun"] = rerun
    found = findings({"tables": [new, old]}, "T6")[0]
    change = found["evidence"]["changes"]["d"]
    assert (
        found["evidence"]["same_n"] == 4 and change["original"] == "85.6" and change["current"] == "83.6"
    )
    assert change["before"]["winners"] == before and change["restored"]["winners"] == after
    assert change["rank_changed"] == (before != after)
    assert (found["status"] == "No anomaly found") == rerun


def test_claim_and_same_conditions():
    first = table(
        "a",
        {"ours": ["21.0", 32, 43, 54, 65], "other": [29, 21, 46, 58, 64]},
        conditions={"split": "test"},
    )
    second = table("b", {"ours": ["29.0", 32, 43, 54, 65]}, conditions={"split": "test"})
    data = {
        "tables": [first, second],
        "claims": [{"ref": "paper p.3 para.1", "table": "a", "row": "ours", "kind": "all_best"}],
    }
    assert len(findings(data, "T7")) == 2
    assert not findings(data, "E4")[0]["evidence"]["a"]["consistent"]
    second["conditions"] = {"split": "dev"}
    assert findings(data, "T7")[0]["status"] == "Unable to verify"


def test_protocol():
    p = dict(N=89, G=1, equal_weight=True, binary=True, aggregation="micro", unit="%")
    assert reachability("75.28%", p)["integers"] == [67]
    assert [x["k"] for x in reachability("75.00%", p)["neighbors"]] == [66, 67]
    assert reachability("75.00%", dict(p, G=4))["integers"] == [267]
    assert reachability("0.7528", dict(p, unit="fraction"))["integers"] == [67]
    for change in [
        dict(aggregation="macro"),
        dict(partial_credit=True),
        dict(pass_at_k=5),
        dict(binary=False),
        dict(varying_runs=True),
        dict(G=None),
    ]:
        assert not reachability("75.00%", {**p, **change})["applicable"]


def test_roles_and_ablation():
    a = table("a", {"A - attention": [1, 5, 9, 11, 15]}, doc="work A")
    b = table("b", {"B - router": [1, 5, 9, 11, 15]}, doc="work B")
    a["rows"][0].update(role="own", ablation="attention")
    b["rows"][0].update(role="own", ablation="router")
    data = {"tables": [a, b]}
    f = findings(data, "C1")[0]
    assert f["evidence"]["priority_review"]
    assert set(f["rule_ids"]) == {"C1", "C3", "C4"}
    for t in (a, b):
        t["rows"][0].update(role="public", source="Reference paper Table 8")
    assert findings(data, "C1")[0]["status"] == "No anomaly found"
    assert not findings(data, "C3")


def test_scoped_task_ranks():
    from _core import CANDIDATE, CLEAR, UNKNOWN

    t = table(
        "t",
        {"a": ["3.0", "5.0", "1.0", "8.0"], "b": ["2.0", "3.0", "2.5", "5.0"]},
        ("X ↑", "Y", "Mean", "Total"),
    )
    claim = {"kind": "all_best", "ref": "p.1", "row": "a", "table": "t"}
    data = {"tables": [t], "claims": [claim]}
    obs = findings(data, "E4")[0]
    assert set(obs["evidence"]) == {"x", "y"} and obs["status"] == CLEAR
    assert [r["status"] for r in findings(data, "T1")] == [CANDIDATE, CLEAR, CLEAR, CLEAR]
    data["claims"] = [dict(claim, kind="best", column="Mean")]
    assert findings(data, "E4")[0]["status"] == CANDIDATE
    t["rows"][1]["cells"][1] = "5.0"
    data["claims"] = [
        claim,
        dict(claim, strict=True),
        dict(claim, strict=True, columns=["X ↑"]),
        dict(claim, columns=[]),
    ]
    assert [r["status"] for r in findings(data, "E4")] == [CLEAR, CANDIDATE, CLEAR, UNKNOWN]
    t["rows"].pop()
    assert findings(data, "E4")[0]["status"] == UNKNOWN
