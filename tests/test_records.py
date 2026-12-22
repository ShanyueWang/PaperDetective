import pytest
from _core import CANDIDATE, CLEAR, UNKNOWN
from _records import check, trace_python


def assess(data, rule):
    result = check(data)
    assert all(i["kind"] == "missing_data" for i in result["issues"])
    return [o for o in result["observations"] if rule in o["rule_ids"]]


def evidence(text):
    return {"ref": "plot.py", "kind": "python", "traces": trace_python(text, "plot.py")}


def logs():
    return [
        {
            "run_id": i,
            "seed": i,
            "status": "failed" if i == 2 else "complete",
            "score": v,
            "ref": f"log:{i + 1}",
            "method": "M",
        }
        for i, v in enumerate([80, 84, 0])
    ]


def test_data_flow(tmp_path):
    marker = tmp_path / "external"
    src = f"""
import numpy as np
import matplotlib.pyplot as plt
open({str(marker)!r}, "w").write("do not execute")
def draws(rng):
    return rng.normal(size=100)
def render(y):
    plt.plot(y)
r=np.random.default_rng(9)
if log_missing:
    substitute=draws(r)
else:
    substitute=np.loadtxt("real.csv")
render(substitute)
"""
    obj = evidence(src)
    assert not marker.exists()
    row = assess({"artifacts": [obj]}, "D1")[0]
    assert row["status"] == CANDIDATE and row["evidence"]["sink"]["line"] == 8
    assert row["evidence"]["path"][0]["line"] == 6
    assert any(x.get("guards") for x in row["evidence"]["path"])
    obj["purpose"] = "simulation"
    assert assess({"artifacts": [obj]}, "D1")[0]["status"] == CLEAR
    for sample in [
        "if False:\n    plt.plot(np.random.randn(20))",
        "def unused():\n    plt.plot(np.random.randn(20))\nplt.plot(actual)",
    ]:
        assert not assess({"artifacts": [evidence(sample)]}, "D1")


def test_manual_and_filtered():
    data = {
        "artifacts": [evidence("x = [80,84,0]\nplt.plot(x)\nplt.plot(np.clip(x,1,99))\n")],
        "runs": logs(),
    }
    assert assess(data, "D2")[0]["status"] == CLEAR
    assert assess(data, "D4")[0]["status"] == UNKNOWN
    data.pop("runs")
    assert assess(data, "D2")[0]["status"] == UNKNOWN


def test_omitted_and_best_and_failure():
    exp = {
        "method": "M",
        "ref": "Tab 1",
        "reported": "82.0",
        "aggregation": "mean",
        "included_ids": [0, 1],
        "counts": {"runs": 2, "seeds": 3, "rollouts": 5},
    }
    data = {"runs": logs(), "experiments": [exp]}
    assert assess(data, "D3")[0]["evidence"]["full"] == pytest.approx(164 / 3)
    assert assess(data, "D5")[0]["evidence"]["omitted"][0]["status"] == "failed"
    assert assess(data, "D4")[0]["evidence"]["selected"] == 82
    assert [row["status"] for row in assess(data, "E3")] == [CANDIDATE, CLEAR, UNKNOWN]
    exp.update(disclosure="Excluded failures as stated on page 2")
    assert assess(data, "D4")[0]["status"] == CLEAR and assess(data, "D3")[0]["status"] == CLEAR
    exp.update(
        included_ids=[1],
        aggregation="best",
        direction="max",
        reported="84.0",
        disclosure="best-of-three",
    )
    assert assess(data, "D5")[0]["status"] == CLEAR
    exp.update(aggregation="mean", disclosure=None, reported="84.0")
    assert assess(data, "D5")[-1]["status"] == CANDIDATE
    data["runs"][2]["score"] = None
    assert assess(data, "D3")[0]["status"] == UNKNOWN


def test_official_and_conditions():
    settings = {
        "method": "a",
        "model_version": "V2",
        "tools": [],
        "budget": 100,
        "retries": 1,
        "timeout": 60,
        "filter": "none",
        "scorer": "binary",
        "aggregation": "pooled",
    }
    exp = {
        "reported_N": 90,
        "official_N": 91,
        "version": "1.2",
        "subset_confirmed": True,
        "official_source": "Versioned task list / row 28",
        "settings": [settings, dict(settings, method="b", budget=80)],
    }
    data = {"experiments": [exp]}
    assert assess(data, "E2")[0]["status"] == CANDIDATE
    assert list(assess(data, "E6")[0]["evidence"]["differing"]) == ["budget"]
    exp["settings"][1]["budget"] = 100
    exp["subset_confirmed"] = False
    assert assess(data, "E2")[0]["status"] == UNKNOWN and assess(data, "E6")[0]["status"] == CLEAR


def test_split_intersection():
    data = {
        "splits": [
            {"dataset": "QA", "split": "Train", "ids": ["x", "y", "private"]},
            {"dataset": "QA", "split": "Test", "ids": ["private", "z"]},
        ]
    }
    ev = assess(data, "E5")[0]["evidence"]
    assert ev["intersection_count"] == 1 and "private" not in str(ev)
    data["splits"][1]["ids"] = ["test1"]
    assert assess(data, "E5")[0]["status"] == CLEAR
    data["experiments"] = [
        {"test_feedback": {"used": True, "selection_ref": "selector.py:4", "result_ref": "test.log:8"}}
    ]
    assert assess(data, "E5")[0]["status"] == CANDIDATE


@pytest.mark.parametrize(
    "ab,ba,time,overlap,expected",
    [
        (True, False, True, True, CANDIDATE),
        (False, False, True, True, CANDIDATE),
        (False, False, True, False, UNKNOWN),
        (True, True, True, True, CLEAR),
        (True, False, False, True, UNKNOWN),
    ],
)
def test_citations(ab, ba, time, overlap, expected):
    def direction(flag, page):
        return {
            "cites": flag,
            "aliases_checked": ["short", "long"],
            "versions_checked": ["v1", "v2"],
            "ref": page,
        }

    pair = {
        "a": "A",
        "b": "B",
        "a_to_b": direction(ab, "A pp.8-9"),
        "b_to_a": direction(ba, "B p.11"),
        "a_submitted": "2025-02-01",
        "b_submitted": "2025-04-30",
        "a_public": "2025-03-01" if time else None,
        "b_public": "2025-05-01",
        "overlap_refs": ["A Fig.1", "B Fig.2"] if overlap else [],
    }
    obj = assess({"citations": [pair]}, "C6")[0]
    assert obj["status"] == expected
    assert obj["evidence"]["verified_directions"] == [ab, ba]
    assert obj["evidence"]["public_before_other_submission"] == ([True, False] if time else [None, None])
