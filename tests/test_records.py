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


def test_trajectory_reproduction_and_disclosed_transforms(tmp_path):
    import numpy as np
    import scipy.signal

    raw = np.array([0.43, 0.49, 0.51, 0.42, 0.69, 0.55, 0.48, 0.64])
    trial2 = raw + np.array([0.04, 0.02, 0.0, -0.03, 0.05, 0.04, 0.01, 0.02])
    mu = (raw + trial2 * 3) / 4
    observed = scipy.signal.lfilter([0.25], [1, -0.75], mu, zi=[0.75 * mu[0]])[0]

    def source(k, y):
        return {
            "id": k,
            "y": y,
            "ref": "curves.csv",
            "method": "source",
            "space": "data",
            "unit": "fraction",
            "split": "test",
        }

    target = {
        "id": "t",
        "space": "data",
        "unit": "fraction",
        "split": "test",
        "y": observed,
        "error": 1e-6,
    }
    spec = {
        "members": ["A", "B"],
        "target": "t",
        "aggregation": "weighted_mean",
        "weights": [1, 3],
        "transform": {"kind": "ewma", "alpha": 0.25},
    }
    exp = {"ref": "p.7 Figure 3", "trajectory": spec}
    data = {"series": [source("A", raw), source("B", trial2), target], "experiments": [exp]}
    result = check(data, tmp_path)
    d3, d4 = result["observations"]
    assert d3["status"] == CLEAR and d4["status"] == CANDIDATE
    assert d3["evidence"]["after"]["max_abs"] < 1e-10
    assert d4["evidence"]["before"]["max_abs"] > 0.05
    assert (tmp_path / d3["evidence"]["comparisons"][0]["plot"]).is_file()
    exp["disclosure"] = "EWMA over weighted run mean, alpha=0.25"
    assert assess(data, "D4")[0]["status"] == CLEAR
    target["y"] = observed[:-1]
    assert assess(data, "D3")[0]["status"] == UNKNOWN
    target.update(y=observed, split="dev")
    assert assess(data, "D3")[0]["status"] == UNKNOWN
    target.update(split="test", y=observed)
    spec.update(transform={"kind": "trailing_mean", "window": 3})
    target["y"] = [mu[max(0, i - 2) : i + 1].mean() for i in range(len(mu))]
    assert assess(data, "D3")[0]["status"] == CLEAR
    spec.update(transform={"kind": "clip", "low": 0.47, "high": 0.60})
    target["y"] = np.clip(mu, 0.47, 0.60)
    assert assess(data, "D3")[0]["status"] == CLEAR
    spec.update(weights=[-1, 2])
    assert assess(data, "D3")[0]["status"] == UNKNOWN


def test_split_versions_remain_distinct():
    inputs = [
        {"dataset": "QA", "version": "2025", "split": "train", "ids": ["shared"]},
        {"dataset": "QA", "version": "2026", "split": "test", "ids": ["shared"]},
    ]
    assert not assess({"splits": inputs}, "E5")
    inputs[0]["version"] = "2026"
    assert assess({"splits": inputs}, "E5")[0]["status"] == CANDIDATE


@pytest.mark.parametrize("ext", ["csv", "jsonl"])
def test_long_logs_and_source_lines(tmp_path, ext):
    import json

    from _core import bundle
    from _records import ingest

    records = [
        {"run_id": tag, "method": "M", "dataset": "QA", "version": v, "step": j, "score": j * 2 + offset}
        for j in range(4)
        for tag, v, offset in [("one", "v1", 1), ("two", "v1", 5), ("one", "v2", 9)]
    ]
    data = bundle()
    path = tmp_path / ("steps." + ext)
    if ext == "csv":
        path.write_text(
            ",".join(records[0]) + "\n" + "".join(",".join(map(str, r.values())) + "\n" for r in records)
        )
    else:
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    ingest(path, {"source": path.name, "id": "log"}, data)
    assert not data["runs"] and len(data["series"]) == 3 and not data["issues"]
    one, two, revised = data["series"]
    assert one["id"] != revised["id"] and one["x"] == [0, 1, 2, 3]
    target = dict(id="plot", y=[3, 5, 7.2, 9], version="v1", space="data", unit="axis units")
    data["series"].append(target)
    spec = dict(target="plot", members=[one["id"], two["id"]], aggregation="mean")
    data["experiments"] = [dict(ref="Fig 2", trajectory=spec)]
    r = assess(data, "D3")[0]
    assert r["status"] == CANDIDATE
    at = 8 if ext == "csv" else 7
    rec = r["evidence"]["sample"][1]
    assert rec["step"] == 2 and rec["record_refs"] == [f"{path.name}:{at}", f"{path.name}:{at + 1}"]
    assert r["evidence"]["comparisons"][0]["max_abs"] == pytest.approx(0.2)
    spec.update(members=[one["id"], revised["id"]])
    assert assess(data, "D3")[0]["status"] == UNKNOWN


def test_versioned_logs_and_incomplete_feedback():
    rows = [
        dict(method="A", version=v, run_id=i, score=score, ref=f"data:{i}")
        for i, (v, score) in enumerate([("v1", 83), ("v2", 85)])
    ]
    claim = dict(method="A", ref="p.3", reported="83.0", aggregation="mean")
    source = dict(runs=rows, experiments=[claim])
    assert all(x["status"] == UNKNOWN for x in assess(source, "D3"))
    claim["version"] = "v1"
    resolved = assess(source, "D3")
    assert len(resolved) == 1 and resolved[0]["evidence"]["target"] == 83
    claim["test_feedback"] = dict(selection_ref="selector:3", result_ref="log:5")
    assert assess(source, "E5")[0]["status"] == UNKNOWN
    claim["test_feedback"]["used"] = False
    assert assess(source, "E5")[0]["status"] == CLEAR
    splits = [
        dict(dataset="QA", split=s, ids=[i], ref=ref)
        for s, i, ref in [("train", "other", "a:1"), ("train", "q17", "a:2"), ("test", "q17", "b:9")]
    ]
    ev = assess(dict(splits=splits), "E5")[0]
    assert sorted(ev["source_refs"]) == ["a:2", "b:9"] and "q17" not in str(ev)
