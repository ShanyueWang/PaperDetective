import numpy as np
import pytest
from check_curves import check, grid


def line(name, y, **extra):
    return {"id": name, "y": y, "error": 1e-6, **extra}


def obs(data, rule, out, **kwargs):
    return [o for o in check(data, out, **kwargs)["observations"] if rule in o["rule_ids"]]


def test_local_and_global(tmp_path):
    rng = np.random.default_rng(605)
    x = np.arange(90)
    y = 1 + x * 0.1 + rng.normal(0, 0.4, 90)
    local = rng.normal(size=90)
    local[20:51] = y[32:63] * 0.9 - 3
    data = {
        "series": [
            line("a", y, x=x, doc_id="d", label="initial"),
            line("b", 2.4 * y + 2, x=x * 3 + 7, doc_id="e", label="reported"),
            line("c", local, x=x, doc_id="d"),
            line("d", 1 + x * 0.1 + rng.normal(0, 0.4, 90), doc_id="d"),
        ]
    }
    found = obs(data, "F3", tmp_path)
    global_pair = next(o for o in found if o["source_refs"] == ["a", "b"])
    ev = global_pair["evidence"]
    assert ev["x_scale"] == pytest.approx(3)
    assert ev["y_scale"] == pytest.approx(2.4)
    assert ev["points"] == 90 and ev["after"]["max_abs"] < 1e-9
    assert ev["labels"] == ["initial", "reported"] and "C2" in global_pair["rule_ids"]
    assert (tmp_path / ev["plot"]).exists()
    local_pair = next(o for o in found if o["source_refs"] == ["a", "c"])
    assert local_pair["evidence"]["left_indices"] == [32, 62]
    assert not [o for o in found if "d" in o["source_refs"]]
    assert not obs({"series": [line("a", x), line("b", x + 1)]}, "F3", tmp_path)


def test_shared_noise(tmp_path):
    x = np.arange(50)
    y = np.random.default_rng(11).normal(size=len(x))
    data = {"series": [line("a", 2 * x + y), line("b", -3 * x + np.roll(y, 3))]}
    lag = obs(data, "F4", tmp_path)[0]
    assert lag["evidence"]["lag"] == 3 and lag["status"] == "Suspicious observation"
    for s in data["series"]:
        s["paired_source"] = "same initialization"
    assert obs(data, "F4", tmp_path)[0]["status"] == "No anomaly found"


@pytest.mark.parametrize("kind", ["mean", "sd", "sem", "ci"])
def test_summaries(kind, tmp_path):
    from scipy.stats import t

    rng = np.random.default_rng(32)
    a = rng.normal(size=(3, 30))
    group = {"members": ["a", "b", "c"], "kind": kind, "confirmed": True, "ref": "p.2 Fig 3 (left)"}
    series = [line(name, y) for name, y in zip("abc", a)]
    avg = a.mean(axis=0)
    if kind == "mean":
        group["target"] = "reported"
        series.append(line("reported", avg))
        rule = "F5"
    else:
        rule = "F6"
        group.update(n=3, ddof=1, lower="low", upper="high", level=0.95, distribution="t")
        err = a.std(axis=0, ddof=1)
        if kind in ("sem", "ci"):
            err /= np.sqrt(3)
        if kind == "ci":
            err *= t.ppf(0.975, 2)
        series.extend([line("low", avg - err), line("high", avg + err)])
    data = {"series": series, "groups": [group]}
    assert obs(data, rule, tmp_path, plot=False)[0]["status"] == "No anomaly found"
    series[-1]["y"][8] += 0.1
    row = obs(data, rule, tmp_path)[0]
    assert row["status"] == "Verified anomaly" and row["evidence"]["comparisons"][-1]["max_at"] == 8
    group["confirmed"] = False
    assert obs(data, rule, tmp_path, plot=False)[0]["status"] == "Suspicious observation"
    if kind != "mean":
        group.pop("n")
        assert obs(data, rule, tmp_path, plot=False)[0]["status"] == "Unable to verify"


def test_scatter_occlusion(tmp_path):
    x, y = np.random.default_rng(11).normal(size=(2, 145))
    ids = np.random.default_rng(3).permutation(len(x))[:-6]
    data = {
        "series": [
            line("original", y, x=x, kind="scatter"),
            line("copy", x[ids] * 2 - 1, x=5 - y[ids], kind="scatter"),
        ]
    }
    ev = obs(data, "F7", tmp_path)[0]["evidence"]
    assert ev["matched"] == len(ids) and ev["unmatched"] == [6, 0]
    assert len(set(ev["pairs"][:, 1])) == len(ids)
    data["series"][1]["x"] = np.random.default_rng(6).normal(size=len(ids))
    assert not obs(data, "F7", tmp_path)


def test_end_claims_and_grid(tmp_path):
    a = line("m", [1, 3, 2], split="test", checkpoint="final")
    data = {
        "series": [a],
        "claims": [
            {"series": "m", "kind": k, "value": v, "ref": "Tab 2"}
            for k, v in [("max", 3), ("final", 3), ("count", 3), ("trend", "increasing")]
        ],
    }
    data["claims"].append({"series": "m", "kind": "final", "value": 3, "ref": "Tab 3", "split": "dev"})
    assert [o["status"] for o in obs(data, "F9", tmp_path)] == [
        "No anomaly found",
        "Suspicious observation",
        "No anomaly found",
        "No anomaly found",
        "Unable to verify",
    ]
    x, y, e = grid([a, line("other", [4, 5], x=[0, 2])])
    assert list(x) == [0, 2]
    assert list(y[0]) == [1, 2]
