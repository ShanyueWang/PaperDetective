import random

import check_rng
import numpy as np
import pytest


def signals(seed):
    legacy = np.random.RandomState(seed)
    modern = np.random.default_rng(7)
    n = 101
    t = np.linspace(0, 1, n)
    py = random.Random(2024)
    a = legacy.normal(size=n)
    b = legacy.normal(size=n)
    return [
        10 + 3 * t + 0.3 * a,
        7 + 2 * np.exp(-3.7 * t) + 0.25 * np.convolve(b, np.ones(5) / 5, mode="same"),
        11 + 0.7 * modern.uniform(size=n),
        20 + 3 * t + 0.7 * np.exp(-2.5 * t) * modern.uniform(size=n) + 0.2 * (t >= 0.5),
        6.2 - 0.5 * t + 0.2 * np.array([py.gauss(0, 1) for _ in t]),
    ]


def make(values, **extras):
    return {"series": [{"id": f"s{i}", "y": v, "error": 1e-7, **extras} for i, v in enumerate(values)]}


def test_unknown_streams(tmp_path):
    res = check_rng.check(make(signals(42)), tmp_path)
    for row, expected in zip(
        res["observations"],
        [
            ("RandomState", 42, 0),
            ("RandomState", 42, 101),
            ("default_rng", 7, 0),
            ("default_rng", 7, 101),
            ("random.Random", 2024, 0),
        ],
        strict=True,
    ):
        ev = row["evidence"]
        g = ev["generator"]
        assert (g["engine"], g["seed"], g["skip"]) == expected
        assert ev["candidate"]["holdout"]["max_abs"] < 1e-7, g
        assert ev["classification"] == "within extraction precision"
        assert ev["holdout_indices"] == [75, 100]
        assert min(c["holdout"]["rmse"] for c in ev["wrong_seed_controls"]) > 1e-3
        assert (tmp_path / ev["plot"]).stat().st_size > 1000
    assert ["s0", "s1"] in res["streams"][0]["adjacent_pairs"]


def test_offset_simulated(tmp_path):
    seq = np.random.default_rng(17).normal(size=95)[15:]
    obj = check_rng.check(make([seq], purpose="simulation"), tmp_path, seeds=[17, 18], skips=[0, 15])[
        "observations"
    ][0]
    assert obj["status"] == "No anomaly found" and obj["evidence"]["generator"]["skip"] == 15
    assert obj["evidence"]["classification"] == "within extraction precision"


def test_holdout_not_used_in_selection(tmp_path):
    seq = signals(42)[0]
    ev1 = check_rng.check(make([seq]), tmp_path, plot=False)["observations"][0]["evidence"]
    seq[75:] += np.arange(26) * 0.43
    ev2 = check_rng.check(make([seq]), tmp_path, plot=False)["observations"][0]["evidence"]
    assert ev1["generator"] == ev2["generator"]
    assert ev1["candidate"]["parameters"] == pytest.approx(ev2["candidate"]["parameters"])
    assert ev2["classification"] == "trend only or no match"


def test_negative_controls(tmp_path):
    data = make([np.linspace(2, 4, 50), np.random.default_rng(654321).normal(size=50), np.arange(6)])
    res = check_rng.check(data, tmp_path, plot=False)
    assert not [o for o in res["observations"] if o["status"] == "Suspicious observation"]
    assert res["attempts"] > 0
    assert check_rng.check(data, tmp_path, budget=1)["execution"] == "missing_data"
