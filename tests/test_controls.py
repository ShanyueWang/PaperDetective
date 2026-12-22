"""Held-out synthetic null controls. These measure behavior on these distributions only."""

import check_curves
import check_rng
import check_tables
import numpy as np
import pytest
from _core import CANDIDATE, CLEAR, UNKNOWN, VERIFIED
from _records import trace_python


def test_independent_curves_and_noisy_trends(tmp_path):
    rng = np.random.default_rng(370091)
    t = np.linspace(0, 1, 80)
    series = []
    for j in range(32):
        z = rng.normal(size=len(t))
        if j % 2:
            z = np.convolve(z, np.ones(5) / 5, mode="same")
        trend = 12 + 2 * t if j % 3 else 2 + 6 * (1 - np.exp(-4 * t))
        series.append({"id": f"independent-{j}", "x": t, "y": trend + z * 0.15, "error": 1e-6})
    r = check_rng.check({"series": series}, tmp_path, plot=False, chain=1)
    assert len(r["observations"]) == 32 and all(v["status"] == CLEAR for v in r["observations"])
    comparison = check_curves.check({"series": series}, tmp_path, plot=False)
    assert comparison["screen"]["line_pairs"] == 496
    assert not comparison["observations"]


def test_ordinary_independent_tables():
    rng = np.random.default_rng(90211)
    cols = [{"name": f"Task{i}", "direction": "max"} for i in range(8)]
    rows = [
        {"name": f"M{i}", "cells": [f"{v:.2f}" for v in rng.uniform(55, 90, size=8)]} for i in range(100)
    ]
    result = check_tables.check({"tables": [{"columns": cols, "rows": rows}]})
    assert result["screen"]["eligible_pairs"] == 4950
    assert not result["observations"] and not result["issues"]


def test_rounding_simulation():
    rng = np.random.default_rng(120031)
    for precision in (0, 1, 2, 3):
        for _ in range(125):
            values = rng.uniform(0, 100, size=rng.integers(3, 20))
            weights = rng.integers(1, 8, size=len(values))
            printed = [f"{v:.{precision}f}" for v in values]
            calc = {
                "kind": "weighted_mean",
                "weights": weights,
                "values": printed,
                "reported": f"{np.average(values, weights=weights):.{precision}f}",
            }
            assert check_tables.recompute(calc)["consistent"]
            assert check_tables.recompute(
                {
                    "kind": "sample_std",
                    "values": printed,
                    "reported": f"{np.std(values, ddof=1):.{precision}f}",
                }
            )["consistent"]


def test_paired_stream_is_conditional(tmp_path):
    rng = np.random.default_rng(123)
    n = 90
    x = np.arange(n)
    u = x / (n - 1)
    thick = 2 + np.sin(u * 5) + rng.normal(size=n)
    series = [{"id": "ref", "y": thick, "width": 2, "color": "sky", "panel": "example"}]
    for i in range(2):
        signal = thick + rng.normal(size=n) * (0.75 - 0.4 * u)
        signal[0] = thick[0]
        series.append({"id": f"trial{i}", "y": signal, "width": 0.5, "color": "sky", "panel": "example"})
    r = check_rng.check({"series": series}, tmp_path, seeds=[42, 123, 999], plot=False)
    paired = [v for v in r["observations"] if v["evidence"].get("conditional_on")]
    assert len(paired) == 2 and all(v["status"] == CANDIDATE for v in paired)
    for i, obs in enumerate(paired):
        ev = obs["evidence"]
        assert ev["conditional_on"] == "ref" and ev["excluded_indices"] == [0]
        assert ev["generator"]["seed"] == 123 and ev["generator"]["skip"] == (i + 1) * n
        assert ev["candidate"]["holdout"]["max_abs"] < 1e-10
        assert ev["candidate"]["parameters"] == pytest.approx([0.75, -0.4])


def test_no_numeric_pass_when_unresolved(tmp_path):
    data = {
        "series": [
            {"id": "scan", "y": np.arange(80), "method": "bitmap"},
            {"id": "constant", "y": np.ones(80)},
            {"id": "non-chart", "geometry_only": True, "y": np.random.default_rng(7).normal(size=80)},
        ]
    }
    result = check_rng.check(data, tmp_path, seeds=[7], plot=False)
    assert all(v["status"] == UNKNOWN for v in result["observations"])
    assert not [v for v in result["observations"] if v["status"] == VERIFIED]


def test_static_call_versus_comments():
    assert not trace_python('# rng.normal()\\n"np.random.randn(9)"', "plot.py")
    traced = trace_python("import random as r\nx=r.random()\nplot(x)\n", "plot.py")
    assert traced[0]["path"][0]["kind"] == "random"
