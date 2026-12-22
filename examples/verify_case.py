"""Post-hypothesis regression only. Never used by the installed detector.

The model family is specified by ETH SRI's public diagram for Figure 4(b).
Fit its two unspecified coefficients per group with the first 75 observations only.
Quantify the unmodified model, then report the shared initial point separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

REFERENCE = (
    "https://www.sri.inf.ethz.ch/assets/blog/iclr2027-irregularities/pIJ0FMoWhq/t2_code_orpo.webp"
)


def stats(delta):
    return {
        "max_abs": float(np.max(abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "n": int(delta.size),
    }


def evaluate(observed, seed, with_late=True):
    groups, lines, n = observed.shape
    j = np.arange(n)
    t = j / (n - 1)
    nfit = int(0.75 * n)
    z = (
        np.zeros_like(observed)
        if seed is None
        else np.random.default_rng(seed).standard_normal(observed.shape)
    )
    noise = z.copy()
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(z[:, 0, :], ((0, 0), (2, 2))), 5, axis=1)
    noise[:, 0, :] = 1.6 * (1 - j / 135) * windows.mean(axis=2)
    noise[:, 1:, :] *= 1.35 * (1 - j / 130)
    noise[:, 1:, :] += noise[:, 0:1, :]
    late = np.zeros((groups, n))
    if with_late:
        late[-1] = -0.65 * np.expm1(-np.maximum(j - 20, 0) / 25)
    design = np.stack([-np.expm1(-j / 32), t**3], axis=1)
    target = observed[:, 0, :] - noise[:, 0, :] - 64 - late
    beta = np.linalg.lstsq(design[1:nfit], target[:, 1:nfit].T, rcond=None)[0]
    predictions = 64 + (design @ beta).T[:, None, :] + late[:, None, :] + noise
    delta = observed - predictions
    original = stats(delta)
    first = delta[:, :, 0].copy()
    anchored = predictions.copy()
    anchored[:, :, 0] = 64
    delta = observed - anchored
    return {
        "seed": seed,
        "with_late": with_late,
        "coefficients": beta.T.tolist(),
        "formula_without_anchor": original,
        "original_first_step_diff": first.tolist(),
        "anchored": stats(delta),
        "train_steps_1_to_74": stats(delta[:, :, 1:nfit]),
        "holdout": stats(delta[:, :, nfit:]),
        "per_group_holdout": [stats(d[:, nfit:]) for d in delta],
    }, anchored


def verify(run, out):
    curves = json.loads((run / "extracted/curves.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    series = [
        v
        for v in curves["series"]
        if v.get("page") == 9 and v.get("subfigure") == "b" and v.get("kind") == "line"
    ]
    by_color = {}
    for s in series:
        by_color.setdefault(tuple(s["color"]), []).append(s)
    groups = [sorted(rows, key=lambda s: (-s["width"], s["object"])) for rows in by_color.values()]
    groups.sort(key=lambda g: g[0]["object"])
    if len(groups) != 6 or any(len(group) != 4 for group in groups):
        raise ValueError(f"Different grouping, found {list(map(len, groups))}. Inspect this version.")
    for group in groups:
        if group[0]["width"] <= group[1]["width"]:
            raise ValueError("No distinct summary stroke")
        for s in group:
            if (
                len(s["y"]) != 101
                or s["space"] != "data"
                or max(abs(np.array(s["x"]) - np.arange(101))) > s["x_error"]
            ):
                raise ValueError("Different sampling grid or calibration. Inspect this version.")
    observed = np.array([[s["y"] for s in group] for group in groups])
    radius = np.array([[s["error"] for s in group] for group in groups])
    diffs = observed[:, 0] - observed[:, 1:].mean(axis=1)
    candidate, pred = evaluate(observed, 7)
    controls = [evaluate(observed, k)[0] for k in (None, 1, 8, 123)]
    no_step, _ = evaluate(observed, 7, False)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh verification directory")
    color_order = ["GRPO", "DAPO", "REINFORCE++", "NoisyAgent RL", "SEED", "ORPO"]
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(3, 2)
    difference = Figure(figsize=(13, 7), layout="constrained")
    residuals = difference.subplots(3, 2)
    positions = []
    for i, group in enumerate(groups):
        ax = axes.flat[i]
        ax.set_title(color_order[i], loc="left")
        for j in range(4):
            ax.plot(
                observed[i, j],
                color=group[0]["color"],
                alpha=0.95 if j == 0 else 0.45,
                lw=2 if j == 0 else 1,
            )
            ax.plot(pred[i, j], "--", color="#121723", lw=1 if j == 0 else 0.6)
        ax.axvspan(75, 100, color="orange", alpha=0.10)
        r = residuals.flat[i]
        r.plot((observed[i] - pred[i]).T, lw=0.9)
        r.axvspan(75, 100, color="orange", alpha=0.1)
        r.set_title(color_order[i], loc="left")
        r.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        k = int(np.argmax(abs(diffs[i])))
        positions.append(
            {
                "method": color_order[i],
                "stroke_ids": [v["id"] for v in group],
                "step": k,
                "summary": float(observed[i, 0, k]),
                "faint_mean": float(observed[i, 1:, k].mean()),
                "max_mean_difference": float(abs(diffs[i, k])),
                "mean_bound": float(radius[i, 0] + radius[i, 1:].mean()),
                "per_curve_error": [stats(v) for v in (observed[i] - pred[i])],
            }
        )
    fig.suptitle("Figure 4(b)  /  observed vectors and post-hypothesis reconstruction (dashed)")
    difference.suptitle("Residuals in percentage points  /  orange shows the final 26 steps")
    fig.savefig(out / "overlay.png", dpi=135)
    difference.savefig(out / "residuals.png", dpi=135)
    results = {
        "source": manifest["inputs"][0],
        "model_source": REFERENCE,
        "first_manifest_sha256": hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "analysis": "Known hypothesis, not independent model discovery. Method names follow the inspected legend.",
        "fit_steps": [1, 74],
        "held_out": [75, 100],
        "initial_step": "original error shown separately, then set y(0)=64",
        "input_space": "percentage points, observed vector vertices only, no interpolation",
        "formula": "64 + A(1-exp(-j/32)) + c(j/100)^3, plus a late exponential rise for the final group and centered boxcar-normal noise. Each thin trace adds its own decaying stream segment. See evaluate().",
        "candidate": candidate,
        "controls": controls,
        "no_late_rise": no_step,
        "all_within_bounds": bool(np.all(abs(observed - pred) <= radius[:, :, None])),
        "min_error_bound": float(radius.min()),
        "groups": positions,
        "command": "python examples/verify_case.py RUN --out-dir EMPTY_DIR",
        "figures": ["overlay.png", "residuals.png"],
    }
    (out / "verification.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "curves": len(series),
                "raw": candidate["formula_without_anchor"],
                "anchored": candidate["anchored"],
                "holdout": candidate["holdout"],
                "controls": [v["holdout"]["rmse"] for v in controls],
                "within_bounds": results["all_within_bounds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Frozen first-pass audit directory")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    verify(args.run, args.out_dir)
