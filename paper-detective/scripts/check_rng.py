"""Test bounded, reproducible random-stream models with untouched suffix validation."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import product

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    UNKNOWN,
    errors,
    finish,
    issue,
    load_inputs,
    observe,
    parser,
    plot_pair,
    result,
    run_cli,
    valid_series,
)
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

SEEDS = (0, 1, 7, 42, 123, 2024, 2025, 2026)
ENGINES = ("RandomState", "default_rng", "random.Random")
DISTS = ("normal", "uniform")
SMOOTH = (
    "raw",
    "mean3",
    "mean5",
    "mean7",
    "mean9",
    "rolling3",
    "rolling5",
    "gaussian1",
    "gaussian2",
    "ema0.3",
)
TRENDS = ("constant", "linear", "exp1", "exp3", "exp5", "exp8")
DECAYS = ("constant", "linear", "exp1", "exp3")
STEPS = (None, 0.5, 0.6, 0.7)
MIN_POINTS = 24


def draw(engine, seed, dist, n):
    """Skip counts are variates, including gauss cache consumption, not raw PRNG words."""
    if dist not in DISTS or engine not in ENGINES:
        raise ValueError("Unsupported generator or distribution")
    if engine == "random.Random":
        rng = random.Random(int(seed))
        fn = rng.random if dist == "uniform" else lambda: rng.gauss(0, 1)
        return np.fromiter((fn() for _ in range(n)), float, count=n)
    rng = (np.random.RandomState if engine == "RandomState" else np.random.default_rng)(seed)
    return rng.uniform(0, 1, n) if dist == "uniform" else rng.normal(0, 1, n)


def smooth(z, name):
    if name == "raw":
        return z
    if name.startswith("gaussian"):
        return gaussian_filter1d(z, float(name[8:]), axis=-1, mode="reflect")
    if name.startswith("ema"):
        alpha = float(name[3:])
        out = z.copy()
        for i in range(1, z.shape[-1]):
            out[..., i] = alpha * z[..., i] + (1 - alpha) * out[..., i - 1]
        return out
    k = int(name.removeprefix("mean").removeprefix("rolling"))
    if k < 2 or k > z.shape[-1]:
        raise ValueError("Invalid smoothing window")
    n = z.shape[-1]
    right = np.arange(n) + 1 + (k // 2 if name.startswith("mean") else 0)
    a, b = np.maximum(right - k, 0), np.minimum(right, n)
    cs = np.concatenate((np.zeros((*z.shape[:-1], 1)), np.cumsum(z, axis=-1)), axis=-1)
    return (cs[..., b] - cs[..., a]) / (k if name.startswith("mean") else b - a)


def basis(t, trend, step=None):
    cols = [np.ones(len(t))]
    if trend == "linear":
        cols.append(t)
    elif trend.startswith("exp"):
        cols.append(np.exp(-float(trend[3:]) * t))
    if step is not None:
        cols.append((t >= step).astype(float))
    return np.column_stack(cols)


def amplitude(t, decay):
    if decay == "linear":
        return 1 - t
    if decay.startswith("exp"):
        return np.exp(-float(decay[3:]) * t)
    return np.ones_like(t)


def noise(model, n, seed=None):
    i = model["skip"]
    seq = draw(model["engine"], model["seed"] if seed is None else seed, model["distribution"], i + n)[
        i:
    ]
    return smooth(seq, model["smoothing"])


def model_matrix(model, t, seed=None, random_term=True):
    mat = basis(t, model["trend"], model["step"])
    if random_term:
        return np.column_stack([mat, amplitude(t, model["decay"]) * noise(model, len(t), seed)])
    return mat


def score_fit(matrix, y, m):
    coef = np.linalg.lstsq(matrix[:m], y[:m], rcond=None)[0]
    pred = matrix @ coef
    rss = float(np.sum((pred[:m] - y[:m]) ** 2))
    return coef, pred, rss


def criterion(rss, m, k, floor):
    return m * math.log(max(float(rss) / m, floor)) + k * math.log(m)


def refine(model, t, y, m, with_noise=True):
    """Optimize at most two time constants, using only training observations."""
    keys = [k for k in ("trend", "decay") if (k == "trend" or with_noise) and model[k].startswith("exp")]

    def with_rates(rates):
        return {**model, **{k: "exp" + format(float(r), ".14g") for k, r in zip(keys, rates)}}

    if not keys:
        return model

    def residual(rates):
        mat = model_matrix(with_rates(rates), t, random_term=with_noise)
        return score_fit(mat, y, m)[1][:m] - y[:m]

    fit = least_squares(
        residual,
        [float(model[k][3:]) for k in keys],
        bounds=(0.05, 25),
        max_nfev=45,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    return with_rates(fit.x)


def bank(n, seeds, skips, engines, dists, smoothers):
    rows, meta = [], []
    for e, s, d in product(engines, seeds, dists):
        stream = draw(e, s, d, max(skips) + n)
        for i in skips:
            rows.append(stream[i : i + n])
            meta.append({"engine": e, "seed": s, "distribution": d, "skip": i})
    raw = np.asarray(rows)
    matrices = [smooth(raw, sm) for sm in smoothers]
    return np.vstack(matrices), [{**key, "smoothing": sm} for sm in smoothers for key in meta]


def screen(t, y, m, bank_values, meta, floor, extended=True):
    """Project each noise candidate off each trend on the prefix only (Frisch–Waugh)."""
    best_base, best_rng = (math.inf, None), (math.inf, None)
    tried, base_tried = 0, 0
    prefix = y[:m]
    candidates = []
    # Stage 1 compares uncomplicated trends. Stage 2 admits bounded slope/step alternatives.
    for trend in TRENDS:
        A = basis(t, trend)[:m]
        Q = np.linalg.qr(A, mode="reduced")[0]
        residual = prefix - Q @ (Q.T @ prefix)
        rss = float(residual @ residual)
        base = {"trend": trend, "step": None}
        base_tried += 1
        penalty = A.shape[1] + int(trend.startswith("exp"))
        loss = criterion(rss, m, penalty, floor)
        if loss < best_base[0]:
            best_base = (loss, base)
        for decay in DECAYS if extended else ("constant",):
            Z = bank_values[:, :m] * amplitude(t[:m], decay)
            # einsum keeps these short, wide searches on a single BLAS-independent path.
            zz = np.einsum("ij,ij->i", Z, Z)
            beta = np.einsum("ij,jk->ik", Z, Q)
            norm2 = zz - np.einsum("ij,ij->i", beta, beta)
            cov = np.einsum("ij,j->i", Z, residual)
            rss_vec = rss - cov**2 / np.maximum(norm2, 1e-18)
            tried += len(meta)
            for i in np.argpartition(rss_vec, min(2, len(meta) - 1))[:3]:
                key = {**meta[i], **base, "decay": decay}
                candidates.append(
                    (criterion(rss_vec[i], m, penalty + 1 + int(decay != "constant"), floor), key)
                )
    # Recompute selected candidates explicitly to avoid cancellation in the projection.
    keys = []
    selected = set()
    for _, model in sorted(candidates, key=lambda pair: pair[0]):
        sig = tuple(model[k] for k in ("engine", "seed", "distribution", "skip", "smoothing"))
        if sig not in selected:
            keys.append(model)
            selected.add(sig)
        if len(keys) >= 5:
            break
    short = []
    for trend, step in product(TRENDS, STEPS if extended else (None,)):
        if step is not None and (t[:m] >= step).sum() < 3:
            continue
        base = {"trend": trend, "step": step}
        A = basis(t, trend, step)
        k = A.shape[1] + int(trend.startswith("exp")) + int(step is not None)
        loss = criterion(score_fit(A, y, m)[2], m, k, floor)
        base_tried += 1
        if loss < best_base[0]:
            best_base = (loss, base)
        for key in keys:
            # Retain the stage-1 envelope and a constant alternative for the step fit.
            for decay in dict.fromkeys((key["decay"], "constant")):
                model = {**key, **base, "decay": decay}
                M = model_matrix(model, t)
                loss = criterion(score_fit(M, y, m)[2], m, k + 1 + int(decay != "constant"), floor)
                tried += 1
                short.append((loss, model))
    # Each extension must beat its simpler counterpart on the same training prefix.
    for _, initial in sorted(short, key=lambda pair: pair[0])[:8]:
        model = refine(initial, t, y, m)
        M = model_matrix(model, t)
        k = (
            M.shape[1]
            + int(model["trend"].startswith("exp"))
            + int(model["step"] is not None)
            + int(model["decay"] != "constant")
        )
        loss = criterion(score_fit(M, y, m)[2], m, k, floor)
        tried += 1
        if loss < best_rng[0]:
            best_rng = (loss, model)
    return refine(best_base[1], t, y, m, False), best_rng[1], tried, base_tried + 1


def summary(model, t, y, m, random_term=True, seed=None):
    mat = model_matrix(model, t, seed, random_term)
    coef, pred, _ = score_fit(mat, y, m)
    return {
        "parameters": coef,
        "training": errors(y[:m], pred[:m]),
        "holdout": errors(y[m:], pred[m:]),
        "all": errors(y, pred),
    }, pred


def investigate(s, x, y, err, values, meta, extended, out, plot):
    n = len(x)
    m = int(n * 0.75)
    t = (x - x[0]) / (x[-1] - x[0]) if x[-1] != x[0] else np.arange(n) / (n - 1)
    eps = max(1e-12, float(np.ptp(y[:m])) * 1e-10)
    bound = err + eps
    base, model, tried, bases = screen(t, y, m, values, meta, max(eps**2, err**2 / 12), extended)
    plain, _ = summary(base, t, y, m, False)
    choice, pred = summary(model, t, y, m)
    controls = []
    for delta in (1, 17, 1009):
        seed = (model["seed"] + delta) % (2**32)
        record, _ = summary(model, t, y, m, True, seed)
        controls.append({"seed": seed, **record})
    scale = min([plain["holdout"]["rmse"]] + [c["holdout"]["rmse"] for c in controls])
    # Require evidence of noise beyond a smooth trend, improvement on BOTH splits, and
    # separation from each negative control. A large extraction bound alone never suffices.
    informative = (
        scale > 3 * bound
        and plain["training"]["rmse"] > 3 * bound
        and choice["training"]["rmse"] < 0.35 * plain["training"]["rmse"]
    )
    matched = informative and choice["holdout"]["rmse"] < 0.35 * scale
    exact = matched and choice["all"]["max_abs"] <= bound
    label = (
        "within extraction precision"
        if exact
        else "approximate match"
        if matched
        else "trend only or no match"
    )
    status = CANDIDATE if matched else CLEAR
    if s.get("purpose") in ("simulation", "illustration", "resampling", "initialization", "jitter"):
        status = CLEAR
    if not matched and err > 0 and plain["training"]["rmse"] <= 3 * bound:
        status = UNKNOWN
    evidence = {
        "classification": label,
        "n": n,
        "fit_indices": [0, m - 1],
        "holdout_indices": [m, n - 1],
        "selection": "prefix only, 75%, penalized RSS, suffix evaluated once",
        "x_domain": [x[0], x[-1]],
        "space": s.get("space", "source"),
        "unit": s.get("unit", "unspecified"),
        "error": err,
        "numeric_epsilon": eps,
        "interpolation": "none",
        "excluded_indices": [],
        "formula": "t=(x-x0)/(xN-x0). Ordered coefficients multiply 1, optional t or exp(-rate*t), optional I[t>=step], envelope(t)*smooth(draw[skip:skip+n]).",
        "generator": model,
        "trend_only": {"model": base, **plain},
        "candidate": choice,
        "wrong_seed_controls": controls,
        "attempts": {"noise": tried, "trend": bases, "controls": len(controls)},
        "purpose": s.get("purpose", "undetermined"),
        "sequence_order": s.get("order", "as extracted"),
        "stream": "reset" if model["skip"] == 0 else "skip from seeded stream",
        "incremental_test_rmse": plain["holdout"]["rmse"] - choice["holdout"]["rmse"],
    }
    if matched:
        evidence["reconstruction"] = pred
        evidence["residuals"] = y - pred
        if plot:
            evidence["plot"] = plot_pair(
                out, ["rng", s["id"]], x, y, pred, "Random stream reconstruction", bound
            )
    return status, label, evidence


def conditional(s, reference, x, y, values, meta, offsets, out, plot):
    """Screen measured differences. A conditional reconstruction does not regenerate the reference."""
    u, v, e = valid_series(reference)
    if (
        len(x) != len(u)
        or max(abs(x - u)) > 1e-10 + reference.get("x_error", 0) + s.get("x_error", 0)
        or s.get("space") != reference.get("space")
        or s.get("unit") != reference.get("unit")
    ):
        raise ValueError("Different grids, spaces or units in paired residual test")
    n = len(y)
    m = int(0.75 * n)
    diff = y - v
    t = (x - x[0]) / (x[-1] - x[0])
    err = float(s.get("error", 0)) + e
    bound = err + max(1e-12, np.ptp(diff[:m]) * 1e-10)
    start = int(abs(diff[0]) <= bound)
    train = slice(start, m)
    w = values[:, train]
    tx = t[train]
    # Solve the two-column regression for all streams with a fixed prefix.
    aa = np.einsum("ij,ij->i", w, w)
    ab = np.einsum("ij,ij,j->i", w, w, tx)
    bb = np.einsum("ij,ij,j->i", w, w, tx * tx)
    ra = np.einsum("ij,j->i", w, diff[train])
    rb = np.einsum("ij,j->i", w, diff[train] * tx)
    scale = ra / np.maximum(aa, 1e-16)
    simple = np.sum((w * scale[:, None] - diff[train]) ** 2, axis=1)
    det = np.maximum(aa * bb - ab * ab, 1e-16)
    a, b = (bb * ra - ab * rb) / det, (aa * rb - ab * ra) / det
    ramp = np.sum((w * (a[:, None] + b[:, None] * tx) - diff[train]) ** 2, axis=1)
    factor = (m - start) ** (1 / (m - start))
    free = bool(min(ramp) * factor < min(simple))
    i = int(np.argmin(ramp if free else simple))
    model = {
        **meta[i],
        "trend": "observed paired reference",
        "decay": "fitted linear" if free else "constant",
        "step": None,
    }

    def evaluate(z):
        A = np.column_stack((z, t * z)) if free else z[:, None]
        beta = np.linalg.lstsq(A[train], diff[train], rcond=None)[0]
        pred = A @ beta
        return {
            "parameters": beta,
            "training": errors(diff[train], pred[train]),
            "holdout": errors(diff[m:], pred[m:]),
            "all": errors(diff[start:], pred[start:]),
        }, pred

    candidate, pred = evaluate(values[i])
    plain, _ = evaluate(np.zeros(n))
    controls = []
    for delta in (1, 17, 1009):
        seed = (model["seed"] + delta) % (2**32)
        controls.append({"seed": seed, **evaluate(noise(model, n, seed))[0]})
    baseline = min(c["holdout"]["rmse"] for c in controls + [plain])
    good = bool(
        plain["training"]["rmse"] > 3 * bound
        and baseline > 3 * bound
        and candidate["training"]["rmse"] < 0.35 * plain["training"]["rmse"]
        and candidate["holdout"]["rmse"] < 0.35 * baseline
    )
    classification = (
        ("within extraction precision" if candidate["all"]["max_abs"] <= bound else "approximate match")
        if good
        else "trend only or no match"
    )
    status = CANDIDATE if good else CLEAR
    if s.get("purpose") in ("simulation", "illustration", "resampling", "initialization", "jitter"):
        status = CLEAR
    if not good and plain["training"]["rmse"] <= 3 * bound:
        status = UNKNOWN
    ev = {
        "classification": classification,
        "conditional_on": reference["id"],
        "n": n,
        "space": s.get("space", "source"),
        "unit": s.get("unit", "unspecified"),
        "error": err,
        "bound": bound,
        "interpolation": "none",
        "generator": model,
        "candidate": candidate,
        "trend_only": plain,
        "wrong_seed_controls": controls,
        "searched_offsets": offsets,
        "fit_indices": [start, m - 1],
        "holdout_indices": [m, n - 1],
        "excluded_indices": list(range(start)),
        "exclusion_policy": "Omit the first observation only when equal within error. Still consume its draw.",
        "formula": "y - reference = (a + b*t)*Z, t=(x-x0)/(xN-x0). Prefer b=0 by prefix BIC.",
        "attempts": {"trend": 1, "noise": 2 * len(meta), "controls": len(controls)},
    }
    if good:
        ev["reconstruction"] = pred[start:]
        ev["residuals"] = diff[start:] - pred[start:]
        if plot:
            ev["plot"] = plot_pair(
                out,
                ["paired", s["id"], reference["id"]],
                x[start:],
                diff[start:],
                pred[start:],
                "Conditional reconstruction of the difference",
                bound,
            )
    return status, "Conditional difference: " + classification, ev


def check(
    data,
    out,
    seeds=SEEDS,
    skips=(0,),
    chain=24,
    engines=ENGINES,
    dists=DISTS,
    smoothers=SMOOTH,
    budget=15000000,
    extended=True,
    plot=True,
):
    seeds, skips = tuple(dict.fromkeys(seeds)), tuple(dict.fromkeys(skips))
    if (
        not seeds
        or any(s < 0 or s >= 2**32 for s in seeds)
        or not skips
        or min(skips) < 0
        or max(skips) > 1000000
        or not 1 <= chain <= 128
        or budget <= 0
        or not engines
        or not dists
        or not smoothers
    ):
        raise ValueError("Check seed, offset, distribution, smoothing and search budget")
    res = result(
        "check_rng",
        issues=list(data.get("issues", [])),
        parameters={
            "seeds": seeds,
            "skips": skips,
            "max_chain": chain,
            "engines": engines,
            "distributions": dists,
            "smoothing": smoothers,
            "trends": TRENDS,
            "decays": DECAYS if extended else ("constant",),
            "steps": STEPS if extended else (None,),
            "budget": budget,
            "normal": "standard normal, Python gauss",
            "uniform": "U[0,1)",
            "consumption": "Fresh seed, skip scalar draws, consume n consecutive variates. Offsets include multiples of n.",
            "refinement": "5 streams, 8 final prefix models, exp rates constrained to [0.05,25] (max 45 evaluations)",
        },
    )
    groups = defaultdict(list)
    count, attempts = 0, 0
    for s in data.get("series", []):
        if s.get("method") == "bitmap":
            observe(res, ["F1", "F2"], s["id"], UNKNOWN, "Pixel columns do not establish draw order")
            continue
        if s.get("kind") in ("band", "lower", "upper"):
            continue
        try:
            x, y, err = valid_series(s)
            if s.get("kind") == "scatter":
                # Never sort before RNG checks. Use both as-recorded coordinate sequences.
                for axis, values in (("x", x), ("y", y)):
                    uncertainty = float(s.get("x_error", err)) if axis == "x" else err
                    groups[len(x)].append(
                        ({**s, "id": s["id"] + "/" + axis}, np.arange(len(x)), values, uncertainty)
                    )
            else:
                if np.any(np.diff(x) <= 0):
                    raise ValueError(
                        "Series order ambiguous. Resolve x direction and duplicate x first."
                    )
                groups[len(x)].append((s, x, y, err))
        except (KeyError, ValueError, TypeError) as exc:
            issue(res, exc, s.get("id"), "parse_error")
    from check_curves import infer_groups

    references = {}
    index = {s["id"]: s for s in data.get("series", []) if "id" in s}
    for g in [*infer_groups(index.values()), *data.get("groups", [])]:
        if g.get("target") in index and g.get("kind") == "mean":
            for member in g.get("members", []):
                if member != g["target"]:
                    references[member] = index[g["target"]]
    for n, items in groups.items():
        offsets = sorted({j * n + i for j in range(min(chain, len(items))) for i in skips})
        rows = len(engines) * len(dists) * len(seeds) * len(smoothers) * len(offsets)
        size = rows * n
        nominal = rows * len(TRENDS) * (len(DECAYS) if extended else 1) + 300
        if (
            n < MIN_POINTS
            or size > 8_000_000
            or max(offsets) * len(engines) * len(seeds) * len(dists) > 80_000_000
            or nominal > budget - attempts
        ):
            reason = (
                f"Need >= {MIN_POINTS} points"
                if n < MIN_POINTS
                else "Search memory or trial budget insufficient. Narrow scope."
            )
            for s, *_ in items:
                observe(res, ["F1", "F2"], s["id"], UNKNOWN, reason, {"n": n})
            continue
        values, meta = bank(n, seeds, offsets, engines, dists, smoothers)
        for s, x, y, err in items:
            rules = ["F1", "F2"] + (["F7"] if s.get("kind") == "scatter" else [])
            if np.ptp(y[: int(n * 0.75)]) <= max(err * 2, 1e-12):
                observe(res, rules, s["id"], UNKNOWN, "Constant or unresolved signal")
                continue
            if attempts + nominal > budget:
                observe(res, rules, s["id"], UNKNOWN, "Search budget exhausted")
                continue
            try:
                status, label, ev = investigate(s, x, y, err, values, meta, extended, out, plot)
                ev["searched_offsets"] = offsets
                attempts += sum(ev["attempts"].values())
                if s.get("geometry_only"):
                    status = UNKNOWN
                    label = (
                        "Uncalibrated, unlabeled geometry. Establish the presence of experimental data."
                    )
                observe(res, rules, s["id"], status, label, ev)
                count += 1
                if extended and s["id"] in references and not s.get("geometry_only"):
                    reference = references[s["id"]]
                    if attempts + 2 * len(meta) + 4 > budget:
                        observe(
                            res,
                            rules,
                            [s["id"], reference["id"]],
                            UNKNOWN,
                            "Paired test exceeds search budget",
                        )
                        continue
                    state, text, paired = conditional(
                        s, reference, x, y, values, meta, offsets, out, plot
                    )
                    attempts += sum(paired["attempts"].values())
                    observe(res, rules, [s["id"], reference["id"]], state, text, paired)
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError, ArithmeticError) as exc:
                issue(res, exc, s.get("id"), "parse_error")
    streams = defaultdict(list)
    for o in res["observations"]:
        e = o["evidence"]
        if e.get("classification") in ("within extraction precision", "approximate match"):
            g = e["generator"]
            streams[(g["engine"], g["seed"], g["distribution"])].append(
                (g["skip"], g["skip"] + e["n"], o["source_refs"][0])
            )
    res["streams"] = [
        {
            "engine": key[0],
            "seed": key[1],
            "distribution": key[2],
            "segments": sorted(items),
            "adjacent_pairs": [[a[2], b[2]] for a, b in product(items, repeat=2) if a[1] == b[0]],
            "resets": [a[2] for a in items if a[0] == 0],
        }
        for key, items in streams.items()
    ]
    res["attempts"] = attempts
    return finish(res, count, "No sufficiently resolved numerical streams under the specified budget")


def main():
    p = parser(__doc__, "check_rng.py run/curves.json --seeds 42 7 123 --skips 0 5 --out-dir run/rng")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--skips", nargs="+", type=int, default=[0])
    p.add_argument("--chain", type=int, default=24, help="Maximum number of consecutive same-size draws")
    p.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    p.add_argument("--distributions", nargs="+", choices=DISTS, default=DISTS)
    p.add_argument("--smoothing", nargs="+", choices=SMOOTH, default=SMOOTH)
    p.add_argument("--budget", type=int, default=15000000, help="Maximum first-pass search attempts")
    p.add_argument("--simple", action="store_true", help="Use constant amplitude and no step terms")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    return run_cli(
        a,
        "rng",
        lambda o: check(
            load_inputs(o.inputs),
            o.out_dir,
            o.seeds,
            o.skips,
            o.chain,
            o.engines,
            o.distributions,
            o.smoothing,
            o.budget,
            not o.simple,
            not o.no_plots,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
