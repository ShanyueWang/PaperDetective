"""Compare trajectories, repeat summaries, uncertainty bands and paired scatter coordinates."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    UNKNOWN,
    VERIFIED,
    errors,
    finish,
    issue,
    load_inputs,
    observe,
    parser,
    plot_pair,
    result,
    run_cli,
    separate_papers,
    valid_series,
)
from scipy.spatial import cKDTree
from scipy.stats import t as student


def grid(items):
    """Intersect at observed coordinates only. Refuse duplicate or ambiguous matches."""
    grids = [valid_series(s) for s in items]
    if len({(s.get("space"), s.get("unit")) for s in items}) > 1:
        raise ValueError("Mismatched spaces or units")
    if any(np.any(np.diff(x) <= 0) for x, _, _ in grids):
        raise ValueError("Ambiguous x order or duplicate x")
    x0 = grids[0][0]
    indices = []
    use = np.ones(len(x0), bool)
    for s, (x, y, e) in zip(items, grids):
        bound = max(1e-10, float(s.get("x_error", 0)) + float(items[0].get("x_error", 0)))
        j = np.searchsorted(x, x0 - bound)
        k = np.searchsorted(x, x0 + bound, side="right")
        use &= k - j == 1
        indices.append(j)
    if use.sum() < 2 or any(len(np.unique(ind[use])) != use.sum() for ind in indices):
        raise ValueError("No reliable common grid with at least two observed locations")
    return (
        x0[use],
        np.vstack([g[1][ind[use]] for g, ind in zip(grids, indices)]),
        np.array([g[2] for g in grids]),
    )


def group_check(group, index, out, plot):
    members = group["members"]
    tolerance = float(group.get("tolerance", 0))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be nonnegative and finite")
    if len(set(members)) != len(members) or len(members) < 2:
        raise ValueError("Distinct repeated runs required")
    kind = group["kind"]
    targets = [group["target"]] if kind == "mean" else [group["lower"], group["upper"]]
    if set(members) & set(targets) or len(set(targets)) != len(targets):
        raise ValueError("Reported summary cannot also be an independent run")
    items = [index[k] for k in members + targets]
    x, values, radii = grid(items)
    n = len(members)
    base = values[:n]
    mu = base.mean(axis=0)
    radius = radii[:n].mean()
    expected = [mu]
    if kind != "mean":
        if group.get("n") != n or kind not in ("sd", "sem", "ci"):
            raise ValueError("Need matching n, paired runs and a declared sd, sem or ci definition")
        if group.get("ddof") not in (0, 1):
            raise ValueError("Specify population (0) or sample (1) ddof")
        d = group["ddof"]
        factor = 1 if kind == "sd" else 1 / np.sqrt(n)
        if kind == "ci":
            level = group.get("level", 0)
            if not 0 < level < 1 or group.get("distribution") not in ("t", "normal"):
                raise ValueError("Specify CI level and t or normal construction")
            from scipy.stats import norm

            factor *= (
                student.ppf((1 + level) / 2, n - 1)
                if group["distribution"] == "t"
                else norm.ppf((1 + level) / 2)
            )
        spread = np.std(base, axis=0, ddof=d) * factor
        expected = [mu - spread, mu + spread]
        radius += np.linalg.norm(radii[:n]) * factor / math.sqrt(n - d)
    detail = {
        "kind": kind,
        "n": n,
        "common_x": x,
        "grid": "intersection, no interpolation",
        "omitted_by_series": {s["id"]: len(s["y"]) - len(x) for s in items},
        "definition": group,
        "comparisons": [],
    }
    bad = False
    for j, (target, calc) in enumerate(zip(targets, expected)):
        v = values[n + j]
        bound = float(radius + radii[n + j] + tolerance) + 1e-10
        diff = v - calc
        loc = int(np.argmax(abs(diff)))
        bad |= bool(abs(diff[loc]) > bound)
        ev = {
            "target": target,
            "max_at": x[loc],
            "observed": v[loc],
            "recomputed": calc[loc],
            "bound": bound,
            "differences": diff,
            **errors(v, calc),
        }
        if plot:
            ev["plot"] = plot_pair(out, [group, target], x, v, calc, "Run summary · " + kind, bound)
        detail["comparisons"].append(ev)
    confirmed = bool(
        group.get("ref")
        and group.get("confirmed") is True
        and not any(s.get("space") in ("pdf", "pixel") for s in items)
    )
    if not confirmed:
        status = CANDIDATE if bad else UNKNOWN
    else:
        status = VERIFIED if bad else CLEAR
    conclusion = ("Conditional on the curve labels. " if not confirmed else "") + (
        "Run summary exceeds propagated error" if bad else "Run summary agrees within precision"
    )
    return status, conclusion, detail


def infer_groups(series):
    """Color/line-weight grouping proposes hypotheses only, never a legend interpretation."""
    by_color = defaultdict(list)
    for s in series:
        if (
            s.get("kind", "line") != "line"
            or not s.get("color")
            or not isinstance(s.get("width"), (float, int))
        ):
            continue
        by_color[(s.get("doc_id"), s.get("page"), s.get("panel"), str(s["color"]))].append(s)
    for items in by_color.values():
        if len(items) < 3:
            continue
        items.sort(key=lambda v: v["width"])
        if items[-1]["width"] > 1.25 * items[-2]["width"] and items[0]["width"] > 0:
            yield {
                "kind": "mean",
                "members": [s["id"] for s in items[:-1]],
                "target": items[-1]["id"],
                "confirmed": False,
                "basis": "same panel and stroke color, one thicker line",
            }


def linefit(a, b):
    da = a - a.mean()
    if da @ da < 1e-22:
        raise ValueError("Degenerate coordinate")
    slope = (da @ (b - b.mean())) / (da @ da)
    return slope, b.mean() - slope * a.mean()


def fluctuations(y):
    # Remove a locally linear component, preserving changes of slope.
    return np.diff(y, n=2)


def lag_test(u, v, max_lag=6):
    a, b = fluctuations(u), fluctuations(v)
    strongest = None
    for lag in range(-max_lag, max_lag + 1):
        i, j = max(0, -lag), max(0, lag)
        n = min(len(a) - i, len(b) - j)
        if n < 18:
            continue
        x, y = a[i : i + n], b[j : j + n]
        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        if strongest is None or abs(corr) > abs(strongest["correlation"]):
            strongest = {
                "correlation": corr,
                "lag": lag,
                "pairs": n,
                "detrend": "second differences",
                "lag_range": [-max_lag, max_lag],
            }
    return strongest


def segments(u, v, k):
    """Seed with curvature signatures, then extend only while the fitted transform holds."""
    if min(len(u), len(v)) < k:
        return []

    def windows(y):
        w = np.lib.stride_tricks.sliding_window_view(fluctuations(y), k - 2)
        w = w - w.mean(axis=1, keepdims=True)
        return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-14)

    a, b = windows(u), windows(v)
    # Bound search volume instead of building an O(n^2) score matrix.
    tree = cKDTree(b)
    possible = []
    for sign in (1, -1):
        dist, idx = tree.query(sign * a, distance_upper_bound=0.13)
        good = np.where(np.isfinite(dist))[0]
        for i in good[np.argsort(dist[good])[:48]]:
            possible.append((int(i), int(idx[i]), k))
    return possible


def match_lines(left, right, tol, k):
    (x, u, e1), (z, v, e2) = valid_series(left), valid_series(right)
    if min(len(u), len(v)) < k or max(len(u), len(v)) > 5000:
        return None
    best = None
    for rev in (False, True):
        w, y = (z[::-1], v[::-1]) if rev else (z, v)
        jobs = [(0, 0, len(u))] if len(u) == len(y) else []
        for i, j, n in itertools.chain(jobs, segments(u, y, k)):

            def fit(i, j, n):
                sx = slice(i, i + n)
                sy = slice(j, j + n)
                ax, bx = linefit(x[sx], w[sy])
                ay, by = linefit(u[sx], y[sy])
                return ax, bx, ay, by

            try:
                ax, bx, ay, by = fit(i, j, n)
            except ValueError:
                continue
            bound = abs(ay) * e1 + e2 + tol + 1e-9
            xbound = (
                abs(ax) * float(left.get("x_error", 0)) + float(right.get("x_error", 0)) + tol + 1e-9
            )

            def good(p, q):
                return (np.abs(ax * x[p] + bx - w[q]) <= xbound) & (
                    np.abs(ay * u[p] + by - y[q]) <= bound
                )

            if not np.all(good(slice(i, i + n), slice(j, j + n))) or abs(ay) < 1e-9 or abs(ax) < 1e-9:
                continue
            while i > 0 and j > 0 and good(i - 1, j - 1):
                i -= 1
                j -= 1
                n += 1
            while i + n < len(x) and j + n < len(w) and good(i + n, j + n):
                n += 1
            a, b = slice(i, i + n), slice(j, j + n)
            # Reject two featureless geometric traces despite their high linear correlation.
            if (
                np.std(fluctuations(u[a])) <= max(3 * e1, 1e-8 * np.ptp(u[a]))
                or np.std(fluctuations(y[b])) <= max(3 * e2, 1e-8 * np.ptp(y[b]))
                or np.ptp(y[b]) <= 6 * bound
            ):
                continue
            if best and n <= best["points"]:
                continue
            after = ay * u[a] + by
            best = {
                "x_scale": ax,
                "x_shift": bx,
                "y_scale": ay,
                "y_shift": by,
                "points": n,
                "left_indices": [i, i + n - 1],
                "right_indices": [len(y) - 1 - j, len(y) - n - j] if rev else [j, j + n - 1],
                "x_ranges": [[x[i], x[i + n - 1]], [w[j], w[j + n - 1]]],
                "local": n < len(u) or n < len(y),
                "x_bound": xbound,
                "y_bound": bound,
                "before": errors(u[a], y[b]),
                "after": errors(after, y[b]),
                "x_after": errors(ax * x[a] + bx, w[b]),
                "_plot": (w[b], y[b], after),
            }
            if n == len(u) == len(v):
                return best
    return best


def scatter_match(left, right, tol):
    a, b = (np.column_stack(valid_series(s)[:2]) for s in (left, right))
    if min(len(a), len(b)) < 8 or max(len(a), len(b)) > 15000:
        return None
    if np.any(np.ptp(a, axis=0) <= 0) or np.any(np.ptp(b, axis=0) <= 0):
        return None
    if min(len(np.unique(a, axis=0)), len(np.unique(b, axis=0))) < 8:
        return None
    tree = cKDTree(b)
    best = None
    for perm, sign in itertools.product(((0, 1), (1, 0)), itertools.product((-1, 1), repeat=2)):
        x = a[:, perm] * sign
        for low, high in [(0, 1), (0.1, 0.9)]:
            qa, qb = [np.quantile(arr, [low, high], axis=0) for arr in (x, b)]
            if np.any(qa[1] == qa[0]):
                continue
            scale = (qb[1] - qb[0]) / (qa[1] - qa[0])
            shift = qb[0] - scale * qa[0]
            # Robust refinement for occlusion. Never count one target twice.
            for step in range(5):
                dist, idx = tree.query(x * scale + shift)
                _, first = np.unique(idx[np.argsort(dist)], return_index=True)
                pick = np.argsort(dist)[first]
                if len(pick) < 8:
                    break
                if step < 4:
                    keep = pick[dist[pick] <= np.quantile(dist[pick], 0.85)]
                    if len(keep) < 5 or np.any(np.ptp(x[keep], axis=0) < 1e-10):
                        break
                    coeff = [linefit(x[keep, k], b[idx[keep], k]) for k in range(2)]
                    scale, shift = np.array(coeff).T
                    continue
                width = np.ptp(b, axis=0)
                bound = (
                    tol
                    + 1e-9
                    + max(abs(scale)) * max(left.get("error", 0), left.get("x_error", 0))
                    + max(right.get("error", 0), right.get("x_error", 0))
                )
                pick = pick[dist[pick] <= math.sqrt(2) * bound]
                if (
                    min(abs(scale)) < 1e-10
                    or min(width) < 20 * bound
                    or len(pick) < max(8, 0.8 * max(len(a), len(b)))
                    or (best and best["matched"] >= len(pick))
                ):
                    continue
                best = {
                    "permutation": perm,
                    "scale": scale * sign,
                    "shift": shift,
                    "matched": len(pick),
                    "pairs": np.column_stack((pick, idx[pick])),
                    "unmatched": [len(a) - len(pick), len(b) - len(pick)],
                    "distance_bound": math.sqrt(2) * bound,
                    "max_distance": max(dist[pick]),
                    "rmse": np.sqrt(np.mean(dist[pick] ** 2)),
                }
    return best


def end_claim(claim, index):
    keys = claim["series"] if isinstance(claim["series"], list) else [claim["series"]]
    kind = claim["kind"]
    series = [index[k] for k in keys]
    if any(s.get("space") in ("pdf", "pixel") and kind != "count" for s in series):
        raise ValueError("Cannot compare uncalibrated geometry with reported values")
    for field in ("checkpoint", "split", "smoothing", "unit"):
        if any(claim.get(field) is not None and s.get(field) != claim[field] for s in series):
            raise ValueError("Claim and series disagree on " + field)
    vectors = [valid_series(s) for s in series]
    if kind == "ranking":
        if claim.get("direction") not in ("min", "max"):
            raise ValueError("Ranking direction not specified")
        sign = 1 if claim["direction"] == "max" else -1
        order = sorted(range(len(keys)), key=lambda i: -sign * vectors[i][1][-1])
        if any(
            abs(vectors[a][1][-1] - vectors[b][1][-1]) <= vectors[a][2] + vectors[b][2]
            for a, b in zip(order, order[1:])
        ):
            raise ValueError("Rank tie unresolved within uncertainty")
        value = [keys[i] for i in order]
        ok = value == claim["value"]
    else:
        x, y, err = vectors[0]
        if kind == "trend":
            slope, _ = linefit(x, y)
            if abs(slope) * np.ptp(x) <= 2 * err:
                raise ValueError("Trend unresolved within extraction error")
            value = "increasing" if slope > 0 else "decreasing"
            ok = value == claim["value"]
        else:
            value = {"final": y[-1], "min": min(y), "max": max(y), "count": len(x)}[kind]
            ok = (
                abs(value - float(claim["value"]))
                <= (0 if kind == "count" else err + float(claim.get("radius", 0))) + 1e-10
            )
    return keys, {"claim": claim, "observed": value, "consistent": ok}


def check(data, out, tolerance=0.0, min_points=12, max_pairs=3000, plot=True, max_plots=50):
    if not math.isfinite(tolerance) or tolerance < 0 or min_points < 8 or max_pairs < 1 or max_plots < 0:
        raise ValueError("Invalid tolerance, minimum points or pair budget")
    res = result(
        "check_curves",
        issues=list(data.get("issues", [])),
        parameters=dict(
            tolerance=tolerance, min_points=min_points, max_pairs=max_pairs, max_plots=max_plots
        ),
        screen={"line_pairs": 0, "scatter_pairs": 0, "residual_pairs": 0, "excluded": 0},
        summaries=[],
    )
    index = {}
    for s in data.get("series", []):
        try:
            x, y, e = valid_series(s)
            if s["id"] in index:
                raise ValueError("Duplicate series identifier")
            index[s["id"]] = s
            res["summaries"].append(
                {
                    "id": s["id"],
                    "count": len(x),
                    "final": y[-1],
                    "min": min(y),
                    "max": max(y),
                    "space": s.get("space", "source"),
                    "label": s.get("label"),
                    "error": e,
                }
            )
        except (KeyError, ValueError, TypeError) as exc:
            issue(res, exc, s.get("id"), "parse_error")
    plots = 0
    groups = list(data.get("groups", []))
    claimed = {g.get("target") for g in groups}
    groups.extend(g for g in infer_groups(index.values()) if g["target"] not in claimed)
    for g in groups:
        rule = "F5" if g.get("kind") == "mean" else "F6"
        refs = list(g.get("members", [])) + [g[k] for k in ("target", "lower", "upper", "ref") if k in g]
        try:
            status, text, ev = group_check(g, index, out, plot and plots < max_plots)
            plots += len(ev["comparisons"])
            observe(res, rule, refs, status, text, ev)
        except (KeyError, ValueError, TypeError) as exc:
            observe(res, rule, refs, UNKNOWN, "Cannot verify summary: " + str(exc))
    for pos, (a, b) in enumerate(itertools.combinations(index.values(), 2)):
        if pos >= max_pairs:
            issue(res, "Pair budget reached. Additional series pairs not screened.")
            break
        refs = [a["id"], b["id"]]
        cross = separate_papers(a, b)
        labels = {
            "labels": [a.get("label"), b.get("label")],
            "documents": [a.get("doc_id"), b.get("doc_id")],
            "disclosed": bool(a.get("source") and a.get("source") == b.get("source")),
        }
        status = CLEAR if labels["disclosed"] else CANDIDATE
        if (
            a.get("doc_id") != b.get("doc_id")
            and a.get("work_id")
            and a.get("work_id") == b.get("work_id")
        ):
            status = CLEAR
            labels["same_work"] = True
        if (
            not cross
            and not labels["disclosed"]
            and any(s.get("paper_role") == "support" for s in (a, b))
        ):
            status = UNKNOWN
            labels["limitation"] = (
                "Supporting data may be the source of the plotted points. Align provenance and compare levels via D3."
            )
        if a.get("geometry_only") or b.get("geometry_only"):
            status = UNKNOWN
            labels["limitation"] = (
                "Uncalibrated unlabeled paths. Confirm experimental content before interpretation."
            )
        kinds = {a.get("kind", "line"), b.get("kind", "line")}
        if kinds == {"scatter"}:
            if any(
                not 8 <= len(s["y"]) <= 15000
                or len(np.unique(np.column_stack(valid_series(s)[:2]), axis=0)) < 8
                for s in (a, b)
            ):
                res["screen"]["excluded"] += 1
                continue
            ev = scatter_match(a, b, tolerance)
            if status != UNKNOWN:
                res["screen"]["scatter_pairs"] += 1
            if ev:
                observe(
                    res,
                    ["F7"] + (["C2"] if cross else []),
                    refs,
                    status,
                    "Point sets align under an axis transform",
                    {**labels, **ev},
                )
        elif (
            kinds == {"line"}
            and min(len(a["y"]), len(b["y"])) >= min_points
            and max(len(a["y"]), len(b["y"])) <= 5000
        ):
            if status != UNKNOWN:
                res["screen"]["line_pairs"] += 1
            ev = match_lines(a, b, tolerance, min_points)
            if ev:
                if plot and plots < max_plots:
                    ev["plot"] = plot_pair(
                        out, refs, *ev["_plot"], "Trajectory alignment", ev["y_bound"]
                    )
                    plots += 1
                ev.pop("_plot")
                observe(
                    res,
                    ["F3"] + (["C2"] if cross else []),
                    refs,
                    status,
                    "Aligned varying traces",
                    {**labels, **ev},
                )
            try:
                common, values, radii = grid([a, b])
                lag = lag_test(*values)
            except ValueError:
                lag = None
            if lag:
                if status != UNKNOWN:
                    res["screen"]["residual_pairs"] += 1
                if abs(lag["correlation"]) > 0.97 and all(
                    np.std(fluctuations(y)) > 4 * e for y, e in zip(values, radii)
                ):
                    shared = bool(
                        a.get("paired_source") and a.get("paired_source") == b.get("paired_source")
                    )
                    observe(
                        res,
                        "F4",
                        refs,
                        CLEAR if shared else status,
                        "Common local variation. Check pairing and shared randomness",
                        {**lag, **labels, "paired": shared, "common_x": len(common)},
                    )
        else:
            res["screen"]["excluded"] += 1
    for claim in data.get("claims", []):
        if "series" not in claim:
            continue
        try:
            keys, ev = end_claim(claim, index)
            observe(
                res,
                "F9",
                keys + [claim["ref"]],
                CLEAR if ev["consistent"] else CANDIDATE,
                "Figure statistic compared with claim",
                ev,
            )
        except (KeyError, ValueError, TypeError) as exc:
            observe(res, "F9", claim.get("ref", "unlocated claim"), UNKNOWN, str(exc))
    return finish(res, len(index), "No reliable numerical series")


def main():
    p = parser(__doc__, "check_curves.py run/curves.json groups.json --out-dir run/comparison")
    p.add_argument("--tolerance", type=float, default=0)
    p.add_argument("--min-points", type=int, default=12)
    p.add_argument("--max-pairs", type=int, default=3000)
    p.add_argument("--max-plots", type=int, default=50)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    return run_cli(
        a,
        "curve_checks",
        lambda o: check(
            load_inputs(o.inputs),
            o.out_dir,
            o.tolerance,
            o.min_points,
            o.max_pairs,
            not o.no_plots,
            o.max_plots,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
