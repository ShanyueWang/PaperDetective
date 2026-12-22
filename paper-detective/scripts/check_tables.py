"""Rounding-aware table, ranking, claim and discrete protocol checks."""

from __future__ import annotations

import itertools
import math
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    UNKNOWN,
    VERIFIED,
    finish,
    issue,
    load_inputs,
    norm,
    observe,
    parser,
    result,
    run_cli,
    uid,
)

NUMBER = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%)?"
    r"(?:\s*(?:±|\+/-)\s*(\d+(?:\.\d*)?|\.\d+)\s*(%)?)?$"
)
SMALLER = {"↓", "min", "lower", "lower is better", "down"}
LARGER = {"↑", "max", "higher", "higher is better", "up"}


def number_parts(raw):
    text = str(raw).strip().replace("−", "-").replace("﹣", "-").replace("％", "%")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:,|\.|\s|%|$))", "", text)
    text = re.sub(r"[\s*†‡⁰¹²³⁴⁵⁶⁷⁸⁹]+$", "", text)
    return NUMBER.fullmatch(text)


def parse_cell(cell, unit=""):
    """Represent comparable percentages in percentage points, preserving original text."""
    item = cell.copy() if isinstance(cell, dict) else {"raw": cell}
    raw = item.get("raw")
    m = number_parts(raw)
    if not m:
        return None
    dec = Decimal(m[1])
    if abs(dec.adjusted()) > 100 or abs(dec.as_tuple().exponent) > 150:
        return None
    u = norm(item.get("input_unit", item.get("unit", unit)))
    input_unit = u
    if m[2] or m[4]:
        u = "%"
    scale = 100 if u in ("fraction", "proportion", "ratio01") else 1
    if scale == 100 or u in ("percent", "percentage", "pp"):
        u = "%"
    half = Decimal("0.5").scaleb(dec.as_tuple().exponent) * scale
    value = float(dec * scale)
    err = float(half) if not item.get("exact") else 0.0
    return {
        **item,
        "raw": str(raw),
        "value": value,
        "radius": err,
        "unit": u,
        "interval": [value - err, value + err],
        "input_unit": input_unit,
        "uncertainty": float(m[3]) * scale if m[3] else None,
    }


def reachability(value, protocol):
    """Exact closed rounding interval. Boundary ties remain feasible."""
    n, g = protocol.get("N"), protocol.get("G")
    if (
        type(n) is not int
        or type(g) is not int
        or not (1 <= n <= 10**9 and 1 <= g <= 10**6)
        or protocol.get("binary") is not True
        or protocol.get("equal_weight") is not True
        or protocol.get("aggregation") not in ("micro", "flat", "pooled")
        or any(protocol.get(k) for k in ("pass_at_k", "partial_credit", "varying_runs", "macro"))
        or protocol.get("unit") not in ("%", "percent", "fraction")
    ):
        return {
            "applicable": False,
            "reason": "Require fixed N, G, binary equal-weight pooled trials and explicit units",
        }
    cell = parse_cell(value, protocol["unit"])
    if not cell or cell["unit"] != "%":
        return {"applicable": False, "reason": "No printable score in the specified unit"}
    size = n * g
    with localcontext() as ctx:
        ctx.prec = 180
        # Read original decimal digits, avoiding binary rounding at a grid boundary.
        parts = number_parts(cell["raw"])
        score = Decimal(parts[1])
        factor = Decimal(
            100
            if cell["input_unit"] in ("fraction", "proportion", "ratio01") and not (parts[2] or parts[4])
            else 1
        )
        half = Decimal(0) if cell.get("exact") else Decimal("0.5").scaleb(score.as_tuple().exponent)
        low, high = [(score + s * half) * factor for s in (-1, 1)]
        lo = max(0, int((low * size / 100).to_integral_value(rounding=ROUND_CEILING)))
        hi = min(size, int((high * size / 100).to_integral_value(rounding=ROUND_FLOOR)))
    out = {
        "applicable": True,
        "denominator": size,
        "interval_percent": [float(low), float(high)],
        "feasible": lo <= hi,
        "formula": "100*k/(N*G)",
        "printed": cell["raw"],
    }
    if lo <= hi:
        out["k_range"] = [lo, hi]
        if hi - lo <= 1000:
            out["integers"] = list(range(lo, hi + 1))
    else:
        out["neighbors"] = [{"k": k, "percent": 100 * k / size} for k in (hi, lo) if 0 <= k <= size]
    return out


def recompute(spec):
    vals = [parse_cell(v, spec.get("unit", "")) for v in spec["values"]]
    shown = parse_cell(spec["reported"], spec.get("result_unit", spec.get("unit", "")))
    if not vals or any(c is None for c in vals) or not shown:
        raise ValueError("Missing operand or ambiguous printed number")
    if len({v["unit"] for v in vals}) > 1:
        raise ValueError("Incompatible units in calculation")
    v, r = (np.array([c[k] for c in vals]) for k in ("value", "radius"))
    kind = spec["kind"]
    if kind not in ("percentage_points", "relative_percent") and vals[0]["unit"] != shown["unit"]:
        raise ValueError("Result unit does not match the operands")
    if kind == "percentage_points" and vals[0]["unit"] != "%":
        raise ValueError("Percentage point changes require a percentage or proportion")
    if float(spec.get("tolerance", 0)) < 0:
        raise ValueError("Negative tolerance")
    if kind in ("mean", "weighted_mean", "total"):
        w = np.asarray(spec["weights"] if kind == "weighted_mean" else np.ones(len(v)), dtype=float)
        if w.shape != v.shape or not np.isfinite(w).all() or np.min(w) < 0 or not np.sum(w):
            raise ValueError("Need one non-negative finite weight per value and a positive sum")
        if kind != "total":
            w = w / w.sum()
        center, radius = w @ v, w @ r
    elif kind in ("sample_std", "population_std"):
        ddof = int(kind == "sample_std")
        if len(v) <= ddof:
            raise ValueError("Insufficient runs for this variance convention")
        center = np.std(v, ddof=ddof)
        # Reverse triangle inequality on the centered vector (orthogonal projection).
        radius = np.linalg.norm(r) / math.sqrt(len(r) - ddof)
    elif kind in ("delta", "percentage_points", "relative_percent"):
        if len(v) != 2:
            raise ValueError("An improvement requires [baseline, new]")
        center, radius = v[1] - v[0], sum(r)
        if kind == "relative_percent":
            if v[0] - r[0] <= 0:
                raise ValueError("Nonpositive or uncertain relative baseline")
            ratios = [
                100 * ((v[1] + a * r[1]) / (v[0] + b * r[0]) - 1)
                for a, b in itertools.product((-1, 1), repeat=2)
            ]
            center = 100 * center / v[0]
            radius = max(abs(q - center) for q in ratios)
        if spec.get("direction") == "min":
            center = -center
    else:
        raise ValueError("Unknown calculation " + str(kind))
    tol = radius + shown["radius"] + float(spec.get("tolerance", 0))
    return {
        "kind": kind,
        "values": [v["raw"] for v in vals],
        "reported": shown["raw"],
        "recomputed": center,
        "computed_interval": [center - radius, center + radius],
        "reported_interval": shown["interval"],
        "absolute_error": abs(center - shown["value"]),
        "bound": tol,
        "consistent": bool(abs(center - shown["value"]) <= tol + 1e-12),
        "weights": spec.get("weights"),
    }


def column(raw):
    c = {"name": raw} if isinstance(raw, str) else raw.copy()
    name = c["name"]
    key = re.sub(r"[\[\(]\s*%+\s*[\]\)]|[%↑↓]", "", str(c.get("key", name)))
    direction = c.get("direction", "↓" if "↓" in name else "↑" if "↑" in name else "")
    c.update(
        key=norm(key),
        unit=c.get("unit", "%" if "%" in name else ""),
        sign=-1 if direction in SMALLER else 1 if direction in LARGER else 0,
    )
    return c


def prepare(t):
    t = dict(t)
    cols = [column(c) for c in t["columns"]]
    if any(not c["key"] for c in cols) or len({c["key"] for c in cols}) != len(cols):
        raise ValueError("Ambiguous or repeated metric headers. Resolve merged headers first.")
    t.setdefault("doc_id", "local")
    t.setdefault("id", uid("table", t))
    t["columns"] = {c["key"]: c for c in cols}
    rows = []
    for i, original in enumerate(t["rows"]):
        row = original.copy()
        row.setdefault("id", uid("row", t["id"], i, row["name"]))
        if isinstance(row["cells"], dict):
            cells = [row["cells"].get(c["name"]) for c in cols]
        else:
            cells = row["cells"]
        if len(cells) != len(cols):
            raise ValueError("Ragged row. Preserve missing cells as null.")
        row["cells"] = {c["key"]: parse_cell(v, c["unit"]) for c, v in zip(cols, cells)}
        rows.append(row)
    t["rows"] = rows
    return t


def ref(t, row):
    return (
        f"{t['doc_id']} p.{t.get('page', '?')} {t.get('label', t['id'])} / {row['name']} [{row['id']}]"
    )


def derived(key, col):
    return bool(col.get("aggregate")) or key in ("mean", "average", "avg", "avg.", "total", "sum")


def aligned(ta, a, tb, b):
    keys = list(dict.fromkeys([*ta["columns"], *tb["columns"]]))
    pairs, missing = [], []
    for k in keys:
        if any(derived(k, t["columns"].get(k, {})) for t in (ta, tb)):
            continue  # A derived column is not an independent observation.
        x, y = a["cells"].get(k), b["cells"].get(k)
        if x and y and x["unit"] == y["unit"]:
            pairs.append((k, x, y))
        else:
            missing.append(k)
    return pairs, missing


def best(t, key, exclude=None, replace=None):
    sign = t["columns"][key]["sign"]
    pool = []
    if not sign:
        return None
    for r in t["rows"]:
        if r["id"] == exclude or r.get("summary"):
            continue
        cell = (replace or {}).get(r["id"], r["cells"].get(key))
        if cell:
            pool.append((r, cell))
    if not pool or len({v["unit"] for _, v in pool}) > 1:
        return None
    top = max(sign * v["value"] for _, v in pool)
    threshold = max(sign * v["value"] - v["radius"] for _, v in pool)
    return {
        "value": top * sign,
        "winners": [r["name"] for r, v in pool if abs(sign * v["value"] - top) < 1e-10],
        "possible_with_rounding": [
            r["name"] for r, v in pool if sign * v["value"] + v["radius"] >= threshold - 1e-10
        ],
        "radius": max(v["radius"] for _, v in pool if abs(sign * v["value"] - top) < 1e-10),
    }


def fixed(diff, bounds):
    lo, hi = float(np.max(diff - bounds)), float(np.min(diff + bounds))
    shift = float(np.clip(np.median(diff), lo, hi)) if lo <= hi else float(np.mean(diff))
    return {
        "offset": shift,
        "interval": [lo, hi] if lo <= hi + 1e-10 else None,
        "residuals": (diff - shift).tolist(),
        "per_column_bounds": bounds.tolist(),
        "nonzero": bool(lo > 1e-10 or hi < -1e-10),
    }


def transform(x, y, rx, ry, tol):
    # The final quarter in source-column order is never used for parameter selection.
    n = max(3, int(0.75 * len(x)))
    if n >= len(x) or np.ptp(x[:n]) <= 1e-10:
        return None
    scale, shift = np.linalg.lstsq(np.column_stack((x[:n], np.ones(n))), y[:n], rcond=None)[0]
    residuals = y - (scale * x + shift)
    bound = abs(scale) * rx + ry + tol
    if (
        abs(scale) < 1e-10
        or np.any(abs(residuals) > bound + 1e-9)
        or abs(scale - 1) * np.ptp(x) <= max(2 * max(bound), 1e-9)
    ):
        return None
    return {
        "scale": scale,
        "offset": shift,
        "type": "scale" if abs(shift) <= max(bound) + 1e-10 else "affine",
        "residuals": residuals,
        "bounds": bound,
        "fit_n": n,
        "holdout_n": len(x) - n,
        "holdout_rmse": np.sqrt(np.mean(residuals[n:] ** 2)),
        "holdout_max_abs": max(abs(residuals[n:])),
    }


def rank_changes(t, row, pairs, changed):
    outcomes = {}
    for k, x, y in pairs:
        if k not in changed:
            continue
        before = best(t, k)
        after = best(t, k, replace={row["id"]: x})
        outcomes[k] = {
            "original": x["raw"],
            "current": y["raw"],
            "before": before,
            "restored": after,
            "rank_changed": before["winners"] != after["winners"] if before and after else None,
        }
    return outcomes


def comparable(a, b, ta, tb):
    for key in (
        "conditions",
        "protocol",
        "model_version",
        "split",
        "budget",
        "aggregation",
        "checkpoint",
    ):
        left, right = a.get(key, ta.get(key)), b.get(key, tb.get(key))
        if left is not None and right is not None and left != right:
            return False
    return True


def compare(res, ta, a, tb, b, min_cols, match_ratio, tol):
    same_doc = ta["doc_id"] == tb["doc_id"]
    same_method = norm(a.get("method", a["name"])) == norm(b.get("method", b["name"]))
    if same_doc and same_method and ta["id"] == tb["id"] and not a.get("conditions"):
        return
    pairs, missing = aligned(ta, a, tb, b)
    if not pairs:
        return
    keys = [p[0] for p in pairs]
    x, y, rx, ry = [np.array([p[i][k] for p in pairs]) for k in ("value", "radius") for i in (1, 2)]
    diff = y - x
    bounds = rx + ry + tol
    # Distinct printed values and interval overlap are different observations.
    same = [k for k, d in zip(keys, diff) if abs(d) <= tol + 1e-10]
    changed = [k for k, d, u in zip(keys, diff, bounds) if abs(d) > u + 1e-10]
    refs = [ref(ta, a), ref(tb, b)]
    detail = {
        "columns": keys,
        "n": len(keys),
        "original": [p[1]["raw"] for p in pairs],
        "current": [p[2]["raw"] for p in pairs],
        "missing_or_incompatible": missing,
        "same": same,
        "same_n": len(same),
        "differences": diff,
        "bounds": bounds,
        "order_changed": list(ta["columns"]) != list(tb["columns"]),
        "row_ids": [a["id"], b["id"]],
    }
    comparable_settings = comparable(a, b, ta, tb)
    exempt = not comparable_settings or any(r.get("rerun") or r.get("erratum") for r in (a, b))
    if same_doc and same_method and ta["id"] != tb["id"]:
        confirmed = bool(a.get("conditions", ta.get("conditions"))) and bool(
            b.get("conditions", tb.get("conditions"))
        )
        observe(
            res,
            "T7",
            refs,
            UNKNOWN if not confirmed or exempt else CANDIDATE if changed else CLEAR,
            "Different settings or a disclosed rerun"
            if exempt
            else "Repeated results differ"
            if changed
            else "Repeated results agree within precision",
            {**detail, "changed": changed, "conditions_confirmed": confirmed},
        )
    if len(keys) < min_cols:
        res["screen"]["too_few"] += 1
        return
    if min(len(set(x)), len(set(y))) < 3:
        res["screen"]["low_information"] += 1
        return
    if same_doc and same_method:
        return
    if same_doc and not exempt:
        res["screen"]["same_document_pairs"] += 1
    elif not same_doc and same_method and not exempt:
        res["screen"]["baseline_pairs"] += 1
    if len(same) == len(keys):
        if same_doc:
            if not same_method and not exempt:
                shared = a.get("source") and a.get("source") == b.get("source")
                observe(
                    res,
                    "T2",
                    refs,
                    CLEAR if shared else CANDIDATE,
                    "Common cited source" if shared else "Matching printed row under different names",
                    detail,
                )
        else:
            roles = [r.get("role", "unclear") for r in (a, b)]
            shared = bool(
                a.get("source")
                and a.get("source") == b.get("source")
                and all(v in ("public", "shared") for v in roles)
            )
            version = bool(ta.get("work_id") and ta.get("work_id") == tb.get("work_id"))
            rules = ["C1"]
            if not same_method and not shared:
                rules.append("C3")
            if a.get("ablation") or b.get("ablation"):
                rules.append("C4")
            observe(
                res,
                rules,
                refs,
                CLEAR if shared or version else UNKNOWN if exempt else CANDIDATE,
                "Same work or disclosed common result"
                if shared or version
                else "Cross-document row match. Check attribution",
                {
                    **detail,
                    "roles": roles,
                    "sources": [a.get("source"), b.get("source")],
                    "priority_review": "own" in roles and not shared and not version,
                    "ablations": [a.get("ablation"), b.get("ablation")],
                },
            )
        return
    if not same_doc and same_method and len(same) >= len(keys) * match_ratio and changed:
        changes = rank_changes(tb, b, pairs, changed)
        # Ranks are column-independent. Also include every unchanged column in the restored table.
        all_ranks = {k: best(tb, k, replace={b["id"]: v}) for k, v, _ in pairs}
        observe(
            res,
            "T6",
            refs,
            CLEAR if exempt else CANDIDATE,
            "Disclosed rerun, correction or incompatible protocol"
            if exempt
            else "Partially changed baseline row",
            {
                **detail,
                "changes": changes,
                "restored_all": all_ranks,
                "changed_winners": [k for k, r in changes.items() if r["rank_changed"]],
                "disclosure_or_different_settings": exempt,
                "current_source": b.get("source"),
            },
        )
    if exempt:
        res["screen"]["incompatible"] += 1
        return
    res["screen"]["eligible_pairs"] += 1
    offset = fixed(diff, bounds)
    if offset["interval"] and offset["nonzero"]:
        observe(
            res,
            "T3",
            refs,
            CANDIDATE,
            "Nonzero common offset fits all aligned columns",
            {**detail, **offset},
        )
    elif len(x) >= 4 and np.ptp(x[: max(3, int(0.75 * len(x)))]) > 1e-10:
        res["screen"]["affine_pairs"] += 1
        if model := transform(x, y, rx, ry, tol):
            observe(
                res,
                "T4",
                refs,
                CANDIDATE,
                "Affine relationship also fits held-out columns",
                {**detail, **model},
            )


def check_table(res, t, min_cols, tol):
    for row in t["rows"]:
        refs = [ref(t, row)]
        if row.get("summary"):
            continue
        advantages, bounds, sources = [], [], {}
        for k, c in t["columns"].items():
            cell = row["cells"][k]
            if not cell:
                continue
            if cell.get("bold") and c["sign"]:
                top = best(t, k)
                if top:
                    ok = row["name"] in top["possible_with_rounding"]
                    interpreted = t.get("bold_means_best") is True
                    observe(
                        res,
                        "T1",
                        refs,
                        CLEAR if ok else CANDIDATE if interpreted else UNKNOWN,
                        "Bold value agrees with ranking"
                        if ok
                        else "Check meaning of boldface and comparison group",
                        {
                            "column": k,
                            "value": cell["raw"],
                            "best": top,
                            "legend_confirmed": interpreted,
                        },
                    )
            if derived(k, c):
                explicit = c.get("aggregate", {})
                keys = explicit.get(
                    "columns",
                    [j for j, other in t["columns"].items() if not derived(j, other)],
                )
                kind = explicit.get("kind", "total" if k in ("sum", "total") else "mean")
                run_calc(
                    res,
                    {
                        **explicit,
                        "kind": kind,
                        "values": [row["cells"].get(norm(j)) for j in keys],
                        "reported": cell,
                        "ref": refs[0] + " / " + k,
                        "tolerance": tol,
                        "confirmed": bool(explicit) and bool(t.get("reviewed")),
                    },
                )
                continue
            other = best(t, k, exclude=row["id"])
            if other and c["sign"] and best(t, k):
                adv = c["sign"] * (cell["value"] - other["value"])
                bounds.append(cell["radius"] + other["radius"] + tol)
                advantages.append(adv)
                sources[k] = {
                    "best_others": other["winners"],
                    "baseline": other["value"],
                    "value": cell["value"],
                    "direction": c["sign"],
                    "advantage": adv,
                }
        if len(advantages) >= min_cols and len({v["baseline"] for v in sources.values()}) >= 3:
            res["screen"]["eligible_frontiers"] += 1
            offset = fixed(np.array(advantages), np.array(bounds))
            if offset["interval"] and offset["interval"][0] > 1e-10:
                observe(
                    res,
                    "T5",
                    refs,
                    CANDIDATE,
                    "Constant advantage over column-wise best alternatives",
                    {"sources": sources, **offset},
                )


def run_calc(res, spec):
    ref_id = spec.get("ref", uid("calculation", spec))
    try:
        check = recompute(spec)
        status = CLEAR if check["consistent"] else VERIFIED if spec.get("confirmed") else CANDIDATE
        observe(res, "T1", ref_id, status, f"{spec['kind']} compared with rounding bounds", check)
    except (TypeError, KeyError, ValueError) as e:
        observe(res, "T1", ref_id, UNKNOWN, str(e))


def claims(res, tables, items):
    for item in items:
        if item.get("kind") not in {"cell", "best", "all_best"}:
            continue
        at = item.get("ref", uid("claim", item))
        try:
            t = next(t for t in tables if t["id"] == item["table"])
            row = next(r for r in t["rows"] if r["name"] == item["row"] or r["id"] == item["row"])
            if not comparable(item, row, {}, t):
                raise ValueError("Claim and evidence refer to different settings")
            if item["kind"] == "all_best":
                requested = item.get("columns")
                if requested is not None and (
                    not isinstance(requested, list) or not all(isinstance(k, str) for k in requested)
                ):
                    raise ValueError("Expected a list of claim columns")
                keys = (
                    [column(k)["key"] for k in requested]
                    if requested is not None
                    else [k for k, c in t["columns"].items() if not derived(k, c)]
                )
                if not keys:
                    raise ValueError("No eligible task columns for this claim")
            else:
                if not isinstance(item["column"], str):
                    raise ValueError("Expected the name of a claim column")
                keys = [column(item["column"])["key"]]
            facts = {}
            for k in keys:
                cell = row["cells"][k]
                if not cell:
                    raise ValueError("Claim references a missing value")
                if item["kind"] == "cell":
                    claim = parse_cell(item["value"], cell["unit"])
                    if not claim or claim["unit"] != cell["unit"]:
                        raise ValueError("Claim units or precision unavailable")
                    ok = abs(claim["value"] - cell["value"]) <= claim["radius"] + cell["radius"] + 1e-10
                    facts[k] = {"claimed": claim["raw"], "actual": cell["raw"], "consistent": ok}
                else:
                    top = best(t, k)
                    if not top or not best(t, k, exclude=row["id"]):
                        raise ValueError(
                            "Missing comparison, unknown ranking direction or inconsistent units"
                        )
                    ok = row["name"] in top["possible_with_rounding"]
                    if item.get("strict") and len(top["winners"]) > 1:
                        ok = False
                    facts[k] = {"best": top, "actual": cell["raw"], "consistent": ok}
            agree = all(v["consistent"] for v in facts.values())
            observe(
                res,
                ["T7", "E4"],
                [at, ref(t, row)],
                CLEAR if agree else CANDIDATE,
                "Claim tested against referenced cells",
                facts,
            )
        except (KeyError, StopIteration, TypeError, ValueError) as e:
            observe(res, ["T7", "E4"], at, UNKNOWN, str(e) or "No unambiguous target for claim")


def check(data, min_cols=4, match_ratio=0.75, tolerance=0.0, max_pairs=30000):
    if min_cols < 3 or not 0 < match_ratio <= 1 or not 0 <= tolerance < math.inf or max_pairs < 1:
        raise ValueError(
            "Use min-cols >=3, 0 < match-ratio <=1, nonnegative tolerance and positive pair limit"
        )
    res = result(
        "check_tables",
        issues=list(data.get("issues", [])),
        parameters=dict(
            min_cols=min_cols, match_ratio=match_ratio, tolerance=tolerance, max_pairs=max_pairs
        ),
        screen=dict(
            pairs=0,
            same_document_pairs=0,
            affine_pairs=0,
            baseline_pairs=0,
            eligible_pairs=0,
            eligible_frontiers=0,
            too_few=0,
            low_information=0,
            incompatible=0,
        ),
    )
    tables = []
    for raw in data.get("tables", []):
        try:
            t = prepare(raw)
            check_table(res, t, min_cols, tolerance)
            tables.append(t)
        except (KeyError, ValueError, TypeError, IndexError) as e:
            issue(res, e, raw.get("id"), "parse_error")
    # Source tables precede the current paper, independently of input order.
    tables.sort(key=lambda t: {"original": 0, "comparison": 1, "primary": 2}.get(t.get("role"), 1))
    rows = [(t, r) for t in tables for r in t["rows"] if not r.get("summary")]
    for (ta, a), (tb, b) in itertools.combinations(rows, 2):
        if res["screen"]["pairs"] >= max_pairs:
            issue(res, "Pair budget exhausted. Remaining rows unexamined.")
            break
        res["screen"]["pairs"] += 1
        compare(res, ta, a, tb, b, min_cols, match_ratio, tolerance)
    for spec in data.get("calculations", []):
        run_calc(res, spec)
    claims(res, tables, data.get("claims", []))
    for item in data.get("protocols", []):
        try:
            ev = reachability(item["score"], item)
            status = (
                UNKNOWN
                if not ev["applicable"]
                else CLEAR
                if ev["feasible"]
                else VERIFIED
                if item.get("confirmed")
                else CANDIDATE
            )
            observe(
                res,
                "E1",
                item.get("ref", uid("protocol", item)),
                status,
                ev.get("reason", "Score compared with the integer trial grid"),
                {**ev, "protocol": item},
            )
        except (KeyError, ValueError, TypeError, ArithmeticError) as e:
            issue(res, e, item.get("ref"), "parse_error")
    return finish(
        res,
        len(tables) + len(res["observations"]),
        "No reliable tables, claims, calculations or evaluation protocols",
    )


def main():
    p = parser(__doc__, "check_tables.py run/extracted/index.json --out-dir checks --min-cols 4")
    p.add_argument("--min-cols", type=int, default=4, help="Minimum common columns for row screening")
    p.add_argument("--match-ratio", type=float, default=0.75, help="Minimum unchanged fraction for T6")
    p.add_argument(
        "--tolerance", type=float, default=0.0, help="Extra absolute tolerance in normalized units"
    )
    p.add_argument("--max-pairs", type=int, default=30000)
    a = p.parse_args()
    return run_cli(
        a,
        "tables",
        lambda o: check(load_inputs(o.inputs), o.min_cols, o.match_ratio, o.tolerance, o.max_pairs),
    )


if __name__ == "__main__":
    raise SystemExit(main())
