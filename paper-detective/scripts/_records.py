"""Local tabular records, bounded static Python data flow and protocol evidence."""

from __future__ import annotations

import ast
import csv
import itertools
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    UNKNOWN,
    errors,
    finish,
    issue,
    observe,
    plot_pair,
    read_json,
    result,
    uid,
)
from check_tables import parse_cell


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return dotted(node.value) + "." + node.attr
    return ""


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = literal(node.operand)
        return -val if val is not None else None
    return None


def trace_python(text, source):
    """Resolve assignment, branch and simple local call edges. Never execute source expressions."""
    if len(text) > 2_000_000:
        raise ValueError("Source too large for bounded static tracing")
    tree = ast.parse(text)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    traces = []
    aliases = {}
    limit = [15000]

    def link(node, kind, **extra):
        return {"line": node.lineno, "kind": kind, **extra}

    def paths(node, env, stack, conditions):
        limit[0] -= 1
        if limit[0] < 0:
            raise ValueError("Static data-flow budget exceeded")
        if isinstance(node, ast.Name):
            return env.get(node.id, [])
        if isinstance(node, (ast.List, ast.Tuple)):
            vals = [literal(v) for v in node.elts]
            if len(vals) >= 2 and all(x is not None for x in vals):
                return [[link(node, "literal", values=vals[:1024], truncated=len(vals) > 1024)]]
        if isinstance(node, ast.Call):
            key = dotted(node.func)
            first, _, rest = key.partition(".")
            func = aliases.get(first, first) + ("." + rest if rest else "")
            short = func.rsplit(".", 1)[-1]
            args = [paths(v, env, stack, conditions) for v in node.args]
            kwargs = {v.arg: paths(v.value, env, stack, conditions) for v in node.keywords}
            if key in functions and len(stack) < 5 and key not in stack:
                fn = functions[key]
                local = env.copy()
                local.update({arg.arg: v for arg, v in zip(fn.args.args, args)})
                local.update({k: v for k, v in kwargs.items() if k})
                return block(fn.body, local, stack + [key], conditions)
            prev = [p for group in args + list(kwargs.values()) for p in group]
            if isinstance(node.func, ast.Attribute):
                prev += paths(node.func.value, env, stack, conditions)
            rng = "random." in func or any(
                any(v["kind"] == "generator" for v in chain) for chain in prev
            )
            if short in ("default_rng", "RandomState", "Random") and rng:
                return [[link(node, "generator", call=func)]]
            if (
                short
                in {
                    "randn",
                    "rand",
                    "uniform",
                    "normal",
                    "gauss",
                    "random",
                    "random_sample",
                    "randint",
                    "choice",
                    "standard_normal",
                    "integers",
                    "sample",
                    "shuffle",
                }
                and rng
            ):
                return [[link(node, "random", call=func)]]
            if short in {"read_csv", "loadtxt", "genfromtxt", "read_json", "load", "open"}:
                return [[link(node, "external_input", call=func)]]
            if short in {
                "plot",
                "scatter",
                "bar",
                "barh",
                "fill_between",
                "errorbar",
                "boxplot",
                "imshow",
                "to_csv",
                "save",
                "savetxt",
                "dump",
                "write",
            }:
                # Separate independent x coordinates from metric-bearing y operands.
                for i, group in enumerate(args):
                    axis = (
                        "x"
                        if i == 0
                        and len(args) > 1
                        and short in {"plot", "scatter", "bar", "fill_between", "errorbar"}
                        else "value"
                    )
                    for chain in group:
                        traces.append(
                            {
                                "ref": source,
                                "function": stack[-1] if stack else "<module>",
                                "sink": link(node, "sink", call=func, argument=i, axis=axis),
                                "path": chain,
                                "conditions": conditions,
                                "call_stack": stack,
                            }
                        )
                for k, group in kwargs.items():
                    for chain in group:
                        traces.append(
                            {
                                "ref": source,
                                "function": stack[-1] if stack else "<module>",
                                "sink": link(node, "sink", call=func, argument=k, axis=k),
                                "path": chain,
                                "conditions": conditions,
                                "call_stack": stack,
                            }
                        )
            transform = short in {
                "where",
                "clip",
                "filter",
                "dropna",
                "replace",
                "convolve",
                "rolling",
                "ewm",
                "smooth",
                "gaussian_filter1d",
                "sort_values",
                "drop_duplicates",
                "head",
                "nlargest",
                "interpolate",
                "maximum",
                "minimum",
            }
            return [
                p + [link(node, "transform" if transform else "call", call=func)] for p in prev[:256]
            ]
        out = []
        children = [node.value] if isinstance(node, ast.Subscript) else list(ast.iter_child_nodes(node))
        for child in children:
            for path in paths(child, env, stack, conditions):
                out.append(
                    path
                    + [
                        link(
                            node, "transform" if isinstance(node, ast.Subscript) else type(node).__name__
                        )
                    ]
                )
                if len(out) >= 256:
                    return out
        return out

    def block(nodes, env, stack, conditions):
        returns = []
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    aliases[a.asname or a.name] = (
                        (getattr(node, "module", "") or "")
                        + ("." if getattr(node, "module", None) else "")
                        + a.name
                    )
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                value = paths(node.value, env, stack, conditions) if node.value is not None else []
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    key = dotted(target.value if isinstance(target, ast.Subscript) else target)
                    if key:
                        if isinstance(node, ast.AugAssign) or isinstance(target, ast.Subscript):
                            value = env.get(key, []) + value
                        env[key] = [
                            p + [link(node, "assign", name=key, guards=conditions)] for p in value[:256]
                        ]
            elif isinstance(node, ast.Expr):
                paths(node.value, env, stack, conditions)
            elif isinstance(node, ast.Return) and node.value:
                returns.extend(
                    [
                        p + [link(node, "return", function=stack[-1] if stack else "")]
                        for p in paths(node.value, env, stack, conditions)
                    ]
                )
                break
            elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                branches = [node.body, getattr(node, "orelse", [])] + [
                    h.body for h in getattr(node, "handlers", [])
                ]
                if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
                    branches = [node.body if node.test.value else node.orelse]
                merged = defaultdict(list)
                for i, sub in enumerate(branches):
                    local = env.copy()
                    returns.extend(
                        block(sub, local, stack, conditions + [{"line": node.lineno, "branch": i}])
                    )
                    for k, v in local.items():
                        merged[k].extend(v)
                env.update({k: v[:256] for k, v in merged.items()})
        return returns[:256]

    block(tree.body, {}, [], [])
    return traces


RUN_FIELDS = ("experiment", "method", "dataset", "version", "split", "metric", "unit", "checkpoint")
STEP_AXES = ("step", "epoch", "iteration", "time", "x")


def source_series(data, source, rows, axis, field, label, context=None):
    """Index a real measured column and retain exact record locations for spot checks."""
    ref = source["source"]
    try:
        x = [float(r[axis]) for r in rows]
        y = [float(r[field]) for r in rows]
        if not np.isfinite(x + y).all() or not 2 <= len(x) <= 100000:
            raise ValueError("Invalid or incomplete measurements")
        meta = dict(context or {})
        method = meta.pop("method", None)
        unit = meta.pop("unit", None) or "axis units"
        data["series"].append(
            {
                **meta,
                "id": uid("series", source["id"], label)
                if context is None
                else uid("series", source["id"], axis, field, context),
                "doc_id": source["id"],
                "label": label,
                "x": x,
                "y": y,
                "kind": "line",
                "method": "source",
                "run_method": method,
                "space": "data",
                "unit": unit,
                "ref": ref,
                "error": 0,
                "record_refs": [r["ref"] for r in rows] if context is not None else None,
            }
        )
    except (ValueError, TypeError, KeyError, OverflowError):
        issue(data, "Incomplete numerical series. Gaps not interpolated.", f"{ref} / {label}")


def ingest(path, source, data):
    p = Path(path)
    suffix = p.suffix.lower()
    ref = source["source"]
    if suffix == ".py":
        try:
            traces = trace_python(p.read_text("utf-8-sig"), ref)
            data["artifacts"].append(
                {"id": source["id"], "ref": ref, "kind": "python", "traces": traces}
            )
        except (SyntaxError, ValueError, RecursionError) as exc:
            issue(data, "Python parsing failed: " + str(exc), ref, "parse_error")
        return
    if suffix in (".csv", ".tsv"):
        with p.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ",")
            headers = reader.fieldnames or []
            if len(set(headers)) != len(headers):
                raise ValueError("Duplicate data headers. Align the intended columns first.")
            rows, lines = [], []
            for row in itertools.islice(reader, 100001):
                rows.append(row)
                lines.append(reader.line_num)
        if rows and not ({"score", "sample_id"} & rows[0].keys()):
            keys = list(rows[0])
            if str(keys[0]).casefold() in STEP_AXES:
                for name in keys[1:]:
                    source_series(data, source, rows, keys[0], name, name)
                return
    elif suffix in (".log", ".jsonl"):
        rows = []
        with p.open(encoding="utf-8-sig") as stream:
            for j, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Record is not a JSON object")
                    rows.append({**row, "ref": f"{ref}:{j}"})
                except ValueError:
                    issue(data, "Unrecognized log record. Inspect locally.", f"{ref}:{j}", "parse_error")
                if j >= 100000:
                    issue(data, "Log line limit reached", ref)
                    break
    elif suffix == ".json":
        obj = read_json(p)
        rows = obj if isinstance(obj, list) else [obj]
    else:
        issue(
            data, "Static source indexed by hash. Requires manual syntax or configuration review.", ref
        )
        return
    if len(rows) > 100000:
        issue(data, "Record budget reached. Subset incomplete.", ref)
    trajectories = defaultdict(list)
    for j, row in enumerate(rows[:100000], 2 if suffix in (".csv", ".tsv") else 1):
        if not isinstance(row, dict):
            issue(data, "Non-object record", ref)
            continue
        if suffix in (".csv", ".tsv"):
            where = f"{ref}:{lines[j - 2]}"
        else:
            where = row["ref"] if suffix in (".log", ".jsonl") else f"{ref}:{j}"
        if "sample_id" in row and row.get("split"):
            valid_id = row["sample_id"] is not None and bool(str(row["sample_id"]).strip())
            if not valid_id:
                issue(data, "Missing sample identifier. Excluded from split matching.", where)
            data["splits"].append(
                {
                    "ref": where,
                    "split": row["split"],
                    "dataset": row.get("dataset"),
                    "version": row.get("version"),
                    "ids_hashed": True,
                    "ids": [uid("sample", str(row["sample_id"]))] if valid_id else [],
                }
            )
        # A logged step is neither an independent trial nor a final score.
        axis = next((k for k in ("step", "epoch", "iteration") if k in row), None)
        if axis and "score" in row and "sample_id" not in row:
            identity = {
                k: row[k] for k in (*RUN_FIELDS, "run_id", "seed") if row.get(k) not in ("", None)
            }
            trajectories[axis, json.dumps(identity, sort_keys=True)].append({**row, "ref": where})
            continue
        if "score" in row or "run_id" in row:
            keys = (
                *RUN_FIELDS,
                "score",
                "run_id",
                "seed",
                "status",
                "rollouts",
                "repetitions",
                "samples",
            )
            data["runs"].append({**{k: row[k] for k in keys if k in row}, "ref": where})
        elif "sample_id" not in row and j < 5:
            issue(data, "Record lacks score, run_id or split identifiers. Review schema locally.", ref)

    for (axis, meta), points in trajectories.items():
        identity = json.loads(meta)
        label = (
            " / ".join(str(identity[k]) for k in ("method", "run_id", "metric", "seed") if k in identity)
            or "score"
        )
        source_series(data, source, points, axis, "score", label, identity)


def protocol_checks(data, res):
    for exp in data.get("experiments", []):
        ref = exp.get("ref", exp.get("id", "unlocated experiment"))
        if "reported_N" in exp or "official_N" in exp:
            official = exp.get("official_N")
            n = exp.get("reported_N")
            ok = exp.get("official_source") and exp.get("version") and exp.get("subset_confirmed")
            status = (
                UNKNOWN
                if not ok or not all(re.fullmatch(r"[1-9][0-9]{0,11}", str(v)) for v in (n, official))
                else CLEAR
                if int(n) == int(official)
                else CANDIDATE
            )
            observe(
                res,
                "E2",
                [ref, exp.get("official_source", "unknown")],
                status,
                "Official denominator comparison"
                if ok
                else "Need an official source, version and aligned subset",
                {
                    k: exp.get(k)
                    for k in (
                        "reported_N",
                        "official_N",
                        "version",
                        "filters",
                        "subset",
                        "official_source",
                    )
                },
            )
        if "settings" in exp:
            rows = exp["settings"]
            names = (
                "model_version",
                "tools",
                "budget",
                "retries",
                "timeout",
                "filter",
                "scorer",
                "aggregation",
            )
            known = [
                k for k in names if len(rows) > 1 and all(k in r and r[k] is not None for r in rows)
            ]
            differing = {
                k: [{"method": r["method"], "value": r[k], "ref": r.get("ref")} for r in rows]
                for k in known
                if any(r[k] != rows[0][k] for r in rows[1:])
            }
            observe(
                res,
                "E6",
                ref,
                CANDIDATE if differing else CLEAR if len(known) == len(names) else UNKNOWN,
                "Comparison conditions. Assess whether differences affect the claim.",
                {"differing": differing, "unreported": [k for k in names if k not in known]},
            )
        if "test_feedback" in exp:
            info = exp["test_feedback"]
            observed = bool(
                info.get("selection_ref") and info.get("result_ref") and type(info.get("used")) is bool
            )
            observe(
                res,
                "E5",
                ref,
                (CANDIDATE if info.get("used") and info.get("allowed") is not True else CLEAR)
                if observed
                else UNKNOWN,
                "Selection evidence and test feedback",
                info,
            )
    by_set = defaultdict(lambda: defaultdict(set))
    locs = defaultdict(dict)
    for split in data.get("splits", []):
        dataset = (split.get("dataset") or "unspecified", split.get("version"))
        name = split["split"].casefold()
        ids = by_set[dataset][name]
        locations = locs[(dataset, name)]
        locations.setdefault(None, split.get("ref", name))
        for v in split["ids"]:
            if v is None or not str(v).strip():
                continue
            digest = (
                str(v)
                if split.get("ids_hashed") and re.fullmatch(r"sample-[a-f0-9]{16}", str(v))
                else uid("sample", str(v))
            )
            ids.add(digest)
            locations.setdefault(digest, split.get("ref", name))
    for dataset, groups in by_set.items():
        for a, b in itertools.combinations(sorted(groups), 2):
            both = sorted(groups[a] & groups[b])
            status = CANDIDATE if both else CLEAR
            if not groups[a] or not groups[b] or dataset[0] == "unspecified":
                status = UNKNOWN
            observe(
                res,
                "E5",
                [locs[(dataset, split)][both[0] if both else None] for split in (a, b)],
                status,
                "Intersection of observed sample IDs",
                {
                    "dataset": dataset[0],
                    "version": dataset[1],
                    "splits": [a, b],
                    "sizes": [len(groups[a]), len(groups[b])],
                    "intersection_count": len(both),
                    "sample_digests": both[:10],
                    "sample_locations": {
                        v: [locs[(dataset, split)][v] for split in (a, b)] for v in both[:10]
                    },
                    "coverage": "provided IDs only",
                },
            )
    for pair in data.get("citations", []):
        directions = [pair.get(k, {}) for k in ("a_to_b", "b_to_a")]

        def assessed(d):
            return (
                d.get("cites")
                if d.get("ref") and d.get("versions_checked") and d.get("aliases_checked")
                else None
            )

        values = [assessed(d) for d in directions]
        known = all(type(v) is bool for v in values)
        dates = ("a_submitted", "b_submitted", "a_public", "b_public")
        try:
            times = all(date.fromisoformat(pair.get(k)).isoformat() == pair[k] for k in dates)
        except (TypeError, ValueError):
            times = False
        overlap = pair.get("overlap_refs")
        # Missing citations alone supply no evidence of misconduct.
        status = (
            UNKNOWN if not (known and times and overlap) else CANDIDATE if not all(values) else CLEAR
        )
        observe(
            res,
            "C6",
            [pair.get("a", "A"), pair.get("b", "B")],
            status,
            "Review substantive overlap, availability at submission and anonymity together.",
            {
                **pair,
                "verified_directions": values,
                "timeline_known": times,
                "public_before_other_submission": [
                    pair["a_public"] <= pair["b_submitted"],
                    pair["b_public"] <= pair["a_submitted"],
                ]
                if times
                else [None, None],
            },
        )


def align_runs(data, res):
    groups = defaultdict(list)
    for row in data.get("runs", []):
        key = tuple(row.get(k) for k in RUN_FIELDS)
        groups[key].append(row)
    recomputed = []
    for key, rows in groups.items():
        records = []
        for i, r in enumerate(rows):
            v = r.get("score")
            try:
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError("nonfinite score")
            except (TypeError, ValueError):
                v = None
            records.append(
                {
                    "id": str(r.get("run_id", i)),
                    "value": v,
                    "ref": r.get("ref", "unlocated log"),
                    "status": r.get("status", "unknown"),
                    "seed": r.get("seed"),
                }
            )
        refs = [r["ref"] for r in records[:5]]
        scores = [r["value"] for r in records if r["value"] is not None]
        if len(scores) == len(rows):
            recomputed.append({"values": scores, "refs": refs, "mean": float(np.mean(scores))})
        res["run_summaries"].append(
            {
                "group": key,
                "count": len(rows),
                "valid_scores": len(scores),
                "mean_available": float(np.mean(scores)) if scores else None,
                "sample": records[:3],
            }
        )
        for exp in data.get("experiments", []):
            if "trajectory" in exp:
                continue
            fields = RUN_FIELDS
            if not exp.get("method") or any(
                exp.get(k) is not None and exp.get(k) != v for k, v in zip(fields, key)
            ):
                continue
            matches = [
                k
                for k in groups
                if all(exp.get(f) is None or exp.get(f) == v for f, v in zip(fields, k))
            ]
            ref = exp.get("ref", "unlocated claim")
            if len(matches) > 1 or len({r["id"] for r in records}) != len(records):
                observe(
                    res,
                    ["D3", "D5", "E3"],
                    ref,
                    UNKNOWN,
                    "Multiple run groups or repeated IDs. Align protocol first.",
                )
                continue
            actual = {
                "runs": len(rows),
                "seeds": len({r["seed"] for r in records if r["seed"] is not None}),
            }
            for k in ("rollouts", "repetitions", "samples"):
                if all(k in r for r in rows):
                    counts = [str(r[k]) for r in rows]
                    if all(v.isdecimal() and len(v) <= 12 for v in counts):
                        actual[k] = sum(map(int, counts))
            if "counts" in exp:
                for k, v in exp["counts"].items():
                    available = k in actual and (
                        k != "seeds" or all(r["seed"] is not None for r in records)
                    )
                    observe(
                        res,
                        "E3",
                        [ref, *refs],
                        (CLEAR if v == actual[k] else CANDIDATE) if available else UNKNOWN,
                        f"Declared and logged {k}",
                        {"unit": k, "reported": v, "observed": actual.get(k) if available else None},
                    )
            ids = exp.get("included_ids")
            agg = exp.get("aggregation")
            all_ids = {r["id"] for r in records}
            subset = set(map(str, ids)) if ids is not None else all_ids
            if not subset <= all_ids or not subset:
                observe(
                    res, ["D3", "D5"], ref, UNKNOWN, "Selection includes unavailable or empty run IDs"
                )
                continue
            included = [r for r in records if r["id"] in subset]
            omitted = [r for r in records if r["id"] not in subset]

            def stat(rs):
                values = [r["value"] for r in rs]
                if not values or None in values:
                    return None
                if agg == "mean":
                    return float(np.mean(values))
                if agg == "best" and exp.get("direction") in ("min", "max"):
                    return (min if exp["direction"] == "min" else max)(values)
                if agg == "total":
                    return float(sum(values))
                return None

            full, selected = stat(records), stat(included)
            ev = {
                "available": len(rows),
                "full": full,
                "selected": selected,
                "aggregation": agg,
                "included": sorted(subset),
                "omitted": omitted[:20],
                "omitted_n": len(omitted),
                "sample": records[:3],
                "disclosure": exp.get("disclosure"),
            }
            if ids is not None:
                status = CLEAR if not omitted or exp.get("disclosure") else CANDIDATE
                if agg == "best" and (selected != full or full is None):
                    status = UNKNOWN if full is None else CANDIDATE
                observe(
                    res,
                    ["D4", "D5"],
                    [ref, *refs],
                    status,
                    "Reported subset versus all available runs",
                    ev,
                )
            if "reported" in exp:
                shown = parse_cell(exp["reported"], exp.get("unit", ""))
                target = selected if exp.get("disclosure") else full
                if target is None or shown is None:
                    observe(
                        res,
                        "D3",
                        [ref, *refs],
                        UNKNOWN,
                        "Need complete numeric records and the aggregation convention",
                        ev,
                    )
                    continue
                factor = 100 if exp.get("unit") in ("fraction", "proportion", "ratio01") else 1
                if shown["unit"] == "%" and not exp.get("unit"):
                    observe(
                        res, "D3", [ref, *refs], UNKNOWN, "Align log and printed score units first", ev
                    )
                    continue
                target *= factor
                ok = abs(shown["value"] - target) <= shown["radius"] + 1e-10
                ev = {
                    **ev,
                    "reported": shown["raw"],
                    "absolute_error": abs(shown["value"] - target),
                    "rounding_bound": shown["radius"],
                    "target": target,
                }
                observe(
                    res,
                    "D3",
                    [ref, *refs],
                    CLEAR if ok else CANDIDATE,
                    "Recomputed reported aggregate from logged records",
                    ev,
                )
                if (
                    agg == "mean"
                    and not ok
                    and scores
                    and exp.get("direction") in ("min", "max")
                    and abs(
                        (min if exp["direction"] == "min" else max)(scores) * factor - shown["value"]
                    )
                    <= shown["radius"] + 1e-10
                ):
                    observe(
                        res,
                        "D5",
                        [ref, *refs],
                        CANDIDATE,
                        "Reported mean matches the best visible run. Verify selection policy.",
                        ev,
                    )
    return recomputed


def process_curve(values, spec):
    """Apply one documented plotting transform, without choosing parameters from the fit."""
    kind = spec.get("kind", "none")
    if kind == "none":
        return values.copy()
    if kind == "ewma":
        alpha = float(spec["alpha"])
        if not 0 < alpha <= 1:
            raise ValueError("EWMA alpha must be in (0,1]")
        transformed = values.copy()
        for i in range(1, len(values)):
            transformed[i] = alpha * values[i] + (1 - alpha) * transformed[i - 1]
        return transformed
    if kind == "trailing_mean":
        window = spec["window"]
        if type(window) is not int or not 1 <= window <= len(values):
            raise ValueError("Invalid trailing window")
        ends = np.arange(1, len(values) + 1)
        starts = np.maximum(ends - window, 0)
        cumulative = np.r_[0.0, np.cumsum(values)]
        return (cumulative[ends] - cumulative[starts]) / (ends - starts)
    if kind == "clip":
        low, high = float(spec["low"]), float(spec["high"])
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError("Invalid clipping bounds")
        return np.clip(values, low, high)
    raise ValueError("Unsupported plotting transform. Independently verify its formula.")


def trajectory_checks(data, res, out):
    from check_curves import grid

    series = {s["id"]: s for s in data.get("series", [])}
    for j, exp in enumerate(data.get("experiments", [])):
        if "trajectory" not in exp:
            continue
        refs = [exp.get("ref", "unlocated figure")]
        try:
            spec = exp["trajectory"]
            ids = spec["members"]
            if (
                not isinstance(ids, list)
                or not ids
                or len(ids) != len(set(ids))
                or spec["target"] in ids
            ):
                raise ValueError("Require distinct record IDs and a separate plotted series")
            inputs = [series[key] for key in ids]
            target = series[spec["target"]]
            refs.extend([*ids, target["id"]])
            if not exp.get("ref") or not all(
                s.get("method") == "source" and s.get("ref") for s in inputs
            ):
                raise ValueError(
                    "A figure location and independently indexed source records are required"
                )
            if any(s.get("space") != "data" or not s.get("unit") for s in [*inputs, target]):
                raise ValueError("Calibrate all data axes and align units first")
            if len(series) != len(data["series"]):
                raise ValueError("Duplicate series IDs cannot identify unique records")
            for key in ("dataset", "split", "checkpoint", "metric", "version"):
                if len({s[key] for s in [*inputs, target] if s.get(key) is not None}) > 1:
                    raise ValueError("Series and records disagree on " + key)
            x, values, radii = grid([*inputs, target])
            omitted = {s["id"]: len(s["y"]) - len(x) for s in [*inputs, target]}
            if any(omitted.values()):
                observe(
                    res,
                    ["D3", "D4"],
                    refs,
                    UNKNOWN,
                    "Incomplete alignment. Check truncation and missing steps.",
                    {"common_points": len(x), "unmatched": omitted},
                )
                continue
            mode = spec.get("aggregation", "single")
            if mode not in ("single", "mean", "weighted_mean") or (mode == "single" and len(ids) != 1):
                raise ValueError("Specify the aggregation across source runs")
            weights = np.asarray(
                spec["weights"] if mode == "weighted_mean" else np.ones(len(ids)), dtype=float
            )
            if (
                weights.shape != (len(ids),)
                or not np.all(np.isfinite(weights))
                or min(weights) < 0
                or weights.sum() <= 0
                or not math.isfinite(weights.sum())
            ):
                raise ValueError("Invalid run weights")
            weights = weights / weights.sum()
            raw = weights @ values[:-1]
            shown = values[-1]
            transform = spec.get("transform", {"kind": "none"})
            calculated = process_curve(raw, transform)
            # Convex averages, first-sample EWMA and clipping cannot increase an L-infinity bound.
            bound = float(weights @ radii[:-1] + radii[-1] + 1e-10)
            worst = int(np.argmax(abs(shown - calculated)))
            before = errors(shown, raw)
            after = errors(shown, calculated)
            comparison = {
                "target": target["id"],
                "max_at": x[worst],
                "observed": shown[worst],
                "recomputed": calculated[worst],
                "bound": bound,
                **after,
            }
            if out and j < 30:
                comparison["plot"] = plot_pair(
                    out,
                    ["lineage", j, refs],
                    x,
                    shown,
                    calculated,
                    "Source records and reported trajectory",
                    bound,
                    target["unit"],
                )
            evidence = {
                "aggregation": mode,
                "weights": weights,
                "transform": transform,
                "disclosure": exp.get("disclosure"),
                "record_sources": [
                    {"id": s["id"], "ref": s["ref"], "label": s.get("label")} for s in inputs
                ],
                "before": before,
                "after": after,
                "comparisons": [comparison],
                "x": x,
                "grid": "observed coordinates, no interpolation",
                "differences": shown - calculated,
                "sample": [
                    {
                        "step": x[i],
                        "record_ordinal": i + 1,
                        "record_refs": [
                            s["record_refs"][i]
                            if s.get("record_refs")
                            else s["ref"] + " / record " + str(i + 1)
                            for s in inputs
                        ],
                        "records": values[:-1, i],
                        "aggregate": raw[i],
                        "processed": calculated[i],
                        "plotted": shown[i],
                    }
                    for i in sorted({0, worst, len(x) - 1})
                ],
            }
            observe(
                res,
                "D3",
                refs,
                CLEAR if after["max_abs"] <= bound else CANDIDATE,
                "Recomputed plotted series from recorded observations",
                evidence,
            )
            if transform.get("kind", "none") != "none":
                status = (
                    UNKNOWN
                    if after["max_abs"] > bound
                    else CLEAR
                    if exp.get("disclosure") or before["max_abs"] <= bound
                    else CANDIDATE
                )
                observe(
                    res,
                    "D4",
                    refs,
                    status,
                    "Compare unprocessed values and the specified plotting transform",
                    evidence,
                )
        except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as e:
            observe(res, "D3", refs, UNKNOWN, "Cannot verify plotted records. " + str(e))


def check(data, out=None):
    res = result("records", run_summaries=[])
    trajectory_checks(data, res, out)
    try:
        protocol_checks(data, res)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        issue(res, exc, "protocol evidence", "parse_error")
    try:
        aggregates = align_runs(data, res)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        issue(res, exc, "run alignment", "parse_error")
        aggregates = []
    for artifact in data.get("artifacts", []):
        for trace in artifact.get("traces", []):
            src = trace["path"][0]
            sink = trace["sink"]
            ref = f"{trace['ref']}:{src['line']} -> {sink['line']}"
            axis = sink.get("axis")
            value_axis = axis in ("value", "y", "height", "data")
            if src["kind"] == "random":
                declared = artifact.get("purpose") in (
                    "simulation",
                    "illustration",
                    "resampling",
                    "jitter",
                    "initialization",
                )
                observe(
                    res,
                    "D1",
                    ref,
                    CLEAR if declared else CANDIDATE if value_axis else UNKNOWN,
                    "Static random-to-output path. Verify execution and purpose.",
                    trace,
                )
            if src["kind"] == "literal" and value_axis:
                vals = src.get("values", [])
                supported = [
                    x["refs"]
                    for x in aggregates
                    if not src.get("truncated")
                    and len(x["values"]) == len(vals)
                    and np.allclose(x["values"], vals, rtol=0, atol=1e-9)
                ]
                observe(
                    res,
                    "D2",
                    ref,
                    CLEAR if supported else UNKNOWN,
                    "Manual values match visible logs"
                    if supported
                    else "Manual values require lineage. No substitution inferred.",
                    {**trace, "matching_logs": supported},
                )
            if any(p["kind"] == "transform" for p in trace["path"]):
                observe(
                    res,
                    "D4",
                    ref,
                    UNKNOWN,
                    "Inspect this transformation and compare both sides before judging disclosure.",
                    trace,
                )
    return finish(
        res,
        len(res["observations"]) + len(res["run_summaries"]),
        "No aligned logs, source paths or protocol records",
    )
