"""Shared, local-only audit interchange and evidence utilities."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

RULES = tuple(f"{letter}{j}" for letter, n in zip("TFCED", (7, 9, 6, 6, 5)) for j in range(1, n + 1))
VERIFIED, CANDIDATE, CLEAR, UNKNOWN = STATES = (
    "Verified anomaly",
    "Suspicious observation",
    "No anomaly found",
    "Unable to verify",
)
ZH = dict(zip(STATES, ("已验证异常", "可疑现象", "未发现异常", "无法验证")))
LISTS = (
    "documents",
    "tables",
    "series",
    "media",
    "calculations",
    "claims",
    "protocols",
    "groups",
    "experiments",
    "citations",
    "runs",
    "splits",
    "artifacts",
    "limitations",
    "comparisons",
    "sources",
    "regions",
    "searches",
    "issues",
)
MAX_BYTES = 128 * 1024**2


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def versions():
    info = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "Pillow", "PyMuPDF", "matplotlib"):
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = "unavailable"
    return info


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(x):
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("Non-finite number in evidence")
    return x


def uid(kind, *parts):
    return (
        kind
        + "-"
        + digest(
            json.dumps(clean(parts), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        )[:16]
    )


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(clean(obj), ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(contents + "\n")


def read_json(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("JSON exceeds the 128 MiB input limit")

    def finite(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Non-finite input number")
        return value

    return json.loads(path.read_text("utf-8-sig"), parse_constant=reject_constant, parse_float=finite)


def reject_constant(x):
    raise ValueError(f"Invalid JSON number {x}")


def bundle():
    return {key: [] for key in LISTS}


def merge(dest, payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object containing named lists")
    required = {
        "documents": {"id", "pages"},
        "tables": {"columns", "rows"},
        "series": {"id", "y"},
        "media": {"id", "kind", "ref"},
        "groups": {"kind", "members"},
        "regions": {"page", "bbox"},
    }
    found = {}
    for key in LISTS:
        if key in payload:
            values = payload[key]
            if not isinstance(values, list):
                raise ValueError(f"{key} must be an array")
            for obj in values:
                if key == "limitations":
                    continue
                if not isinstance(obj, dict) or not required.get(key, set()) <= set(obj):
                    raise ValueError(f"Invalid {key} object. Need {sorted(required.get(key, set()))}.")
                if "id" in obj and not isinstance(obj["id"], str):
                    raise ValueError(f"Invalid {key} ID. Use a string.")
                if key == "documents" and (
                    not isinstance(obj["pages"], list)
                    or any(
                        not isinstance(p, dict) or not {"page", "text"} <= set(p) for p in obj["pages"]
                    )
                ):
                    raise ValueError("Documents need page objects with physical page and text")
                if key == "tables" and (
                    not isinstance(obj["columns"], list)
                    or not isinstance(obj["rows"], list)
                    or any(
                        not isinstance(r, dict) or not {"name", "cells"} <= set(r) for r in obj["rows"]
                    )
                ):
                    raise ValueError("Tables need column lists and rows with name and cells")
            found[key] = values
    if not found:
        raise ValueError("No recognized evidence collections in input")
    for key, values in found.items():
        dest[key].extend(values)
    return dest


def load_inputs(paths):
    data = bundle()
    for path in paths:
        try:
            obj = read_json(path)
            merge(data, obj)
        except (ValueError, OSError, TypeError) as exc:
            data["issues"].append({"source": Path(path).name, "kind": "parse_error", "reason": str(exc)})
    return data


def parser(description, example):
    p = argparse.ArgumentParser(
        description=description,
        epilog="Example\n  python " + example,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("inputs", nargs="+", help="Source file(s) or upstream JSON. See example.")
    p.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Directory for new artifacts. Existing results are preserved.",
    )
    return p


def result(name, **fields):
    return {
        "schema": 1,
        "tool": name,
        "versions": versions(),
        "execution": "ok",
        "issues": [],
        "observations": [],
        **fields,
    }


def issue(res, reason, obj=None, kind="missing_data"):
    res["issues"].append({"kind": kind, "object": obj, "reason": str(reason)})


def finish(res, count, absent):
    if not count:
        if not res["issues"]:
            issue(res, absent)
        res["execution"] = (
            "parse_error"
            if any(i.get("kind") == "parse_error" for i in res["issues"])
            else "missing_data"
        )
    res["objects"] = int(count)
    return res


def run_cli(args, name, compute):
    out = args.out_dir
    path = out / (name + ".json")
    try:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists. Choose a fresh --out-dir.")
        out.mkdir(exist_ok=True, parents=True)
        res = compute(args)
        res.setdefault(
            "parameters", {k: v for k, v in vars(args).items() if k not in ("inputs", "out_dir")}
        )
        write_json(path, res)
        print(
            json.dumps(
                {
                    "result": str(path),
                    "execution": res["execution"],
                    "objects": res.get("objects", 0),
                    "issues": len(res.get("issues", [])),
                }
            )
        )
        return {"ok": 0, "missing_data": 2, "parse_error": 3}[res["execution"]]
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        IndexError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        message = f"{type(exc).__name__}: {exc}"
        print(message, file=sys.stderr)
        if not path.exists() and not path.is_symlink():
            try:
                write_json(
                    path,
                    result(
                        name,
                        execution="parse_error",
                        issues=[{"kind": "parse_error", "reason": message}],
                    ),
                )
            except OSError:
                pass
        return 3


def observe(res, rules, refs, status, summary, evidence=None, **kwargs):
    rules = [rules] if isinstance(rules, str) else list(rules)
    refs = [refs] if isinstance(refs, str) else list(refs)
    if status not in STATES or not set(rules) <= set(RULES):
        raise ValueError("Invalid assessment")
    obs = dict(
        rule_ids=rules,
        source_refs=refs,
        status=status,
        summary=summary,
        evidence=evidence or {},
        **kwargs,
    )
    obs["evidence_id"] = uid("ev", rules, refs, summary, evidence)
    res["observations"].append(obs)
    return obs


def plot_pair(out, key, x, left, right, label, bound=None, unit=""):
    """Local evidence graphic with a common x grid and a separate signed residual axis."""
    path = Path("visualizations") / (uid("plot", key, x, left, right) + ".png")
    dest = Path(out) / path
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(f"Evidence plot already exists: {path}")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(out).resolve() / ".mplcache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(out).resolve() / ".mplcache"))
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.8, 4.8), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    top.plot(x, left, color="#073e53", lw=2.2, label="Observed")
    top.plot(x, right, "--", color="#db632b", lw=1.5, label="Recomputed")
    top.legend(frameon=False, ncol=2)
    top.set_title(label, loc="left", fontsize=12)
    top.set_ylabel(unit or "Value")
    diff = np.asarray(left) - right
    bottom.plot(x, diff, color="#256d85", lw=1.2)
    if bound is not None:
        bottom.fill_between(x, -np.asarray(bound), bound, alpha=0.14, color="#12968f", label="Tolerance")
    bottom.axhline(0, lw=0.7, color="#56727a")
    bottom.set(xlabel="x", ylabel="Difference")
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    with dest.open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    return str(path)


def norm(name):
    return re.sub(r"\s+", " ", str(name).strip().casefold())


def separate_papers(a, b):
    """A standalone support file does not establish an independent paper."""

    def work(item):
        if item.get("paper_role") == "support" and not item.get("work_id"):
            return None
        return item.get("work_id") or item.get("doc_id")

    first, second = work(a), work(b)
    return bool(first and second and first != second)


def valid_series(s):
    y = np.asarray(s["y"], dtype=float)
    x = np.asarray(s.get("x", np.arange(len(y))), dtype=float)
    if y.ndim != 1 or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite paired x and y arrays without gaps")
    if len(x) < 2 or len(x) > 100000:
        raise ValueError("Series length outside 2..100000")
    err = float(s.get("error", 0.0))
    xe = float(s.get("x_error", 0.0))
    if not math.isfinite(err) or err < 0 or not math.isfinite(xe) or xe < 0:
        raise ValueError("Invalid extraction error")
    return x, y, err


def errors(a, b):
    d = np.asarray(a, dtype=float) - b
    return {"rmse": float(np.sqrt(np.mean(d**2))), "max_abs": float(np.max(np.abs(d))), "n": len(d)}


def location(doc, page, label):
    return f"{doc} p.{page} {label}".strip()
