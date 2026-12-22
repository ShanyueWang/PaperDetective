"""Recover vector traces, marker sets and bands from indexed PDFs, or digitize a bounded bitmap."""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from _core import digest, finish, issue, load_inputs, parser, result, run_cli, uid
from check_images import IMAGES
from PIL import Image, ImageColor


def inside(p, b, pad=0):
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def middle(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def size(b):
    return b[2] - b[0], b[3] - b[1]


def number(text):
    s = text.strip().replace("−", "-").replace("–", "-").replace(",", "").rstrip("%")
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        m = re.fullmatch(r"10\^?\{?([+-]\d{1,2})\}?", s)
        return 10.0 ** int(m[1]) if m else None


def ticks(page, box, axis):
    x0, y0, x1, y1 = box
    tickpos = []
    for d in page["drawings"]:
        b = d["bbox"]
        w, h = size(b)
        if axis == "x" and w < 0.25 and 0 < h <= 10 and min(abs(y1 - b[1]), abs(y1 - b[3])) < 1:
            tickpos.append(b[0])
        if axis == "y" and h < 0.25 and 0 < w <= 10 and min(abs(x0 - b[2]), abs(x0 - b[0])) < 1:
            tickpos.append(b[1])
    points = []
    for span in page["spans"]:
        b = span["bbox"]
        x, y = middle(b)
        val = number(span["text"])
        if val is None:
            continue
        if axis == "x" and x0 - 3 <= x <= x1 + 3 and y1 < y <= y1 + max(12, span["size"] * 2.5):
            coord = x
        elif axis == "y" and y0 - 3 <= y <= y1 + 3 and -2 <= x0 - b[2] < max(14, span["size"] * 2.5):
            coord = y
        else:
            continue
        pos = min(tickpos, key=lambda p: abs(p - coord)) if tickpos else coord
        anchored = bool(tickpos and abs(pos - coord) < max(3, span["size"] * 0.6))
        points.append(
            {
                "position": pos if anchored else coord,
                "value": val,
                "label": span["text"],
                "bbox": b,
                "anchored": anchored,
            }
        )
    unique = {}
    for t in sorted(points, key=lambda p: p["position"]):
        unique.setdefault(round(t["position"], 3), t)
    return list(unique.values())


def calibration(points, mode="auto"):
    if len(points) < (3 if mode == "auto" else 2):
        return None
    p = np.array([x["position"] for x in points])
    v = np.array([x["value"] for x in points])
    if not (np.all(np.diff(v) > 0) or np.all(np.diff(v) < 0)) or np.ptp(p) < 1e-8:
        return None
    opts = []
    for scale in ["linear", "log"] if mode == "auto" else [mode]:
        if scale not in ("linear", "log") or (scale == "log" and v.min() <= 0):
            continue
        y = np.log10(v) if scale == "log" else v
        a, b = np.polyfit(p, y, 1)
        residual = float(np.max(abs(a * p + b - y)))
        if residual > max(np.ptp(y) * 0.004, abs(a) * 0.1):
            continue
        # Path encoding and tick-center uncertainty are in PDF points.
        pos_err = 0.001 if all(t.get("anchored") for t in points) else 0.55
        opts.append(
            {
                "scale": scale,
                "a": float(a),
                "b": float(b),
                "direction": "reversed" if a < 0 else "forward",
                "residual": residual,
                "error": residual + abs(a) * pos_err,
                "ticks": points,
                "normalized_residual": residual / np.ptp(y),
            }
        )
    return min(opts, key=lambda v: v["normalized_residual"]) if opts else None


def apply_axis(data, fit):
    z = np.asarray(data) * fit["a"] + fit["b"]
    if fit["scale"] == "log":
        if max(abs(z)) > 100:
            raise ValueError("Unsafe logarithmic extrapolation")
        v = 10**z
        return v, float(max(v) * (10 ** fit["error"] - 1))
    return z, fit["error"]


def explicit_axis(lo, hi, interval, mode):
    points = [{"position": p, "value": v, "anchored": True} for p, v in zip((lo, hi), interval)]
    return calibration(points, mode)


def split_lines(path):
    current = []
    for cmd in path["items"]:
        if cmd[0] != "l":
            if current:
                yield np.asarray(current)
            current = []
            continue
        if not current or current[-1] != cmd[1]:
            if current:
                yield np.asarray(current)
            current = [cmd[1]]
        current.append(cmd[2])
    if current:
        yield np.asarray(current)


def frame_for(path, page):
    b = path["bbox"]
    clip = path.get("clip")
    if clip and min(size(clip)) >= 10 and size(clip)[0] < 0.995 * size(page["bbox"])[0]:
        return clip
    # Filled axes rectangles in vector exports survive when there is no clip operator.
    candidates = [
        d["bbox"]
        for d in page["drawings"]
        if len(d["items"]) == 1
        and d["items"][0][0] == "re"
        and min(size(d["bbox"])) > 20
        and d["bbox"] != page["bbox"]
        and inside(b[:2], d["bbox"], 0.5)
        and inside(b[2:], d["bbox"], 0.5)
    ]
    if candidates:
        return min(candidates, key=lambda c: math.prod(size(c)))
    # Locate matching horizontal axes with both vertical sides.
    horiz = [
        d["bbox"]
        for d in page["drawings"]
        if size(d["bbox"])[1] < 0.15
        and size(d["bbox"])[0] >= max(15, 0.9 * size(b)[0])
        and d["bbox"][0] <= b[0] + 0.3
        and d["bbox"][2] >= b[2] - 0.3
    ]
    if len(horiz) < 100:
        frames = [
            [top[0], top[1], bot[2], bot[3]]
            for top, bot in itertools.product(horiz, repeat=2)
            if top[1] <= b[1]
            and bot[3] >= b[3]
            and abs(top[0] - bot[0]) < 1
            and abs(top[2] - bot[2]) < 1
            and bot[3] - top[1] > 15
        ]
        if frames:
            return min(frames, key=lambda c: math.prod(size(c)))
    return None


def panel_info(doc, page, frame, region=None):
    caps = [c for c in page.get("captions", []) if c["kind"] == "figure"]
    cap = (
        min(caps, key=lambda c: abs(c["bbox"][1] - frame[3]) + (200 if c["bbox"][1] < frame[1] else 0))
        if caps
        else {}
    )
    labels = []
    for s in page["spans"]:
        x, y = middle(s["bbox"])
        m = re.match(r"^\s*\(([a-zA-Z])\)", s["text"])
        if m and frame[0] - 10 <= x <= frame[2] + 10 and min(abs(y - frame[1]), abs(y - frame[3])) < 70:
            labels.append((min(abs(y - frame[1]), abs(y - frame[3])), m[1], s["text"]))
    label = min(labels) if labels else None
    fig = cap.get("label", "unresolved")
    panel = uid("panel", doc["id"], page["page"], frame)
    axes = {}
    for axis, (lo, hi) in {"x": (frame[0], frame[2]), "y": (frame[3], frame[1])}.items():
        if region and region.get(axis + "_range"):
            ax = explicit_axis(lo, hi, region[axis + "_range"], region.get(axis + "_scale", "linear"))
        else:
            ax = calibration(ticks(page, frame, axis))
        axes[axis] = ax
    return {
        "panel": panel,
        "figure": fig,
        "subfigure": label[1] if label else None,
        "subfigure_text": label[2] if label else None,
        "caption": cap.get("text"),
        "page": page["page"],
        "doc_id": doc["id"],
        "frame": frame,
        "axes": axes,
    }


def legend(path, page, frame):
    lines = []
    for d in page["drawings"]:
        w, h = size(d["bbox"])
        if (
            h > 0.25
            or not 3 <= w <= 55
            or d.get("color") != path.get("color")
            or abs(d["width"] - path["width"]) > 0.1
        ):
            continue
        if not inside(middle(d["bbox"]), frame, 18):
            continue
        right, y = d["bbox"][2:]
        for s in page["spans"]:
            x0 = s["bbox"][0]
            if (
                0 <= x0 - right < 20
                and abs(middle(s["bbox"])[1] - y) < max(3, s["size"] * 0.55)
                and number(s["text"]) is None
            ):
                lines.append({"text": s["text"], "bbox": s["bbox"], "stroke": d["object"]})
    if not lines and path.get("color"):
        # A shared legend may sit above adjacent panels, with filled color swatches.
        for d in page["drawings"]:
            w, h = size(d["bbox"])
            if not (2 < w < 25 and 1 < h < 12 and d.get("fill") == path["color"]):
                continue
            right, y = d["bbox"][2], middle(d["bbox"])[1]
            if not (frame[1] - 60 <= y <= frame[3] + 40):
                continue
            for s in page["spans"]:
                if (
                    0 <= s["bbox"][0] - right < 12
                    and abs(middle(s["bbox"])[1] - y) < max(3, s["size"] * 0.5)
                    and number(s["text"]) is None
                ):
                    lines.append({"text": s["text"], "bbox": s["bbox"], "stroke": d["object"]})
    if len({v["text"] for v in lines}) == 1:
        return lines[0]
    return None


def vector_series(info, d, xy, kind, part, leg):
    x, y = xy.T
    axes = info["axes"]
    if all(axes.values()):
        x, xe = apply_axis(x, axes["x"])
        y, ye = apply_axis(y, axes["y"])
        space = "data"
    else:
        xe = ye = 0.001
        space = "pdf"
    reverse = kind != "scatter" and x[0] > x[-1]
    if reverse:
        x, y = x[::-1], y[::-1]
    return {
        **{k: v for k, v in info.items() if k != "axes"},
        "id": uid("series", info["panel"], d["object"], kind, part),
        "kind": kind,
        "object": d["object"],
        "part": part,
        "raw_xy": xy,
        "x": x,
        "y": y,
        "x_error": xe,
        "error": ye,
        "label": leg["text"] if leg else None,
        "legend": leg,
        "space": space,
        "width": d.get("width"),
        "color": d.get("color") or d.get("fill"),
        "opacity": d.get("opacity"),
        "clip": d.get("clip"),
        "smoothing": "unknown",
        "order": "reversed to increasing x" if reverse else "drawing order",
        "method": "vector",
        "geometry_only": space == "pdf" and not leg,
        "unit": "PDF pt" if space == "pdf" else "axis units",
    }


def figure_selected(info, requested):
    if not requested:
        return True

    def clean(s):
        return re.sub(r"figure|fig|[.()\s]|图", "", s.casefold())

    wanted = clean(requested)
    label = clean(str(info["figure"]))
    return wanted == label or wanted == label + str(info.get("subfigure") or "").casefold()


def page_series(doc, page, res, figure, bbox, regions, minimum):
    panels = {}
    markers = defaultdict(list)
    for d in page.get("drawings", []):
        b = d["bbox"]
        w, h = size(b)
        if bbox and not inside(middle(b), bbox):
            continue
        is_marker = bool(
            0.3 < w < 14
            and 0.3 < h < 14
            and 0.4 < w / h < 2.5
            and (d.get("fill") or any(x[0] in ("c", "re") for x in d["items"]))
        )
        if not is_marker and (len(d["items"]) < minimum - 1 or w < 10 or h < 0.1):
            continue
        region = next(
            (
                r
                for r in regions
                if r.get("page") == page["page"]
                and r.get("doc_id", doc["id"]) == doc["id"]
                and inside(middle(b), r["bbox"])
            ),
            None,
        )
        frame = (region or {}).get("bbox") or frame_for(d, page) or bbox
        if not frame:
            frame = b
        key = tuple(round(x, 2) for x in frame)
        if key not in panels:
            info = panel_info(doc, page, frame, region)
            if region:
                info.update({k: region[k] for k in ("figure", "subfigure") if k in region})
            panels[key] = info
        info = panels[key]
        if not figure_selected(info, figure) and not (bbox and figure):
            continue
        if bbox and figure and not figure_selected(info, figure):
            info["user_locator"] = figure
        if is_marker:
            markers[key, tuple(d.get("fill") or d.get("color") or ()), round(w, 1)].append(d)
            continue
        leg = legend(d, page, frame)
        if any(item[0] == "c" for item in d["items"]):
            issue(
                res,
                "Bezier path control points are not samples",
                f"{info['panel']} object {d['object']}",
            )
            continue
        for i, xy in enumerate(split_lines(d)):
            if len(xy) < minimum:
                continue
            dx = np.diff(xy[:, 0])
            if np.all(dx > 0) or np.all(dx < 0):
                res["series"].append(vector_series(info, d, xy, "line", i, leg))
            elif d.get("fill") is not None:
                # A filled band has paired top and bottom vertices on a shared x grid.
                xs = np.unique(xy[:, 0])
                if len(xs) >= minimum and len(xs) <= len(xy) // 2 and len(xy) < 12000:
                    limits = defaultdict(list)
                    for x, y in xy:
                        limits[x].append(y)
                    if all(len(v) >= 2 for v in limits.values()):
                        flip = info["axes"]["y"] is not None and info["axes"]["y"]["a"] < 0
                        for kind, fn in (
                            ("lower", max if flip else min),
                            ("upper", min if flip else max),
                        ):
                            pts = np.array([[x, fn(limits[x])] for x in xs])
                            res["series"].append(vector_series(info, d, pts, kind, i, leg))
                        continue
                issue(res, "Filled shape lacks paired vertices", f"{info['panel']} object {d['object']}")
            else:
                issue(
                    res,
                    "Repeated or reversing x. Inspect original path.",
                    f"{info['panel']} object {d['object']}",
                )
    for (key, _, _), items in markers.items():
        if len(items) < minimum:
            continue
        info = panels[key]
        points = np.asarray([middle(m["bbox"]) for m in items])
        s = vector_series(info, items[0], points, "scatter", 0, None)
        s["objects"] = [m["object"] for m in items]
        s["occlusion"] = "Marker centers only. Occluded observations may be missing."
        res["series"].append(s)
    used = {s.get("panel") for s in res["series"]}
    for info in panels.values():
        if info["panel"] in used:
            res["panels"].append(info)
            if not all(info["axes"].values()):
                issue(
                    res,
                    "Insufficient unambiguous ticks. Results limited to PDF coordinates.",
                    info["panel"],
                )


def bitmap(path, bbox, color, xrange, yrange, threshold=35, xscale="linear", yscale="linear"):
    if not bbox or not color:
        raise ValueError("Bitmap digitization needs an inspected --bbox and --color")
    with Image.open(path) as im:
        if im.width * im.height > 25_000_000:
            raise ValueError("Bitmap exceeds 25 MP")
        x0, y0, x1, y1 = map(int, bbox)
        if not (0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height):
            raise ValueError("Invalid pixel crop")
        a = np.array(im.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.int32)
    match = np.sum((a - np.array(ImageColor.getrgb(color), dtype=np.int32)) ** 2, axis=2) <= threshold**2
    pts = []
    excluded = []
    widths = []
    for j, col in enumerate(match.T):
        i = np.where(col)[0]
        if not len(i) or np.any(np.diff(i) > 1) or np.ptp(i) > max(5, len(col) * 0.12):
            excluded.append(j + x0)
            continue
        pts.append([j + x0 + 0.5, (i[0] + i[-1] + 1) / 2 + y0])
        widths.append(len(i))
    if len(pts) < 12 or len(pts) < 0.45 * (x1 - x0) or min(x1 - x0, y1 - y0) < 30:
        raise ValueError("Insufficient resolved pixels or severe occlusion")
    x, y = np.asarray(pts).T
    xe, ye = 0.5, max(widths) / 2 + 0.5
    space = "pixel"
    if xrange and yrange:
        fx = explicit_axis(x0, x1, xrange, xscale)
        fy = explicit_axis(y1, y0, yrange, yscale)
        if not fx or not fy:
            raise ValueError("Invalid axis range or scale")
        fx["error"] = abs(fx["a"]) * xe
        fy["error"] = abs(fy["a"]) * ye
        x, xe = apply_axis(x, fx)
        y, ye = apply_axis(y, fy)
        space = "data"
    return {
        "id": uid("bitmap", digest(path.read_bytes()), color, bbox),
        "method": "bitmap",
        "raw_xy": pts,
        "kind": "line",
        "space": space,
        "frame": bbox,
        "color": color,
        "x": x,
        "y": y,
        "error": ye,
        "x_error": xe,
        "excluded_columns": excluded,
        "interpolation": "none",
        "threshold": threshold,
        "x_range": xrange,
        "y_range": yrange,
        "x_scale": xscale,
        "y_scale": yscale,
        "limitation": "Pixel columns are not original sampling times. Never infer RNG order from them.",
    }


def extract(data, figure=None, bbox=None, minimum=6):
    if minimum < 3:
        raise ValueError("Minimum of three path vertices required")
    res = result(
        "extract_curves",
        series=[],
        panels=[],
        parameters=dict(figure=figure, bbox=bbox, min_points=minimum),
        issues=list(data.get("issues", [])),
    )
    for s in data.get("series", []):
        if bbox and (not s.get("bbox") or not inside(middle(s["bbox"]), bbox)):
            issue(res, "No PDF location for this supporting series in the selected crop.", s["id"])
            continue
        if figure and not figure_selected({"figure": "unresolved", **s}, figure):
            continue
        res["series"].append(s)
    for doc in data.get("documents", []):
        for p in doc["pages"]:
            if "drawings" not in p:
                continue
            try:
                page_series(doc, p, res, figure, bbox, data.get("regions", []), minimum)
            except (ValueError, KeyError, IndexError, TypeError, ArithmeticError) as e:
                issue(res, e, f"{doc['id']} p.{p['page']}", "parse_error")
    docs = {d["id"]: d for d in data.get("documents", [])}
    for s in res["series"]:
        doc = docs.get(s.get("doc_id")) if isinstance(s.get("doc_id"), str) else None
        if doc and doc.get("work_id"):
            s["work_id"] = doc["work_id"]
    return finish(
        res,
        len(res["series"]),
        "No usable paths in scope. Check panel locator, raw logs or a bounded raster crop.",
    )


def main():
    p = parser(
        __doc__,
        "extract_curves.py run/index.json --out-dir run/geometry\n  python extract_curves.py scan.png --bbox 40 20 410 280 --color '#2265a1' --x-range 0 100 --y-range 0 1 --out-dir crop",
    )
    p.add_argument("--figure")
    p.add_argument(
        "--bbox", nargs=4, type=float, help="PDF points or bitmap pixel coordinates, top-left origin"
    )
    p.add_argument("--color", help="Inspected series color, for example #196384")
    p.add_argument("--threshold", type=float, default=35)
    p.add_argument("--min-points", type=int, default=6)
    for axis in ("x", "y"):
        p.add_argument("--" + axis + "-range", nargs=2, type=float)
        p.add_argument("--" + axis + "-scale", choices=["log", "linear"], default="linear")
    a = p.parse_args()

    def compute(o):
        files = [Path(f) for f in o.inputs]
        data = load_inputs([f for f in files if f.suffix.lower() not in IMAGES])
        res = extract(data, o.figure, o.bbox, o.min_points)
        for path in files:
            if path.suffix.lower() in IMAGES:
                try:
                    res["series"].append(
                        bitmap(
                            path,
                            o.bbox,
                            o.color,
                            o.x_range,
                            o.y_range,
                            o.threshold,
                            o.x_scale,
                            o.y_scale,
                        )
                    )
                    if res["execution"] == "missing_data":
                        res["issues"] = [v for v in res["issues"] if v.get("object") is not None]
                    res["execution"] = "ok"
                except (ValueError, OSError) as exc:
                    issue(res, exc, path.name)
        return finish(res, len(res["series"]), "No readable geometry")

    return run_cli(a, "curves", compute)


if __name__ == "__main__":
    raise SystemExit(main())
