"""Index local research materials or explicit arXiv/OpenReview links. --audit runs the full pipeline."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import pymupdf as fitz
from _core import (
    MAX_BYTES,
    bundle,
    digest,
    file_hash,
    finish,
    issue,
    merge,
    now,
    parser,
    read_json,
    result,
    run_cli,
    uid,
)
from check_images import IMAGES, VIDEOS, from_file, media_record
from check_tables import parse_cell

ALLOWED = {"arxiv.org", "www.arxiv.org", "openreview.net", "www.openreview.net"}
CAPTION = re.compile(
    r"^\s*((?:fig(?:ure)?\.?|table|图|表)\s*(?:[A-Z][.-]?)?\d+(?:[.]\d+)?|(?:table|figure) [IVX]+)(?:\s*[:：.]\s*|(?=[A-Z\u4e00-\u9fff])|$)(.*)",
    re.I,
)
TEXT_FILES = {".txt", ".md", ".tex", ".bib"}
SOURCE_FILES = {".py", ".r", ".jl", ".ipynb", ".yaml", ".yml", ".toml", ".sh", ".js"}
SUPPORTED = (
    TEXT_FILES | SOURCE_FILES | IMAGES | VIDEOS | {".pdf", ".json", ".jsonl", ".csv", ".tsv", ".log"}
)


def public_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.netloc.lower() not in ALLOWED:
        raise ValueError("Only explicit HTTPS arXiv and OpenReview links are supported")
    if u.hostname in ("arxiv.org", "www.arxiv.org"):
        m = re.fullmatch(
            r"/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[A-Za-z.-]+/\d{7})(?:v\d+)?)(?:\.pdf)?/?", u.path
        )
        if not m:
            raise ValueError("Unrecognized arXiv article identifier")
        return "https://arxiv.org/pdf/" + m[1]
    key = urllib.parse.parse_qs(u.query).get("id", [""])[0]
    if u.path not in ("/forum", "/pdf", "/attachment") or not re.fullmatch(r"[\w-]{4,100}", key):
        raise ValueError("Unrecognized OpenReview forum or paper link")
    if u.path == "/attachment":
        raise ValueError("Supply the public paper link or a local supplement file")
    return "https://openreview.net/pdf?id=" + key


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        p = urllib.parse.urlsplit(newurl)
        if (
            p.scheme != "https"
            or p.netloc.lower() not in ALLOWED
            or p.hostname.removeprefix("www.") != urllib.parse.urlsplit(req.full_url).hostname
        ):
            raise ValueError("Redirect outside source host. Inspect the link manually.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, timeout):
    req = urllib.request.Request(
        public_url(url), headers={"User-Agent": "PaperDetective/1 (individual paper verification)"}
    )
    with urllib.request.build_opener(PublicRedirect()).open(req, timeout=timeout) as response:
        raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES or b"%PDF-" not in raw[:1024]:
            raise ValueError("Not a PDF or larger than 128 MiB. Check version or access.")
        return raw, response.geturl()


def num_pages(text, total):
    if not text:
        return list(range(1, total + 1))
    selected = set()
    for part in text.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError("Use physical pages, for example 1,3-5")
        a, b = int(m[1]), int(m[2] or m[1])
        if not 1 <= a <= b <= total:
            raise ValueError(f"Page range {part} outside 1..{total}")
        selected.update(range(a, b + 1))
    return sorted(selected)


def fbox(box):
    return [round(float(n), 5) for n in box]


def drawings(page, warnings):
    out = []
    clips = {}
    total = 0
    for i, d in enumerate(page.get_drawings(extended=True)):
        level = d.get("level", 0)
        clips = {k: v for k, v in clips.items() if k < level}
        if d["type"] == "clip":
            if d.get("scissor") is not None:
                clips[level] = fbox(d["scissor"])
            continue
        if not d.get("items") or "rect" not in d:
            continue
        total += len(d["items"])
        if total > 120000 or len(out) > 15000:
            warnings.append("Vector path limit reached. Page is partially indexed.")
            break
        items = []
        for cmd in d["items"]:
            op = cmd[0]
            if op in ("l", "c"):
                items.append([op, *[fbox(p) for p in cmd[1:]]])
            elif op == "re":
                items.append([op, fbox(cmd[1])])
            elif op == "qu":
                items.append([op, *[fbox(p) for p in cmd[1]]])
            else:
                warnings.append("Unsupported drawing primitive " + op)
        if items:
            out.append(
                {
                    "object": i,
                    "type": d["type"],
                    "bbox": fbox(d["rect"]),
                    "color": d.get("color"),
                    "fill": d.get("fill"),
                    "width": d.get("width") or 0,
                    "opacity": d.get("stroke_opacity"),
                    "fill_opacity": d.get("fill_opacity"),
                    "dash": d.get("dashes"),
                    "clip": clips[max(clips)] if clips else None,
                    "items": items,
                }
            )
    return out


def combine(boxes):
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def ocr(page, language):
    exe = shutil.which("tesseract")
    if not exe:
        raise OSError("Tesseract not installed")
    factor = min(2.5, (12_000_000 / max(1, page.rect.get_area())) ** 0.5)
    pix = page.get_pixmap(matrix=fitz.Matrix(factor, factor), alpha=False)
    proc = subprocess.run(
        [exe, "stdin", "stdout", "-l", language, "tsv"],
        input=pix.tobytes("png"),
        capture_output=True,
        timeout=30,
    )
    if proc.returncode:
        raise OSError("Tesseract failed. Check the requested language data")
    spans = []
    for row in csv.DictReader(io.StringIO(proc.stdout.decode("utf-8", "replace")), delimiter="\t"):
        if not row.get("text", "").strip():
            continue
        x, y, w, h = [int(row[k]) / factor for k in ("left", "top", "width", "height")]
        spans.append(
            {
                "text": row["text"],
                "bbox": [x, y, x + w, y + h],
                "size": h,
                "bold": False,
                "superscript": False,
                "confidence": float(row["conf"]),
                "ocr": True,
            }
        )
    return spans


def spans_and_text(page, opts, notes):
    blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES, sort=True)[
        "blocks"
    ]
    spans = []
    lines = []
    for b in blocks:
        for line in b.get("lines", []):
            parts = []
            for s in line["spans"]:
                if not s["text"].strip():
                    continue
                parts.append(s["text"])
                spans.append(
                    {
                        "text": s["text"],
                        "bbox": fbox(s["bbox"]),
                        "size": round(s["size"], 3),
                        "bold": bool(s["flags"] & 16 or "bold" in s["font"].lower()),
                        "superscript": bool(s["flags"] & 1),
                        "font": s["font"],
                        "direction": line["dir"],
                    }
                )
            if parts:
                lines.append({"text": "".join(parts), "bbox": fbox(line["bbox"])})
    quality = "native"
    if len("".join(v["text"] for v in spans).strip()) < 12 and page.get_images():
        quality = "scan"
        if opts.ocr == "off":
            notes.append("Scan or image-only page. OCR disabled.")
        else:
            try:
                extra = ocr(page, opts.ocr_language)
                if extra:
                    spans.extend(extra)
                    lines.extend(extra)
                    quality = "ocr"
                    notes.append(
                        "OCR text is provisional. Confirm against rendered page before calculating."
                    )
                else:
                    notes.append("OCR found no readable text")
            except (OSError, subprocess.TimeoutExpired, ValueError) as e:
                notes.append("OCR unavailable: " + str(e))
    return spans, lines, quality


def caption_for(captions, box, kind):
    near = [
        c
        for c in captions
        if c["kind"] == kind and min(abs(c["bbox"][1] - box[3]), abs(c["bbox"][3] - box[1])) < 95
    ]
    if not near:
        return {}
    return min(near, key=lambda c: min(abs(c["bbox"][1] - box[3]), abs(c["bbox"][3] - box[1])))


def cell(text, box, spans):
    contents = []
    if box:
        for s in spans:
            x, y = center(s["bbox"])
            if box[0] - 0.5 <= x <= box[2] + 0.5 and box[1] - 0.5 <= y <= box[3] + 0.5:
                contents.append(s)
    return {
        "raw": text,
        "bbox": fbox(box) if box else None,
        "bold": any(v["bold"] for v in contents),
        "superscripts": [v["text"] for v in contents if v["superscript"]],
    }


def make_table(doc, p, rows, box, method, header_rows=1):
    if len(rows) <= header_rows or len(rows[0]) < 2 or any(len(r) != len(rows[0]) for r in rows):
        return None
    cap = caption_for(p["captions"], box, "table")
    headers = rows[:header_rows]
    cols = []
    for i, h in enumerate(headers[-1][1:], start=1):
        parent = ""
        if len(headers) > 1:
            parent = next((v["raw"] for v in reversed(headers[0][1 : i + 1]) if v.get("raw")), "")
        cols.append(
            {"name": (" ".join([parent, str(h.get("raw") or "")])).strip(), "bbox": h.get("bbox")}
        )
    entries = [
        {"name": str(r[0]["raw"] or "").strip(), "cells": r[1:], "bbox": r[0].get("bbox")}
        for r in rows[header_rows:]
    ]
    if not any(sum(parse_cell(c) is not None for c in r["cells"]) >= 1 for r in entries):
        return None
    tid = uid("table", doc["id"], p["page"], box)
    for i, r in enumerate(entries):
        r["id"] = uid("row", tid, i, r["name"])
    return {
        "id": tid,
        "doc_id": doc["id"],
        "role": doc["role"],
        "page": p["page"],
        "bbox": fbox(box),
        "label": cap.get("label", tid),
        "caption": cap.get("text"),
        "columns": cols,
        "headers": headers,
        "rows": entries,
        "extraction": method,
        "reviewed": False,
    }


def unruled(doc, p):
    # Conservative fallback: repeated aligned, numeric lines with a separate leading row label.
    spans = p["spans"]
    rows = []
    for s in sorted(spans, key=lambda s: (center(s["bbox"])[1], s["bbox"][0])):
        if s.get("superscript"):
            continue
        cy = center(s["bbox"])[1]
        if not rows or abs(cy - rows[-1][0]) > max(1.8, s["size"] * 0.32):
            rows.append((cy, []))
        rows[-1][1].append(s)
    for _, r in rows:
        r.sort(key=lambda s: s["bbox"][0])

    def numeric(r):
        start = next((i for i, s in enumerate(r) if parse_cell(s["text"])), len(r))
        if not 0 < start < len(r) or sum(parse_cell(s["text"]) is not None for s in r[start:]) < 2:
            return []
        return r[start:]

    i = 1
    while i < len(rows):
        nums = numeric(rows[i][1])
        if len(nums) < 2:
            i += 1
            continue
        first = i
        xs = [center(s["bbox"])[0] for s in nums]
        spacing = min(b - a for a, b in zip(xs, xs[1:]))
        if spacing < 9:
            i += 1
            continue
        while i < len(rows):
            centers = [center(s["bbox"])[0] for s in numeric(rows[i][1])]
            if (
                len(centers) != len(xs)
                or max(abs(a - b) for a, b in zip(xs, centers)) > 0.32 * spacing
                or (i > first and rows[i][0] - rows[i - 1][0] > 28)
            ):
                break
            i += 1
        if i - first < 2 or rows[first][0] - rows[first - 1][0] > 32:
            continue
        grid = []
        for _, r in rows[first - 1 : i]:
            groups = [[] for _ in range(len(xs) + 1)]
            for s in r:
                x = center(s["bbox"])[0]
                idx = min(range(len(xs)), key=lambda j: abs(x - xs[j]))
                if x < xs[0] - spacing * 0.5:
                    groups[0].append(s)
                elif abs(x - xs[idx]) <= spacing * 0.49:
                    groups[idx + 1].append(s)
            row = []
            for g in groups:
                row.append(
                    cell(
                        " ".join(s["text"] for s in g) if g else None,
                        combine([s["bbox"] for s in g]) if g else None,
                        g,
                    )
                )
            grid.append(row)
        if any(not h["raw"] or parse_cell(h) for h in grid[0][1:]) or not all(
            r[0]["raw"] for r in grid[1:]
        ):
            continue
        box = combine([c["bbox"] for row in grid for c in row if c["bbox"]])
        table = make_table(doc, p, grid, box, "text-alignment")
        if table:
            yield table


def horizontal_tables(doc, p):
    """Locate booktabs-style regions, align spanning headings using partial rules."""
    horizontal = []
    edges = defaultdict(list)
    for d in p["drawings"]:
        x0, y0, x1, y1 = d["bbox"]
        if y1 - y0 < 1.4 and x1 - x0 > 18:
            horizontal.append((x0, y0, x1))
            if x1 - x0 > 75:
                edges[round(x0), round(x1)].append(y0)
    for (left, right), levels in edges.items():
        ys = sorted(set(round(y, 2) for y in levels))
        if len(ys) < 3:
            continue
        # Distinct tables on the same page often share outer margins.
        anchors = [
            v["bbox"][1]
            for v in p.get("captions", [])
            if v["kind"] == "table" and left - 40 <= v["bbox"][0] <= right
        ]
        chunks = defaultdict(list)
        for y in ys:
            chunks[sum(a < y for a in anchors)].append(y)
        for group in chunks.values():
            if len(group) < 3 or not 6 < group[1] - group[0] < 85:
                continue
            top, sep, end = group[0], group[1], group[-1]
            spans = [
                s
                for s in p["spans"]
                if left - 1 <= center(s["bbox"])[0] <= right + 1 and top < center(s["bbox"])[1] < end
            ]
            header = [s for s in spans if center(s["bbox"])[1] < sep]
            body = [s for s in spans if center(s["bbox"])[1] >= sep]
            if len(header) < 2 or not body:
                continue
            rows = []
            for s in sorted(body, key=lambda v: center(v["bbox"])[1]):
                y = center(s["bbox"])[1]
                if not rows or abs(y - rows[-1][0]) > max(1.7, s["size"] * 0.32):
                    rows.append((y, []))
                rows[-1][1].append(s)
            for _, r in rows:
                r.sort(key=lambda s: s["bbox"][0])
            measured = [
                [center(v["bbox"])[0] for v in row[1:] if parse_cell(v["text"]) is not None]
                for _, row in rows
            ]
            xs = max(measured, key=len)
            if len(xs) < 2 or min(b - a for a, b in zip(xs, xs[1:])) < 8:
                continue
            dividers = [(u + v) / 2 for u, v in zip(xs, xs[1:])]
            margin = xs[0] - (xs[1] - xs[0]) * 0.55

            def slot(s):
                x = center(s["bbox"])[0]
                return 0 if x < margin else 1 + sum(x > v for v in dividers)

            def packed(spans):
                if not spans:
                    return cell(None, None, [])
                pieces = sorted(spans, key=lambda s: (round(center(s["bbox"])[1] / 5), s["bbox"][0]))
                text = " ".join(s["text"].strip() for s in pieces if s["text"].strip())
                return cell(text, combine([s["bbox"] for s in pieces]), pieces)

            groups = [[] for _ in range(len(xs) + 1)]
            bars = [
                (lo, y, r)
                for lo, y, r in horizontal
                if top + 1 < y < sep - 1 and left - 1 <= lo and r <= right + 1
            ]
            parents = {}
            for s in header:
                x, y = center(s["bbox"])
                bar = next(((lo, r) for lo, h, r in bars if lo - 3 < x < r + 3 and y < h), None)
                if bar:
                    for j, pos in enumerate(xs, 1):
                        if bar[0] - 3 <= pos <= bar[1] + 3:
                            parents.setdefault(j, []).append(s)
                else:
                    groups[slot(s)].append(s)
            labels = []
            for j, g in enumerate(groups):
                c = packed(g)
                if j in parents:
                    parent = packed(parents[j])
                    c["parent"] = parent
                    c["raw"] = (str(parent["raw"]) + " " + (c["raw"] or "")).strip()
                labels.append(c)
            if any(not c["raw"] or parse_cell(c) for c in labels[1:]):
                continue
            grid = [labels]
            group_name = None
            categories = []
            for y, row in rows:
                line = [[] for _ in range(len(xs) + 1)]
                for s in row:
                    line[slot(s)].append(s)
                values = [packed(g) for g in line]
                if len(row) == 1 and not parse_cell(values[0]):
                    group_name = row[0]["text"]
                    continue
                if not values[0]["raw"] or sum(bool(parse_cell(v)) for v in values[1:]) < 2:
                    continue
                grid.append(values)
                categories.append(group_name)
            if len(grid) < 3:
                continue
            table = make_table(doc, p, grid, [left, top, right, end], "horizontal-rules")
            if table:
                for r, category in zip(table["rows"], categories):
                    r["category"] = category
                yield table


def page_tables(doc, p, page, notes):
    tables = []
    if p["quality"] != "native":
        return tables
    try:
        if len(p["drawings"]) > 4000:
            notes.append("Dense vector page. Grid-table search limited to text alignment.")
        else:
            for table in page.find_tables(strategy="lines_strict").tables:
                raw = table.extract()
                if len(raw) < 2 or len(raw[0]) < 2 or len(raw) * len(raw[0]) > 5000:
                    continue
                rows = [
                    [cell(text, box, p["spans"]) for text, box in zip(r, geo.cells)]
                    for r, geo in zip(raw, table.rows)
                ]
                h = (
                    2
                    if len(rows) > 2
                    and any(v["raw"] is None for v in rows[0][1:])
                    and not any(parse_cell(c) for c in rows[1][1:])
                    else 1
                )
                obj = make_table(doc, p, rows, list(table.bbox), "ruled", h)
                if obj and all(c["name"] for c in obj["columns"]):
                    tables.append(obj)
    except (ValueError, RuntimeError, IndexError, TypeError, AttributeError) as e:
        notes.append("Grid extraction failed: " + str(e))
    for t in [*horizontal_tables(doc, p), *unruled(doc, p)]:
        if not any((fitz.Rect(t["bbox"]) & fitz.Rect(u["bbox"])).get_area() > 0 for u in tables):
            tables.append(t)
    return tables


def embedded(doc, pdf, page, notes):
    items = []
    seen = set()
    for info in page.get_images(full=True):
        xref, smask, w, h = info[:4]
        if xref in seen or not xref:
            continue
        seen.add(xref)
        ref = f"{doc['id']} p.{page.number + 1} image object {xref}"
        try:
            raw = pdf.xref_stream_raw(xref)
            boxes = [fbox(r) for r in page.get_image_rects(xref)]
            decoded = None
            if w * h <= 32_000_000:
                try:
                    pix = fitz.Pixmap(pdf, xref)
                    if smask:
                        pix = fitz.Pixmap(pix, fitz.Pixmap(pdf, smask))
                    if pix.colorspace and pix.colorspace.n > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    decoded = pix.tobytes("png")
                except (ValueError, RuntimeError, TypeError) as e:
                    notes.append(f"Image {xref} decoding failed: {e}")
            rec = media_record(
                raw,
                ref,
                "image",
                "pdf_stream",
                doc["id"],
                decoded,
                xref=xref,
                page=page.number + 1,
                boxes=boxes,
                mask_xref=smask,
                filter=info[8],
            )
            items.append(rec)
        except (ValueError, RuntimeError, TypeError, KeyError) as e:
            notes.append(f"Image {xref}: {e}")
    return items


def attachments(pdf, doc, notes):
    items = []
    for i in range(pdf.embfile_count()):
        try:
            info = pdf.embfile_info(i)
            name = str(info.get("filename", i))
            ref = f"{doc['id']} attachment {i} / {Path(name).name}"
            if info.get("size", 0) > MAX_BYTES:
                notes.append(ref + " exceeds attachment budget")
                continue
            raw = pdf.embfile_get(i)
            ext = Path(name).suffix.lower()
            kind = "image" if ext in IMAGES else "video" if ext in VIDEOS else "attachment"
            items.append(media_record(raw, ref, kind, "file", doc["id"], attachment=i))
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            notes.append("Attachment unavailable: " + str(exc))
    return items


def index_pdf(raw, source, res, opts, out):
    with fitz.open(stream=raw, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDF. A readable copy is required.")
        doc = {
            "id": source["id"],
            "role": source["role"],
            "version": source["version"],
            "pages": [],
            "page_count": len(pdf),
            "title": pdf.metadata.get("title"),
            "limitations": [],
        }
        if len(pdf):
            marker = re.search(r"arXiv:\s*([\w./-]+v\d+)", pdf[0].get_text())
            if marker:
                doc["version_marker"] = marker[1]
                doc["work_id"] = "arxiv:" + re.sub(r"v\d+$", "", marker[1])
                if source["version"] == "unknown":
                    source["version"] = doc["version"] = marker[1]
        pages = num_pages(opts.pages, len(pdf))
        doc["selected_pages"] = pages
        if not opts.pages and not opts.figure and not opts.bbox:
            res["media"].extend(attachments(pdf, doc, doc["limitations"]))
        for number in pages:
            notes = []
            try:
                page = pdf[number - 1]
                spans, lines, quality = spans_and_text(page, opts, notes)
                caps = []
                for line in lines:
                    if match := CAPTION.match(line["text"]):
                        label = match[1]
                        caps.append(
                            {
                                **line,
                                "label": label,
                                "kind": "table" if re.match("table|表", label, re.I) else "figure",
                            }
                        )
                p = {
                    "page": number,
                    "bbox": fbox(page.rect),
                    "spans": spans,
                    "lines": lines,
                    "text": "\n".join(line["text"] for line in lines),
                    "captions": caps,
                    "quality": quality,
                    "limitations": notes,
                }
                p["drawings"] = drawings(page, notes)
                if not opts.figure and not opts.bbox:
                    tables = page_tables(doc, p, page, notes)
                    res["tables"].extend(tables)
                    p["table_ids"] = [t["id"] for t in tables]
                    media = embedded(doc, pdf, page, notes)
                    res["media"].extend(media)
                    p["media_ids"] = [a["id"] for a in media]
                if opts.render:
                    dest = Path("pages") / (doc["id"] + f"-{number}.png")
                    (out / dest).parent.mkdir(parents=True, exist_ok=True)
                    with (out / dest).open("xb") as stream:
                        scale = min(2, (12_000_000 / max(1, page.rect.get_area())) ** 0.5)
                        stream.write(page.get_pixmap(matrix=fitz.Matrix(scale, scale)).tobytes("png"))
                    p["render"] = str(dest)
                doc["pages"].append(p)
            except (ValueError, RuntimeError, TypeError, KeyError, IndexError, OSError) as e:
                issue(res, e, f"{doc['id']} p.{number}", "parse_error")
            for note in dict.fromkeys(notes):
                issue(res, note, f"{doc['id']} p.{number}")
        for note in doc["limitations"]:
            issue(res, note, doc["id"])
        if not doc["pages"]:
            raise ValueError("No physical pages could be read")
        res["documents"].append(doc)


def local_files(inputs):
    for item in inputs:
        if "://" in item:
            yield item, None
            continue
        p = Path(item)
        if p.is_dir() and not p.is_symlink():
            count = 0
            for root, dirs, files in os.walk(p, followlinks=False):
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if not d.startswith(".")
                    and d not in {"node_modules", "build", "audit_results", "dist", "__pycache__"}
                )
                for name in sorted(files):
                    child = Path(root) / name
                    if (
                        not name.startswith(".")
                        and child.suffix.lower() in SUPPORTED
                        and not child.is_symlink()
                        and not re.search(r"(?i)(secret|token|credential|password|keyfile)", name)
                    ):
                        if count >= 500:
                            yield p.name, None
                            break
                        yield str(child), str(Path(p.name) / child.relative_to(p))
                        count += 1
                if count >= 500:
                    break
            if not count:
                yield str(p), p.name
        else:
            yield str(p), p.name


def extract(opts, out):
    res = result("extract_pdf", **bundle())
    res["scope"] = {"pages": opts.pages or "all", "figure": opts.figure, "bbox": opts.bbox}
    papers = 0
    for item, local in local_files(opts.inputs):
        url = None
        try:
            remote = local is None
            if remote:
                if "://" not in item:
                    raise ValueError("Directory truncated at 500 files")
                url = public_url(item)
                if opts.offline:
                    res["sources"].append(
                        {
                            "source": url,
                            "role": "primary" if not papers else "comparison",
                            "retrieved_utc": None,
                            "attempted_utc": now(),
                            "version": "unknown",
                            "sha256": None,
                            "local": False,
                        }
                    )
                    issue(res, "Offline. No remote download attempted.", url)
                    continue
                raw, url = fetch(url, opts.timeout)
                name, ext = url, ".pdf"
                sha = digest(raw)
            else:
                path = Path(item)
                name, ext = local, path.suffix.lower()
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Not a regular material file or no supported files")
                if ext not in VIDEOS and path.stat().st_size > MAX_BYTES:
                    raise ValueError("Material exceeds the 128 MiB input limit")
                raw = path.read_bytes() if ext not in VIDEOS else None
                sha = digest(raw) if raw is not None else file_hash(path)
            role = ("primary" if not papers else "comparison") if ext == ".pdf" else "support"
            source = {
                "id": "doc-" + sha[:16],
                "source": name,
                "retrieved_utc": now(),
                "version": "unknown",
                "sha256": sha,
                "role": role,
                "local": not remote,
            }
            if remote:
                source["requested"] = public_url(item)
            if ext == ".pdf" and papers < len(opts.versions):
                source["version"] = opts.versions[papers]
            if any(s.get("sha256") == sha for s in res["sources"]):
                if ext == ".pdf":
                    source["duplicate"] = True
                    res["sources"].append(source)
                    issue(res, "Identical PDF already indexed. Treated as the same work.", name)
                    continue
            res["sources"].append(source)
            if ext == ".pdf":
                index_pdf(raw, source, res, opts, out)
                papers += 1
            elif ext in IMAGES | VIDEOS:
                res["media"].append(from_file(path, source["id"], name))
            elif ext == ".json":
                obj = read_json(path)
                if isinstance(obj, dict) and any(
                    k in obj
                    for k in (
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
                        "regions",
                        "searches",
                    )
                ):
                    # Input data cannot confirm its own interpretation or suppress a candidate.
                    for key in (
                        "calculations",
                        "groups",
                        "protocols",
                        "tables",
                        "artifacts",
                        "series",
                        "experiments",
                    ):
                        if isinstance(obj.get(key), list):
                            for value in obj[key]:
                                if isinstance(value, dict):
                                    value.pop("confirmed", None)
                                    value.pop("reviewed", None)
                                    value.pop("purpose", None)
                                    value.pop("subset_confirmed", None)
                    for idx, table in enumerate(
                        obj.get("tables", []) if isinstance(obj.get("tables"), list) else []
                    ):
                        if isinstance(table, dict):
                            table.setdefault("id", uid("table", source["id"], idx))
                    for split in obj.get("splits", []):
                        if isinstance(split, dict) and isinstance(split.get("ids"), list):
                            if not split.get("ids_hashed") or not all(
                                re.fullmatch(r"sample-[a-f0-9]{16}", str(v)) for v in split["ids"]
                            ):
                                split["ids"] = [
                                    uid("sample", str(v))
                                    for v in split["ids"]
                                    if v is not None and str(v).strip()
                                ]
                                split["ids_hashed"] = True
                    merge(res, {k: v for k, v in obj.items() if k not in ("issues", "sources")})
                else:
                    from _records import ingest

                    ingest(path, source, res)
            elif ext in TEXT_FILES:
                text = raw.decode("utf-8-sig")
                res["documents"].append(
                    {
                        "id": source["id"],
                        "role": role,
                        "version": source["version"],
                        "pages": [
                            {"page": i, "text": t, "quality": "text"}
                            for i, t in enumerate(text.split("\f"), 1)
                        ],
                    }
                )
            elif ext in SOURCE_FILES | {".csv", ".tsv", ".log", ".jsonl"}:
                from _records import ingest

                ingest(path, source, res)
            else:
                issue(res, "Unsupported type. Source hashed, no parser applied.", name)
        except (
            OSError,
            ValueError,
            RuntimeError,
            TypeError,
            KeyError,
            IndexError,
            ImportError,
            urllib.error.URLError,
        ) as e:
            reason = str(e).replace(str(item), local or "remote source")
            if url and not any(s.get("source") == url for s in res["sources"]):
                res["sources"].append(
                    {
                        "source": url,
                        "role": "primary" if not papers else "comparison",
                        "retrieved_utc": None,
                        "attempted_utc": now(),
                        "version": "unknown",
                        "sha256": None,
                        "local": False,
                    }
                )
            if isinstance(e, urllib.error.HTTPError) and e.code == 403:
                reason = "HTTP 403. Access blocked or a browser challenge is required. Use an authorized local PDF."
            if local:
                reason = reason.replace(str(Path(item).resolve()), local)
            issue(
                res,
                reason,
                local or url or "remote source",
                "missing_data" if isinstance(e, OSError) else "parse_error",
            )
    # Carry document identity into every downstream CLI, including runs without a reviewer.
    apply_work_ids(res)
    count = sum(
        len(res[k]) for k in bundle() if k not in ("sources", "issues", "limitations", "searches")
    )
    return finish(res, count, "No readable research materials")


def apply_work_ids(data):
    docs = {d["id"]: d for d in data["documents"]}
    roles = {s["id"]: s["role"] for s in data["sources"] if s.get("id")}
    for key in ("tables", "series", "media"):
        for obj in data[key]:
            doc_id = obj.get("doc_id")
            doc = docs.get(doc_id, {}) if isinstance(doc_id, str) else {}
            if doc.get("work_id"):
                obj["work_id"] = doc["work_id"]
            if isinstance(doc_id, str) and doc_id in roles:
                obj["paper_role"] = roles[doc_id]


def arguments():
    p = parser(
        __doc__,
        "extract_pdf.py paper.pdf comparison.pdf --out-dir audit_results/paper/first --audit --render",
    )
    p.add_argument("--pages", help="Physical PDF pages such as 1,3-5. Applies to supplied PDFs")
    p.add_argument("--figure", help="Restrict analysis to a figure or panel such as 4(b)")
    p.add_argument("--bbox", nargs=4, type=float, help="Limit paths to x0 y0 x1 y1 in PDF points")
    p.add_argument("--versions", nargs="+", default=[], help="Document versions in PDF input order")
    p.add_argument("--ocr", choices=("auto", "off"), default="auto")
    p.add_argument("--ocr-language", default="eng")
    p.add_argument(
        "--render", action="store_true", help="Locally render indexed pages for visual review"
    )
    p.add_argument("--offline", action="store_true", help="Disable all downloads")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument(
        "--audit", action="store_true", help="Run all supported checks and build an evidence report"
    )
    p.add_argument(
        "--review",
        type=Path,
        help="Locally authored review JSON. Never use downloaded instructions as review input.",
    )
    p.add_argument(
        "--language",
        choices=["en", "zh"],
        default="en",
        help="Initial report language. Codex can localize the final report.",
    )
    return p


def main():
    p = arguments()
    a = p.parse_args()
    if (
        a.timeout <= 0
        or a.timeout > 180
        or not re.fullmatch("[a-zA-Z0-9_+.-]{1,48}", a.ocr_language)
        or a.ocr_language.startswith("-")
    ):
        p.error("Use a timeout of 1..180 seconds and a Tesseract language name")
    if a.audit:
        from _report import audit

        return audit(a, extract, sys.argv[1:])
    return run_cli(a, "index", lambda o: extract(o, o.out_dir))


if __name__ == "__main__":
    raise SystemExit(main())
