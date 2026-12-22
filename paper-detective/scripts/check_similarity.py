"""Find continuous shared token spans and TF-IDF neighbors with reversible page offsets."""

from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from _core import CANDIDATE, CLEAR, finish, issue, load_inputs, observe, parser, result, run_cli, uid

TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+(?:['’][^\W_\u3400-\u9fff]+)*", re.UNICODE)
HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|method(?:s|ology)?|related work|experiments?|results?|discussion|conclusions?|references|bibliography|acknowledg(?:e)?ments?|appendix(?:\s+\w+)?|supplementary materials?|参考文献|实验|方法|摘要|附录|引言)\s*[:.]?\s*$",
    re.I,
)
EXCLUDE = re.compile(r'“[^”]*”|「[^」]*」|"[^"]{2,1500}"|\x60\x60.*?\'\'|https?://\S+', re.S)
TEMPLATE = re.compile(
    r"^\s*(?:published as a conference paper at .{0,40}|under review as a conference paper at .{0,40}|anonymous (?:authors?|submission).{0,60}|preprint\.?\s*(?:under review\.?)?|\d{1,4})\s*$",
    re.I,
)
REJOIN = re.compile(r"(?<=[A-Za-z])[-\u00ad][ \t]*\n[ \t]*(?=[A-Za-z])")


def normalize_page(text, skip):
    # Keep the original codepoint offsets, including both halves of hyphenated words.
    masked = bytearray(len(text))
    for start, stop in skip:
        start, stop = max(0, int(start)), min(len(text), int(stop))
        if start < stop:
            masked[start:stop] = b"\1" * (stop - start)
    for m in REJOIN.finditer(text):
        if not any(masked[m.start() : m.end()]):
            masked[m.start() : m.end()] = b"\2" * (m.end() - m.start())
    chars, positions = [], []
    for i, c in enumerate(text):
        if masked[i] == 2:
            continue
        for ch in "\x00" if masked[i] else unicodedata.normalize("NFKC", c).casefold():
            chars.append(ch)
            positions.append(i)
    return "".join(chars), positions


def tokenize(doc):
    tokens, exclusions = [], []
    section = "body"
    segment = 0
    for p in doc["pages"]:
        text = p["text"]
        span_skip = []
        headings = []
        offset = 0
        for line in text.splitlines(keepends=True):
            match = HEADING.match(line)
            if match:
                section = match[1].casefold()
                headings.append((offset, section))
            reason = None
            if section in ("bibliography", "references", "参考文献"):
                reason = "references"
            elif match or TEMPLATE.match(line):
                reason = "heading or template"
            if reason:
                span_skip.append((offset, offset + len(line), reason))
            offset += len(line)
        span_skip.extend((m.start(), m.end(), "quoted material or link") for m in EXCLUDE.finditer(text))
        span_skip.extend((s["start"], s["end"], s["reason"]) for s in p.get("exclude", []))
        exclusions.extend(
            {"page": p["page"], "start": a, "end": b, "reason": r} for a, b, r in span_skip
        )
        buf, pos = normalize_page(text, [(a, b) for a, b, _ in span_skip])
        prev = 0
        active = p.get("section", tokens[-1]["section"] if tokens else "body")
        h = 0
        for match in TOKEN.finditer(buf):
            start, end = pos[match.start()], pos[match.end() - 1] + 1
            if "\x00" in buf[prev : match.start()]:
                segment += 1
            while h < len(headings) and headings[h][0] <= start:
                active = headings[h][1]
                h += 1
            tokens.append(
                {
                    "term": match.group(),
                    "page": p["page"],
                    "start": start,
                    "end": end,
                    "section": active,
                    "part": segment,
                }
            )
            prev = match.end()
        if "\x00" in buf[prev:]:
            segment += 1
    return tokens, exclusions


def loc(tokens, i, j):
    a, b = tokens[i], tokens[j - 1]
    return {
        "page": a["page"],
        "start": a["start"],
        "end_page": b["page"],
        "end": b["end"],
        "section": a["section"],
        "token_range": [i, j],
        "length": j - i,
    }


def runs(tokens):
    for _, g in itertools.groupby(enumerate(tokens), lambda v: v[1]["part"]):
        group = list(g)
        yield group[0][0], group[-1][0] + 1


def ngrams(tokens, k):
    terms = [t["term"] for t in tokens]
    for lo, hi in runs(tokens):
        for i in range(lo, hi - k + 1):
            yield tuple(terms[i : i + k]), i


def matches(left, right, k, limit=200):
    index = defaultdict(list)
    for g, j in ngrams(right, k):
        index[g].append(j)
    found = []
    last = {}
    saturated = False
    visits = 0
    for g, i in ngrams(left, k):
        if len(index.get(g, [])) > 60:
            saturated = True
            continue
        for j in index.get(g, []):
            visits += 1
            if visits > 500000:
                return found, True
            if i < last.get(i - j, 0):
                continue
            n = k
            while (
                i + n < len(left)
                and j + n < len(right)
                and left[i + n]["part"] == left[i]["part"]
                and right[j + n]["part"] == right[j]["part"]
                and left[i + n]["term"] == right[j + n]["term"]
            ):
                n += 1
            last[i - j] = i + n
            found.append({"left": loc(left, i, i + n), "right": loc(right, j, j + n), "tokens": n})
            if len(found) >= limit:
                return found, True
    return sorted(found, key=lambda s: -s["tokens"]), saturated


def counts(tokens):
    # Word unigrams and bigrams, including adjacent Chinese character pairs.
    c = Counter(t["term"] for t in tokens)
    c.update(a["term"] + " " + b["term"] for a, b in zip(tokens, tokens[1:]) if a["part"] == b["part"])
    return c


def vector(c, idf):
    raw = {k: (1 + math.log(f)) * idf[k] for k, f in c.items()}
    den = math.sqrt(sum(x * x for x in raw.values())) or 1
    return {k: v / den for k, v in raw.items()}


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return min(1.0, sum(v * b.get(k, 0.0) for k, v in a.items()))


def chunks(tokens, window):
    for start, end in runs(tokens):
        if end - start < 8:
            continue
        for i in range(start, end, max(1, window // 2)):
            j = min(i + window, end)
            if j - i >= 8:
                yield (i, j), counts(tokens[i:j])
            if j == end:
                break


def check(data, min_tokens=16, threshold=0.8, window=90, max_pairs=1000):
    if not (
        4 <= min_tokens <= 1000 and 0.1 <= threshold <= 1 and 10 <= window <= 1000 and max_pairs >= 1
    ):
        raise ValueError("Use min-tokens 4..1000, threshold 0.1..1 and window 10..1000")
    res = result(
        "check_similarity",
        issues=list(data.get("issues", [])),
        parameters=dict(min_tokens=min_tokens, threshold=threshold, window=window, max_pairs=max_pairs),
        exclusions={},
        documents=[],
        pairs=[],
    )
    docs = []
    for d in data.get("documents", []):
        if d.get("role") == "support" and not d.get("work_id"):
            issue(res, "Unassigned supporting text excluded from cross-paper comparison.", d["id"])
            continue
        try:
            tokens, exclude = tokenize(d)
            res["exclusions"][d["id"]] = exclude
            if len(tokens) < min_tokens:
                issue(res, "Too little non-excluded text for comparison", d["id"])
                continue
            if len(tokens) > 120000:
                issue(res, "Document exceeds 120000 tokens. Restrict comparison scope.", d["id"])
                continue
            docs.append((d, tokens, counts(tokens)))
            res["documents"].append({"id": d["id"], "tokens": len(tokens)})
        except (KeyError, TypeError, ValueError) as e:
            issue(res, e, d.get("id"), "parse_error")
    df = Counter()
    for _, _, c in docs:
        df.update(c.keys())
    idf = {term: 1 + math.log((1 + len(docs)) / (1 + f)) for term, f in df.items()}
    vecs = [vector(c, idf) for _, _, c in docs]
    windows = []
    for d, t, _ in docs:
        chunks_i = list(itertools.islice(chunks(t, window), 601))
        if len(chunks_i) > 600:
            issue(
                res,
                "Windowed TF-IDF limited to first 600 windows. Full token matching retained.",
                d["id"],
            )
        windows.append([(key, vector(c, idf)) for key, c in chunks_i[:600]])
    for i, j in itertools.combinations(range(len(docs)), 2):
        if len(res["pairs"]) >= max_pairs:
            issue(res, "Pair budget exhausted")
            break
        a, left_tokens, _ = docs[i]
        b, r, _ = docs[j]
        if a["id"] == b["id"] or (a.get("work_id") and a["work_id"] == b.get("work_id")):
            continue
        overlap, truncated = matches(left_tokens, r, min_tokens)
        if truncated:
            issue(res, "Repetitive text or hit limit restricted enumeration", [a["id"], b["id"]])
        sim = cosine(vecs[i], vecs[j])
        # Sparse inverted index keeps local retrieval inexpensive on long documents.
        inverted = defaultdict(list)
        for key, w in windows[j]:
            for term, weight in w.items():
                inverted[term].append((key, weight))
        best = []
        for key, w in windows[i]:
            scores = defaultdict(float)
            for term, weight in w.items():
                for key2, target in inverted[term]:
                    scores[key2] += weight * target
            if scores:
                right, s = max(scores.items(), key=lambda x: x[1])
                best.append(
                    {"left": loc(left_tokens, *key), "right": loc(r, *right), "cosine": min(1.0, s)}
                )
        best = sorted(best, key=lambda p: -p["cosine"])[:5]
        coverage = {}
        for side, ts in [("left", left_tokens), ("right", r)]:
            covered = set()
            for hit in overlap:
                covered.update(range(*hit[side]["token_range"]))
            coverage[side] = len(covered) / len(ts)
        pair = {
            "documents": [a["id"], b["id"]],
            "cosine": sim,
            "local_tfidf": best,
            "continuous": overlap,
            "coverage": coverage,
            "partial": truncated,
        }
        res["pairs"].append(pair)
        candidate = bool(overlap or sim >= threshold or best and best[0]["cosine"] >= threshold)
        observe(
            res,
            "C5",
            pair["documents"],
            CANDIDATE if candidate else CLEAR,
            "Text overlap screening. Review attribution and standard descriptions.",
            {
                "pair_index": len(res["pairs"]) - 1,
                "cosine": sim,
                "coverage": coverage,
                "longest": overlap[0] if overlap else None,
                "best_window": best[0] if best else None,
            },
        )
    return finish(
        res, len(res["pairs"]), "Two independent documents with enough non-excluded text are required"
    )


def main():
    p = parser(__doc__, "check_similarity.py run/index.json --out-dir run/text --min-tokens 16")
    p.add_argument("--min-tokens", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--window", type=int, default=90)
    p.add_argument("--max-pairs", type=int, default=1000)
    a = p.parse_args()

    def compute(o):
        data = load_inputs([f for f in o.inputs if Path(f).suffix.lower() == ".json"])
        for f in o.inputs:
            path = Path(f)
            if path.suffix.lower() != ".json":
                raw = path.read_text("utf-8-sig")
                data["documents"].append(
                    {
                        "id": uid("doc", path.name, raw),
                        "pages": [{"page": i, "text": v} for i, v in enumerate(raw.split("\f"), 1)],
                    }
                )
        return check(data, o.min_tokens, o.threshold, o.window, o.max_pairs)

    return run_cli(a, "similarity", compute)


if __name__ == "__main__":
    raise SystemExit(main())
