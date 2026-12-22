"""Match like-for-like source bytes, decoded pixels, perceptual hashes and informative regions."""

from __future__ import annotations

import io
import itertools
import warnings
from pathlib import Path

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    MAX_BYTES,
    UNKNOWN,
    digest,
    file_hash,
    finish,
    issue,
    load_inputs,
    observe,
    parser,
    result,
    run_cli,
    separate_papers,
    uid,
)
from PIL import Image, ImageOps
from scipy.fft import dctn

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
VIDEOS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}


def signature(values):
    bits = np.packbits(np.asarray(values, dtype=np.uint8).reshape(-1))
    return bits.tobytes().hex()


def features(im):
    if im.width * im.height > 32_000_000 or getattr(im, "n_frames", 1) != 1:
        raise ValueError("Single images up to 32 MP only. Byte hash retained.")
    im = ImageOps.exif_transpose(im).convert("RGBA")
    px = digest(f"{im.size}:RGBA:".encode() + im.tobytes())
    bg = Image.new("RGB", im.size, "white")
    bg.paste(im, mask=im.getchannel("A"))
    gray = bg.convert("L")
    tiny = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), float)
    dct = dctn(tiny, norm="ortho")[:8, :8].flatten()
    small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), float)
    tiles = []
    # Half and quarter windows on an overlapping grid. Exclude flat patches.
    for div in (2, 4):
        if min(im.size) < div * 24:
            continue
        for j, k in itertools.product(range(div * 2 - 1), repeat=2):
            box = [round(i * d / (div * 2)) for i, d in zip((j, k, j + 2, k + 2), im.size * 2)]
            crop = gray.crop(tuple(box))
            patch = np.asarray(crop.resize((16, 16), Image.Resampling.LANCZOS), float)
            if patch.std() < 12 or np.unique(patch).size < 20:
                continue
            tiles.append(
                {
                    "bbox": box,
                    "hash": signature(patch > patch.mean()),
                    "sample": patch.astype("u1").tobytes().hex(),
                }
            )
    return {
        "size": list(im.size),
        "pixel_sha256": px,
        "phash": signature(dct > np.median(dct[1:])),
        "dhash": signature(small[:, 1:] > small[:, :-1]),
        "contrast": float(tiny.std()),
        "tiles": tiles,
        "color_preview": np.asarray(bg.resize((12, 12)), dtype="u1").tobytes().hex(),
    }


def media_record(raw, ref, kind, level, doc_id=None, decoded=None, **meta):
    record = {
        "id": uid("media", doc_id, ref),
        "doc_id": doc_id,
        "ref": ref,
        "kind": kind,
        "level": level,
        "byte_sha256": digest(raw) if raw is not None else None,
        "byte_length": len(raw) if raw is not None else None,
        **meta,
    }
    if kind == "image":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                if decoded is None and level == "pdf_stream":
                    raise ValueError("Decoded stream unavailable")
                if isinstance(decoded, Image.Image):
                    record.update(features(decoded))
                else:
                    with Image.open(io.BytesIO(decoded if decoded is not None else raw)) as im:
                        record.update(features(im))
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            record["pixel_error"] = str(exc)
    return record


def from_file(path, doc_id=None, ref=None):
    p = Path(path)
    ext = p.suffix.lower()
    ref = ref or p.name
    if ext in IMAGES and p.stat().st_size <= MAX_BYTES:
        return media_record(p.read_bytes(), ref, "image", "file", doc_id)
    kind = "video" if ext in VIDEOS else "image" if ext in IMAGES else "attachment"
    r = media_record(None, ref, kind, "file", doc_id)
    r.update(byte_sha256=file_hash(p), byte_length=p.stat().st_size)
    return r


def distance(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


def mae(a, b):
    x, y = [np.frombuffer(bytes.fromhex(p), dtype=np.uint8).astype(float) for p in (a, b)]
    return float(np.mean(abs(x - y)))


def compare(a, b, hamming):
    levels_match = bool(a.get("level") and a["level"] == b.get("level"))
    byte_equal = bool(levels_match and a.get("byte_sha256") and a["byte_sha256"] == b.get("byte_sha256"))
    ev = {
        "levels": [a.get("level"), b.get("level")],
        "hashes": [a.get("byte_sha256"), b.get("byte_sha256")],
        "bytes_equal": byte_equal
        if levels_match and all(v.get("byte_sha256") for v in (a, b))
        else None,
        "matches": ["bytes"] if byte_equal else [],
        "labels": [a.get("label"), b.get("label")],
    }
    if not all(v["kind"] == "image" and v.get("pixel_sha256") for v in (a, b)):
        return ev
    same = a["pixel_sha256"] == b["pixel_sha256"]
    ph, dh = [distance(a[k], b[k]) for k in ("phash", "dhash")]
    color = mae(a["color_preview"], b["color_preview"])
    ev.update(
        pixels_equal=same,
        phash_distance=ph,
        dhash_distance=dh,
        color_mae=color,
        pixel_hashes=[a["pixel_sha256"], b["pixel_sha256"]],
    )
    if same:
        ev["matches"].append("pixels")
    elif max(ph, dh) <= hamming and color < 20 and min(a["contrast"], b["contrast"]) > 5:
        ev["matches"].append("perceptual")
    if not same and not byte_equal:
        local = []
        for x, y in itertools.product(a.get("tiles", []), b.get("tiles", [])):
            if distance(x["hash"], y["hash"]) > 5:
                continue
            delta = mae(x["sample"], y["sample"])
            if delta <= 2:
                local.append({"left": x["bbox"], "right": y["bbox"], "mae": delta})
        if local:
            ev["matches"].append("region")
            ev["regions"] = sorted(local, key=lambda v: v["mae"])[:8]
    return ev


def layers(a, b):
    """Two resolutions placed over the same page area can be alternate PDF layers."""
    if (
        not a.get("doc_id")
        or a.get("doc_id") != b.get("doc_id")
        or not a.get("page")
        or a.get("page") != b.get("page")
        or not a.get("boxes")
        or len(a["boxes"]) != len(b.get("boxes", []))
    ):
        return False
    for x, y in zip(sorted(a["boxes"]), sorted(b["boxes"])):
        width = max(0, min(x[2], y[2]) - max(x[0], y[0]))
        height = max(0, min(x[3], y[3]) - max(x[1], y[1]))
        intersection = width * height
        union = sum((z[2] - z[0]) * (z[3] - z[1]) for z in (x, y)) - intersection
        if union <= 0 or intersection / union < 0.97:
            return False
    return True


def check(data, hamming=7, max_pairs=10000):
    if not 0 <= hamming <= 64 or max_pairs < 1:
        raise ValueError("Require Hamming distance in [0,64] and a positive pair budget")
    res = result(
        "check_images",
        issues=list(data.get("issues", [])),
        parameters=dict(hamming=hamming, max_pairs=max_pairs),
        compared=0,
        unresolved_pairs=0,
        inventory=[],
    )
    for a in data.get("media", []):
        res["inventory"].append({k: v for k, v in a.items() if k not in ("tiles", "color_preview")})
        if a.get("pixel_error"):
            issue(res, a["pixel_error"], a["ref"])
        if not a.get("byte_sha256"):
            issue(res, "Original bytes unavailable at this level", a["ref"])
        elif a.get("level") == "pdf_stream" and len(a.get("boxes", [])) > 1:
            observe(
                res,
                "F8",
                a["ref"],
                CANDIDATE if a.get("purpose") == "experimental" else UNKNOWN,
                "One PDF object has multiple placements. Check experimental labels and shared illustration elements.",
                {"matches": ["same PDF object"], "byte_sha256": a["byte_sha256"], "boxes": a["boxes"]},
            )
    for i, (a, b) in enumerate(itertools.combinations(data.get("media", []), 2)):
        if i >= max_pairs:
            issue(res, "Media pair limit reached")
            break
        if a["kind"] != b["kind"] or a["id"] == b["id"]:
            continue
        ev = compare(a, b, hamming)
        if ev["bytes_equal"] is None and "pixels_equal" not in ev:
            continue
        res["compared"] += 1
        if ev["matches"]:
            shared = bool(a.get("source") and a["source"] == b.get("source"))
            same_work = bool(
                a.get("doc_id") != b.get("doc_id")
                and a.get("work_id")
                and a["work_id"] == b.get("work_id")
            )
            cross = separate_papers(a, b)
            tiny = any(
                v.get("boxes") and all(min(b[2] - b[0], b[3] - b[1]) < 12 for b in v["boxes"])
                for v in (a, b)
            )
            overlapping = layers(a, b)
            if overlapping:
                ev["limitation"] = (
                    "Objects occupy the same page locations. Check composited layers first."
                )
                ev["boxes"] = [a["boxes"], b["boxes"]]
            elif tiny:
                ev["limitation"] = (
                    "Small graphical element. Confirm that it represents an experimental result."
                )
            if (tiny or overlapping) and not (shared or same_work):
                res["unresolved_pairs"] += 1
            observe(
                res,
                ["F8"] + (["C2"] if cross else []),
                [a["ref"], b["ref"]],
                CLEAR if shared or same_work else UNKNOWN if tiny or overlapping else CANDIDATE,
                "Matched " + ", ".join(ev["matches"]) + ". Check labels, common sources and disclosure.",
                ev,
            )
    return finish(res, res["compared"], "Need two comparable media objects. Inventory retained.")


def main():
    p = parser(
        __doc__, "check_images.py original.png revised.jpg run/extracted/index.json --out-dir checks"
    )
    p.add_argument("--hamming", type=int, default=7)
    p.add_argument("--max-pairs", type=int, default=10000)
    a = p.parse_args()

    def compute(o):
        data = load_inputs([f for f in o.inputs if Path(f).suffix.lower() == ".json"])
        for i, f in enumerate(o.inputs):
            if Path(f).suffix.lower() != ".json":
                try:
                    data["media"].append(from_file(f, ref=f"file {i + 1} / {Path(f).name}"))
                except OSError as exc:
                    issue(data, exc, Path(f).name, "parse_error")
        return check(data, o.hamming, o.max_pairs)

    return run_cli(a, "images", compute)


if __name__ == "__main__":
    raise SystemExit(main())
