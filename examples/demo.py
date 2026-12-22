"""End-to-end, offline walkthrough. The generated paper explicitly declares its simulated data."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from generate import generate


def demo(out, skill):
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a fresh output directory")
    materials = out / "materials"
    generate(materials)
    exe = skill.resolve() / "scripts/extract_pdf.py"

    def run(label, extra):
        path = out / label
        subprocess.run(
            [
                sys.executable,
                str(exe),
                str(materials / "paper.pdf"),
                str(materials / "baseline.pdf"),
                "--audit",
                "--offline",
                "--render",
                "--out-dir",
                str(path),
                *extra,
            ],
            check=True,
            timeout=180,
            cwd=out,
        )
        return path

    first = run("screen", [])
    index = json.loads((first / "extracted/index.json").read_text())
    curves = json.loads((first / "extracted/curves.json").read_text())["series"]
    # These annotations describe the source conventions. All numbers come from the audit.
    review = {
        "table_context": {},
        "series_context": {},
        "groups": [],
        "claims": [],
        "document_context": {},
        "summary": "Synthetic pre-submission audit. Check the five-task mean and the reported mean trajectory. Compare the baseline against its earlier table before accepting any ranking claim. The note discloses simulation, so reproducible noise is expected.",
    }
    for table in index["tables"]:
        metrics = [c["name"] for c in table["columns"] if c["name"] != "Mean"]
        context = {
            "reviewed": True,
            "conditions": {"split": "test", "unit": "percentage points"},
            "columns": {k: {"direction": "max"} for k in metrics},
        }
        context["columns"]["Mean"] = {
            "aggregate": {"kind": "mean", "columns": metrics},
            "direction": "max",
        }
        review["table_context"][table["id"]] = context
        if table["role"] == "primary":
            review["claims"].append(
                {
                    "kind": "all_best",
                    "table": table["id"],
                    "row": "Proposed",
                    "ref": "Synthetic note, physical page 1, below Table 1",
                }
            )
    for s in curves:
        review["series_context"][s["id"]] = {"purpose": "simulation"}
    means = [v["id"] for v in curves if v.get("label") == "Mean"]
    trials = [v["id"] for v in curves if v.get("label") == "Individual trial"]
    if len(means) == 1 and len(trials) >= 2:
        review["groups"].append(
            {
                "kind": "mean",
                "target": means[0],
                "members": trials,
                "ref": "Synthetic note p.2 Figure 1 and p.1 paragraph 2",
                "confirmed": True,
            }
        )
    # Both notes were generated from the same documented template by construction.
    for d in index["documents"]:
        text = d["pages"][0]["text"]
        where = text.find("Each trajectory")
        if where >= 0:
            review["document_context"][d["id"]] = {
                "exclude": {
                    "1": [
                        {"start": where, "end": len(text), "reason": "Shared fixture template"},
                        {
                            "start": text.index("Synthetic research note"),
                            "end": text.index("Baseline"),
                            "reason": "Shared synthetic note and common table header from generate.py",
                        },
                    ]
                }
            }
    context_file = materials / "review-input.json"
    context_file.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    p = run("reviewed", ["--review", str(context_file)])
    print(p / "report.md")
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill", type=Path, default=Path(__file__).resolve().parents[1] / "paper-detective"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.out_dir.resolve() / ".mplcache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(args.out_dir.resolve() / ".mplcache"))
    demo(args.out_dir, args.skill)
