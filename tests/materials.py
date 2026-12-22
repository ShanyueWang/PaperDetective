"""Test fixtures for the PDF pipeline and CLI contracts. No detector imports."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pymupdf
from reportlab.pdfgen.canvas import Canvas


def page_text(c, wording, rows, footer):
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, 736, "Training dynamics  /  " + wording)
    c.setFont("Helvetica", 10)
    c.drawString(50, 710, "Synthetic research note. All values are generated locally for testing.")
    c.drawString(50, 658, "Table 1: Evaluation summaries across five equally weighted tasks.")
    for j in range(len(rows) + 1):
        c.line(50, 638 - 24 * j, 554, 638 - 24 * j)
    for j in range(8):
        c.line(50 + 72 * j, 638, 50 + 72 * j, 638 - 24 * len(rows))
    for j, row in enumerate(rows):
        for i, v in enumerate(row):
            c.setFont("Helvetica-Bold" if j == 0 else "Helvetica", 10)
            c.drawCentredString(86 + i * 72, 622 - 24 * j, str(v))
    c.setFont("Helvetica", 11)
    c.drawString(50, 490, footer)
    c.drawString(
        50, 468, "Each trajectory corresponds to a separate trial. Thin lines denote individual runs."
    )
    c.drawString(50, 446, "The thick line is the arithmetic mean at every recorded step.")
    c.drawString(
        50, 416, "The control run uses identical observations, hyperparameters and stopping criteria."
    )
    c.drawString(
        50, 394, "Stepwise measurements are recorded before selecting a single final checkpoint."
    )
    c.drawString(
        50, 372, "These numerical values are simulated and do not represent measured performance."
    )
    c.showPage()


def make_plots(out):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mplcache"))
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    with rc_context({"path.simplify": False, "pdf.compression": 6, "font.size": 10}):
        with PdfPages(out / "chart.pdf", metadata={"CreationDate": None}) as pdf:
            fig = Figure(figsize=(8.5, 11))
            ax = fig.add_axes([0.15, 0.41, 0.73, 0.4])
            x = np.arange(101)
            r = np.random.RandomState(42)
            runs = np.array([0.32 + 0.002 * x + r.normal(0, 0.035, len(x)) for _ in range(3)])
            mean = runs.mean(axis=0)
            mean[47] += 0.032
            for i, y in enumerate(runs):
                ax.plot(
                    x,
                    y,
                    color="#196384",
                    lw=0.75,
                    alpha=0.55,
                    label="Individual trial" if i == 0 else None,
                )
            ax.plot(x, mean, color="#196384", lw=2.4, label="Mean")
            ax.set(xlim=(0, 100), ylim=(0.1, 0.8), xlabel="Step", ylabel="Accuracy")
            ax.legend(loc="upper left")
            fig.text(
                0.12,
                0.34,
                "Figure 1: Synthetic training curves. Thick line shows the arithmetic mean of all three trials.",
            )
            fig.text(0.12, 0.32, "All trajectories are simulated for this example.")
            pdf.savefig(fig)
    with (out / "measurements.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "trial-A", "trial-B", "trial-C", "reported"])
        writer.writerows(zip(x, *runs, mean))
    return runs


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / f).exists()
        for f in (
            "paper.pdf",
            "baseline.pdf",
            "chart.pdf",
            "measurements.csv",
            "review-input.json",
            "note.pdf",
            "log.jsonl",
        )
    ):
        raise FileExistsError("Test fixture destination is not empty")
    rows = [
        ["Method", "A", "B", "C", "D", "E", "Mean"],
        ["Baseline", "71.3", "23.4", "30.1", "83.6", "22.0", "46.1"],
        ["Proposed", "78.0", "25.0", "36.0", "84.5", "23.0", "55.1"],
    ]
    c = Canvas(str(out / "note.pdf"), pagesize=(612, 792), invariant=1)
    page_text(
        c,
        "Proposed method",
        rows,
        "The proposed method leads on all five tasks, with a mean score of 55.1.",
    )
    c.save()
    prev = [
        rows[0],
        ["Baseline", "71.3", "23.4", "30.1", "85.6", "22.0", "46.5"],
        ["Control", "68.0", "17.0", "24.0", "77.5", "21.0", "41.5"],
    ]
    c = Canvas(str(out / "baseline.pdf"), pagesize=(612, 792), invariant=1)
    page_text(c, "Reference results", prev, "We report test-set accuracy as a percentage for each task.")
    c.save()
    make_plots(out)
    with pymupdf.open(out / "note.pdf") as doc, pymupdf.open(out / "chart.pdf") as plot:
        doc.insert_pdf(plot)
        doc.save(out / "paper.pdf", garbage=4, deflate=True, no_new_id=True)
    logs = [
        {
            "run_id": f"r{i}",
            "seed": i,
            "method": "Proposed",
            "score": v,
            "status": "ok" if v else "failed",
        }
        for i, v in enumerate([84, 85, 0])
    ]
    (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs), encoding="utf8")


def reviewed_fixture(out, skill):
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
                            "reason": "Shared synthetic note and common table header in the test fixture",
                        },
                    ]
                }
            }
    context_file = materials / "review-input.json"
    context_file.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    p = run("reviewed", ["--review", str(context_file)])
    return p
