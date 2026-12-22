"""Contracts across numerical engines, reviewer decisions and installation layout."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import _records
import _report
import check_curves
import check_similarity
import check_tables
import extract_pdf
import numpy as np
import yaml
from _core import CANDIDATE, CLEAR, RULES, STATES, UNKNOWN, VERIFIED, ZH, bundle, observe, result

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "paper-detective"
SCRIPTS = SKILL / "scripts"


def test_rule_map_and_skill_structure():
    md = (ROOT / "docs/rules.md").read_text()
    rows = [line for line in md.splitlines() if re.match(r"\| [TFCED]\d+ \|", line)]
    assert len(set(RULES)) == 33 and tuple(line.split("|")[1].strip() for line in rows) == RULES
    assert len(STATES) == len(set(ZH.values())) == 4
    assert set(_report.REASONS) == set(_report.ZH_REASONS) == set(RULES)
    assert len({k[0] for k in RULES}) == 5
    functions = {
        fn.name
        for test in (ROOT / "tests").glob("test_*.py")
        for fn in ast.parse(test.read_text()).body
        if isinstance(fn, ast.FunctionDef)
    }
    for row in rows:
        cells = row.strip("|").split("|")
        assert len(cells) == 6 and all(s.strip() for s in cells)
        names = re.findall(r"\btest_\w+", cells[-1])
        assert names and set(names) <= functions
        assert cells[0].strip() in "\n".join(p.read_text() for p in (SKILL / "references").glob("*.md"))
    meta = yaml.safe_load((SKILL / "SKILL.md").read_text().split("---")[1])
    assert meta["name"] == SKILL.name and meta["description"]
    interface = yaml.safe_load((SKILL / "agents/openai.yaml").read_text())["interface"]
    assert interface["display_name"] == "PaperDetective · 论文实验审计"
    assert "$paper-detective" in interface["default_prompt"]
    assert len(list((SKILL / "references").glob("*.md"))) == 6
    assert len([p for p in SCRIPTS.glob("*.py") if not p.name.startswith("_")]) == 7
    for source in SKILL.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+\.md)\)", source.read_text()):
            assert (source.parent / link).is_file()


def test_grid_decorated_and_condition_controls():
    p = dict(N=89, G=1, binary=True, equal_weight=True, aggregation="flat", unit="fraction")
    assert check_tables.reachability("75.28％†", p)["integers"] == [67]
    assert check_tables.reachability("0.7528 +/- 0.010", p)["integers"] == [67]
    tables = [
        dict(
            id=str(j),
            conditions={"split": split},
            rows=[dict(name=f"method{j}", cells=["1.1", "3.2", "4.3", "7.8"])],
            columns=list("ABCD"),
        )
        for j, split in enumerate(("train", "test"))
    ]
    data = check_tables.check({"tables": tables})
    assert not data["observations"] and not data["screen"]["eligible_pairs"]
    assert not data["screen"]["same_document_pairs"]


def test_observed_counts_and_lower_direction(tmp_path):
    p = tmp_path / "logs.jsonl"
    rows = [
        dict(
            run_id=str(i),
            method="M",
            score=v,
            seed=i,
            rollouts=3,
            repetitions=2,
            samples=100,
            unit="fraction",
        )
        for i, v in enumerate([0.20, 0.19])
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    obj = bundle()
    _records.ingest(p, {"source": p.name}, obj)
    obj["experiments"] = [
        dict(
            method="M",
            counts={"rollouts": 6, "repetitions": 2, "samples": 200},
            reported="19.00%",
            unit="fraction",
            aggregation="mean",
            direction="min",
        )
    ]
    a = _records.check(obj)["observations"]
    assert [v["status"] for v in a if "E3" in v["rule_ids"]] == [CLEAR, CANDIDATE, CLEAR]
    assert [v["status"] for v in a if "D5" in v["rule_ids"]] == [CANDIDATE]
    assert next(o for o in a if "D3" in o["rule_ids"])["evidence"]["target"] == 19.5
    obj["runs"][0]["samples"] = "?"
    a = _records.check(obj)["observations"]
    assert next(o for o in a if o["evidence"].get("unit") == "samples")["status"] == UNKNOWN


def test_same_work_and_support_are_not_independent(tmp_path):
    paragraphs = " ".join(f"word{i}" for i in range(30))
    data = bundle()
    data["documents"] = [
        {"id": d, "work_id": "work", "pages": [{"text": paragraphs, "page": 1}]}
        for d in ["preprint", "revision"]
    ]
    data["documents"].append(
        {"id": "readme", "role": "support", "pages": [{"page": 1, "text": paragraphs}]}
    )
    y = np.random.default_rng(98550).normal(size=42)
    data["series"] = [{"id": k, "doc_id": k, "y": y} for k in ["preprint", "revision", "log"]]
    data["sources"] = [{"id": "log", "role": "support"}]
    extract_pdf.apply_work_ids(data)
    assert _report.mark_scope("C2", data, {})
    assert not check_similarity.check(data)["observations"]
    seen = check_curves.check(data, tmp_path, plot=False)["observations"]
    assert seen and all("C2" not in row["rule_ids"] for row in seen)
    assert all(o["status"] == CLEAR for o in seen if "log" not in o["source_refs"])


def test_unsafe_review_cannot_drop_other_rules(tmp_path):
    res = result("curves")
    ev = observe(res, ["F3", "C2"], ["P p.3", "Q p.4"], CANDIDATE, "Aligned varying traces")
    d = dict(
        status=CLEAR,
        rule_ids=["F3"],
        evidence_ids=[ev["evidence_id"]],
        source_refs=ev["source_refs"],
        location="P p.3 and Q p.4",
        description="Same trace",
        method="Pointwise comparison",
        alternatives="Shared source declared",
        evidence="Both cite the same figure",
        impact="No independent evidence claimed",
    )
    review = {"decisions": [d]}
    checked, resolved = _report.reviewed(tmp_path, review, {"curves": res})
    assert checked["issues"] and not resolved
    d.update(rule_ids=["F3", "C2"])
    checked, resolved = _report.reviewed(tmp_path, review, {"curves": res})
    assert resolved == {ev["evidence_id"]}
    d.update(status=VERIFIED)
    assert not _report.reviewed(tmp_path, review, {"curves": res})[1]


def test_conditional_uncalibrated_and_too_few_objects(tmp_path):
    data = {
        "series": [
            {"space": "pdf", "id": k, "y": np.arange(10) + j} for j, k in enumerate(["r1", "r2", "mean"])
        ],
        "groups": [
            dict(kind="mean", members=["r1", "r2"], target="mean", confirmed=True, ref="Figure 8")
        ],
    }
    o = check_curves.check(data, tmp_path, plot=False)["observations"][0]
    assert o["status"] != VERIFIED
    tiny = [{"kind": "scatter", "id": k, "x": [1, 2], "y": [2, 3]} for k in ("p", "q")]
    assert not check_curves.check({"series": tiny}, tmp_path, plot=False)["screen"]["scatter_pairs"]


def test_seven_cli_outputs_from_clean_dir(tmp_path):
    from materials import generate

    materials = tmp_path / "materials"
    generate(materials)
    cwd = tmp_path / "clean directory"
    cwd.mkdir()
    probe = tmp_path / "test.png"
    from PIL import Image

    Image.new("RGB", (20, 20), "red").save(probe)
    duplicate = tmp_path / "duplicate.png"
    duplicate.write_bytes(probe.read_bytes())
    paths = {}

    def run(module, inputs, output):
        dst = tmp_path / module
        command = [
            sys.executable,
            str(SCRIPTS / (module + ".py")),
            *map(str, inputs),
            "--out-dir",
            str(dst),
        ]
        response = subprocess.run(command, capture_output=True, text=True, cwd=cwd, timeout=120)
        assert response.returncode == 0, (module, response.stderr)
        path = dst / (output + ".json")
        payload = json.loads(path.read_text())
        assert payload["execution"] == "ok" and payload["objects"] > 0
        paths[output] = path
        return payload

    run("extract_pdf", [materials / "paper.pdf", materials / "baseline.pdf", "--offline"], "index")
    run("extract_curves", [paths["index"]], "curves")
    assert run("check_tables", [paths["index"]], "tables")["observations"]
    assert run("check_curves", [paths["curves"]], "curve_checks")["observations"]
    assert run("check_rng", [paths["curves"]], "rng")["attempts"] > 0
    assert run("check_images", [paths["index"], probe, duplicate], "images")["observations"][0][
        "evidence"
    ]["bytes_equal"]
    assert run("check_similarity", [paths["index"]], "similarity")["pairs"]
    assert len(paths) == 7 and not list(cwd.iterdir())


def test_position_layers_and_distinct_panels():
    import check_images

    a = dict(
        doc_id="D",
        page=1,
        level="pdf_stream",
        boxes=[[20, 20, 120, 120]],
        id="first",
        ref="D p.1 object 3",
        kind="image",
        byte_sha256="same",
    )
    b = dict(a, id="second", ref="D p.1 object 4", boxes=[[20.1, 20, 119.9, 120]])
    r = check_images.check({"media": [a, b]})
    assert r["observations"][0]["status"] == UNKNOWN and r["unresolved_pairs"] == 1
    b["boxes"] = [[180, 20, 280, 120]]
    assert check_images.check({"media": [a, b]})["observations"][0]["status"] == CANDIDATE
    unknown = dict(a, level=None)
    assert check_images.compare(unknown, unknown, 7)["bytes_equal"] is None


def test_split_ids_across_file_formats(tmp_path):
    files = [tmp_path / "train.csv", tmp_path / "test.json"]
    files[0].write_text("sample_id,dataset,split\nprivate-123,benchmark,train\n")
    files[1].write_text(
        json.dumps({"splits": [{"dataset": "benchmark", "ids": ["private-123"], "split": "test"}]})
    )
    opts = extract_pdf.arguments().parse_args([*map(str, files), "--out-dir", str(tmp_path)])
    data = extract_pdf.extract(opts, tmp_path)
    assert "private-123" not in json.dumps(data["splits"])
    assert _records.check(data)["observations"][0]["evidence"]["intersection_count"] == 1


def test_no_numerical_clearance_from_prose(tmp_path):
    d = dict(
        status=CLEAR,
        rule_ids=["F1"],
        source_refs=["Paper p.1 Figure 1"],
        location="Figure 1",
        description="No issue",
        method="Visual inspection",
        evidence="Looks smooth",
        alternatives="Possibly measured",
        impact="No impact",
    )
    res, ids = _report.reviewed(tmp_path, {"decisions": [d]}, {})
    assert res["issues"] and not ids and not res["observations"]
