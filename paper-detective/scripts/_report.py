"""Reproducible local runs. Script evidence and reviewed interpretations remain distinct."""

from __future__ import annotations

import collections
import copy
import html
import json
import os
import re
import shlex
import sys
from pathlib import Path

import numpy as np
from _core import (
    CANDIDATE,
    CLEAR,
    RULES,
    STATES,
    UNKNOWN,
    VERIFIED,
    ZH,
    clean,
    file_hash,
    issue,
    merge,
    now,
    observe,
    read_json,
    result,
    uid,
    versions,
    write_json,
)

STAGE_PATHS = {
    "tables": "evidence/tables.json",
    "curves": "evidence/curve_checks.json",
    "rng": "evidence/rng.json",
    "images": "evidence/images.json",
    "similarity": "evidence/similarity.json",
    "records": "evidence/records.json",
    "review": "evidence/review.json",
}
REASONS = {
    "T1": "No identified aggregate or direction-confirmed highlights.",
    "T2": "No comparable distinct rows within a document.",
    "T3": "No informative aligned row pairs.",
    "T4": "Insufficient distinct values or held-out columns.",
    "T5": "Need direction, multiple baselines and enough metrics.",
    "T6": "Original baseline, aligned columns or rerun context missing.",
    "T7": "No aligned repeated claim or experimental condition.",
    "F1": "No ordered, sufficiently long observations.",
    "F2": "No series suitable for held-out trend testing.",
    "F3": "No comparable traces with sufficient informative points.",
    "F4": "Insufficient aligned residuals.",
    "F5": "Mean interpretation or individual trials unavailable.",
    "F6": "Need runs, sample count, both limits and interval definition.",
    "F7": "No eligible paired scatter coordinates.",
    "F8": "No pair of compatible original media or pixels.",
    "F9": "No claim linked to a calibrated trace or point count.",
    "C1": "Attribution requires cross-document results and source review.",
    "C2": "Cross-document figure or media alignment unavailable.",
    "C3": "Method definitions and result provenance not aligned.",
    "C4": "No linked ablation rows and attribution evidence.",
    "C5": "Insufficient eligible text in separate documents.",
    "C6": "Submission dates, versions, both citation directions or overlap evidence missing.",
    "E1": "No confirmed binary, equally weighted fixed trial protocol and printed score.",
    "E2": "Versioned official denominator or aligned subset missing.",
    "E3": "No reported run counts aligned to logs.",
    "E4": "No claim linked to supporting results.",
    "E5": "No comparable split IDs or selection evidence.",
    "E6": "No comparable condition records.",
    "D1": "No traced random-to-output path or verified execution.",
    "D2": "No comparable literals with provenance.",
    "D3": "No aggregate linked to complete run records.",
    "D4": "Processing choices or effects not established.",
    "D5": "Run inventory or reported selection unavailable.",
}
ZH_REASONS = dict(
    zip(
        RULES,
        (
            "没有识别出可复算的汇总项或指标方向明确的最优值标注。",
            "同一文档内没有足够信息比较不同名称的行。",
            "缺少有足够变化且可对齐的行对。",
            "不同取值或留出列不足。",
            "需要指标方向、对照方法和足够的可比列。",
            "缺少可对齐的原论文行、列或重跑说明。",
            "缺少同一条件下的重复结果或可定位的声明。",
            "没有足够长且顺序明确的观测序列。",
            "没有可留出验证的序列。",
            "缺少足够长且有变化的可比曲线。",
            "缺少足够的对齐残差。",
            "缺少均值定义或逐次轨迹。",
            "需要逐次数据、样本量、区间定义与上下界。",
            "没有可配对的散点集。",
            "没有两份层级可比的原始媒体或可解码图像。",
            "没有可对应到标定轨迹或点数的原文声明。",
            "需对照另一篇论文的结果与归属说明。",
            "缺少可对齐的跨文档图形或媒体。",
            "未对齐方法定义和结果来源。",
            "缺少对应的消融行与归因依据。",
            "不同论文中过滤后可比较的文本不足。",
            "缺少版本、时间、双向互引核查或实质重合证据。",
            "需要确认二元、等权、定次的汇总协议及原始打印值。",
            "缺少有版本记录的官方分母或对应子集。",
            "缺少能与运行记录对齐的报告次数。",
            "未找到与支撑结果对齐的可检验声明。",
            "缺少可比较的样本 ID 或选择记录。",
            "没有可比的实验设置记录。",
            "未追踪到随机数输出路径，或缺少执行证据。",
            "手工值或可比较的运行记录不足。",
            "缺少与完整运行记录对齐的汇总口径。",
            "处理步骤或前后变化尚未确认。",
            "缺少可见运行清单或报告子集。",
        ),
        strict=True,
    )
)
ZH_SCOPES = {
    "Outside the requested figure scope.": "超出指定图形的核查范围。",
    "No independent comparison paper supplied or retrieved.": "没有提供或取得独立对照论文。",
    "No supporting code, logs or equivalent source material.": "缺少代码、日志或等效原始材料。",
}
FIELDS = ("location", "description", "method", "evidence", "alternatives", "impact")
EN = (
    "Location",
    "Observation",
    "Method",
    "Verification evidence",
    "Plausible explanations",
    "Impact on conclusions",
)
CN = ("异常位置", "异常描述", "检测方法", "验证证据", "可能的合理解释", "对论文结论的影响")
METHODS = {
    "T1": "Propagate the printed half-unit intervals through the stated statistic.",
    "T2": "Align comparable non-missing columns and compare printed values.",
    "T3": "Intersect per-column intervals for the offset y − x.",
    "T4": "Fit y = ax + b on the prefix and evaluate the suffix.",
    "T5": "Exclude the target and recompute the direction-aware best in each column.",
    "T6": "Restore source cells and recompute winners, including ties.",
    "T7": "Compare a condition-matched statement with its referenced cell or ranking.",
    "E1": "Intersect the printed interval with 100k/(NG) for integer k.",
    "F1": "Fit a bounded RNG family on the prefix. Test once on the final quarter.",
    "F2": "Compare trend-only and trend-plus-noise errors on unseen points.",
    "F3": "Fit axis transforms on varying segments and check every aligned point.",
    "F4": "Compare second differences over a bounded lag range.",
    "F5": "Average repeated runs at common observed x, propagating extraction error.",
    "F6": "Recompute the declared bounds at common x using the stated sample count.",
    "F7": "Pair transformed coordinates without reusing a target.",
    "F8": "Compare SHA-256 within levels, then decoded pixels and image features separately.",
    "C5": "Map shared token spans and TF-IDF vectors back to both pages.",
}


ZH_METHODS = {
    "T1": "按打印末位半个单位构造区间，按所列统计口径传播误差。",
    "T2": "对齐同单位、非缺失的列，逐格比较打印值。",
    "T3": "计算各列 y − x 的舍入区间，检查是否有共同非零偏移。",
    "T4": "在前段列拟合 y = ax + b，用剩余列独立核验。",
    "T5": "排除当前行，按每列方向重算其余方法的最优值及差距。",
    "T6": "逐项和整体恢复原论文数值，重算冠军和并列关系。",
    "T7": "按实验条件对齐原话、结果行和排名。",
    "F1": "在前 75% 的观测内搜索生成器、分布、种子及偏移，用尾段验证。",
    "F2": "在同一留出段比较纯趋势、趋势加噪声与错误种子的误差。",
    "F3": "拟合坐标变换，逐点核对有变化的重合区间。",
    "F4": "用二阶差分去除局部线性趋势，在限定时滞内比较残差。",
    "F5": "只取共同横坐标，复算各次运行的均值并传播提取误差。",
    "F6": "按已声明的样本数、统计定义和共同横坐标复算上下界。",
    "F7": "在坐标变换后逐点配对，每个目标点至多匹配一次。",
    "F8": "对同层级的字节比较 SHA-256，另行比较解码像素和感知特征。",
    "C5": "计算连续重合词段和 TF-IDF 余弦相似度，映射到双方原页。",
    "E1": "将打印值的舍入区间与整数 k 对应的 100k/(NG) 比较。",
}
ZH_OBSERVATIONS = {
    "T1": "按所列统计口径或排名规则复算，结果与表格标注有差异。",
    "T2": "不同名称的行在有效列上的打印值相同。",
    "T3": "所有可比列的舍入区间允许同一非零偏移。",
    "T4": "前段拟合出的仿射关系在留出列也成立。",
    "T5": "该行相对逐列最优对照的优势近似固定。",
    "T6": "对照行多数数值相同，个别列超出了舍入范围。",
    "T7": "重复结果或正文声明与对齐后的数值不一致。",
    "F1": "随机序列假设在留出段的误差低于对照。生成来源仍需核实。",
    "F2": "趋势和噪声拟合在留出段上优于纯趋势对照。",
    "F3": "两条有起伏的轨迹在坐标变换后对齐。",
    "F4": "两条曲线的局部波动有很强的相关性。",
    "F5": "按指定分组，目标线与逐次均值的偏差超出提取误差。",
    "F6": "按指定定义复算的区间与图中边界不符。",
    "F7": "散点坐标经变换后出现成对匹配。",
    "F8": "媒体比对命中。字节、像素和感知特征按层级分别列出。",
    "F9": "图形统计量与所对齐的声明不一致。",
    "C1": "跨文档出现一致结果行，需核实双方的来源说明。",
    "C5": "连续词段或 TF-IDF 相似度达到筛选条件。",
    "C6": "存在重合证据，需结合公开时间、匿名审稿和双向引用复核。",
    "E1": "在给定题量、重复次数和计分前提下，没有整数成功次数能得到该打印值。",
    "E2": "报告题量与对齐的官方清单不一致。",
    "E3": "声明次数与日志计数不一致。",
    "E5": "存在样本交集或测试反馈选型线索。",
    "E6": "比较方法的实验设置存在差异。",
    "D1": "发现从随机数到作图输出的静态路径。仍需核实运行时分支。",
    "D3": "原始记录复算结果与报告数值或曲线不符。",
    "D4": "报告子集与可见运行清单有差异。",
    "D5": "需核查运行筛选及披露情况。",
}


def stage(out, name, fn):
    try:
        res = fn()
        write_json(out / STAGE_PATHS[name], res)
    except (
        AttributeError,
        ValueError,
        OSError,
        ImportError,
        KeyError,
        TypeError,
        RuntimeError,
        IndexError,
        ArithmeticError,
    ) as exc:
        res = result(name, execution="parse_error", objects=0)
        issue(res, exc, name, "parse_error")
        if not (out / STAGE_PATHS[name]).exists():
            write_json(out / STAGE_PATHS[name], res)
    return res


def context(data, review):
    from extract_pdf import apply_work_ids

    for key in (
        "claims",
        "experiments",
        "protocols",
        "calculations",
        "groups",
        "citations",
        "searches",
        "regions",
    ):
        if key in review:
            merge(data, {key: review[key]})
    targets = {t["id"]: t for t in data["tables"]}
    for tid, spec in review.get("table_context", {}).items():
        table = targets[tid]
        for k in ("conditions", "work_id", "bold_means_best", "role", "reviewed"):
            if k in spec:
                table[k] = spec[k]
        for i, raw in enumerate(table["columns"]):
            col = {"name": raw} if isinstance(raw, str) else raw
            update = spec.get("columns", {}).get(col["name"], {})
            col.update({k: update[k] for k in ("direction", "key", "aggregate", "unit") if k in update})
            table["columns"][i] = col
        for row in table["rows"]:
            values = spec.get("rows", {}).get(row["name"], {})
            row.update(
                {
                    k: values[k]
                    for k in (
                        "method",
                        "role",
                        "ablation",
                        "conditions",
                        "rerun",
                        "erratum",
                        "source",
                        "summary",
                    )
                    if k in values
                }
            )
    for doc in data["documents"]:
        spec = review.get("document_context", {}).get(doc["id"], {})
        if spec.get("work_id"):
            doc["work_id"] = spec["work_id"]
        for p in doc["pages"]:
            if str(p["page"]) in spec.get("exclude", {}):
                p["exclude"] = spec["exclude"][str(p["page"])]
    apply_work_ids(data)
    missing = set(review.get("document_context", {})) - {d["id"] for d in data["documents"]}
    for k in ("media", "artifacts"):
        missing.update(set(review.get(k + "_context", {})) - {i["id"] for i in data[k]})
        for item in data[k]:
            spec = review.get(k + "_context", {}).get(item["id"], {})
            item.update(
                {key: spec[key] for key in ("work_id", "source", "label", "purpose") if key in spec}
            )
    if missing:
        raise ValueError(f"Unknown review targets {sorted(missing)}")


def apply_series(series, review):
    index = {s["id"]: s for s in series}
    for key, values in review.get("series_context", {}).items():
        item = index[key]
        item.update(
            {
                k: values[k]
                for k in (
                    "label",
                    "purpose",
                    "unit",
                    "work_id",
                    "split",
                    "dataset",
                    "version",
                    "metric",
                    "source",
                    "checkpoint",
                    "paired_source",
                    "smoothing",
                )
                if k in values
            }
        )


def file_refs(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (
                key == "plot"
                and isinstance(value, str)
                and re.fullmatch(r"visualizations/plot-[a-f0-9]+\.png", value)
            ):
                yield value
            else:
                yield from file_refs(value)
    elif isinstance(obj, list):
        for v in obj:
            yield from file_refs(v)


def reviewed(out, review, stages):
    res = result("review", objects=0, searches=review.get("searches", []))
    prior = {o["evidence_id"]: (name, o) for name, r in stages.items() for o in r["observations"]}
    resolved = set()
    for d in review.get("decisions", []):
        try:
            if (
                d["status"] not in STATES
                or not d["rule_ids"]
                or not d["source_refs"]
                or not all(isinstance(d.get(k), str) and d[k].strip() for k in FIELDS)
            ):
                raise ValueError(
                    "A reviewed finding needs six substantive fields, rules, status and source references"
                )
            links = d.get("evidence_ids", [])
            if (
                not isinstance(links, list)
                or len(links) != len(set(links))
                or not set(links) <= set(prior)
                or resolved.intersection(links)
            ):
                raise ValueError("Unknown or already adjudicated evidence ID")
            if any(not set(d["rule_ids"]).intersection(prior[k][1]["rule_ids"]) for k in links):
                raise ValueError("An unrelated decision cannot dismiss evidence from another rule")
            if any(not set(prior[k][1]["rule_ids"]) <= set(d["rule_ids"]) for k in links):
                raise ValueError("Include all associated rule IDs when merging evidence")
            if d["status"] != UNKNOWN and any(
                (rule.startswith(("T", "F")) or rule in ("E1", "C5", "D3"))
                and not any(
                    rule in prior[key][1]["rule_ids"] and prior[key][1]["status"] != UNKNOWN
                    for key in links
                )
                for rule in d["rule_ids"]
                if isinstance(rule, str)
            ):
                raise ValueError("Numerical conclusions need executed evidence for each linked rule")
            if d["status"] == VERIFIED and (
                not links
                or not d.get("verified_preconditions")
                or d.get("error_bound") in (None, "")
                or not all(
                    any(
                        prior[k][1]["status"] in (CANDIDATE, VERIFIED)
                        and rule in prior[k][1]["rule_ids"]
                        for k in links
                    )
                    for rule in d["rule_ids"]
                )
            ):
                raise ValueError(
                    "Verification requires linked numeric evidence, confirmed premises and an error bound"
                )
            if (
                not isinstance(d["source_refs"], list)
                or not isinstance(d["rule_ids"], list)
                or not all(isinstance(ref, str) and ref.strip() for ref in d["source_refs"])
            ):
                raise ValueError("Use explicit source locations and a rule list")
            if not set(d["rule_ids"]) <= set(RULES):
                raise ValueError("Unrecognized rule ID")
            referenced = {STAGE_PATHS[prior[k][0]] for k in links}
            for k in links:
                referenced.update(file_refs(prior[k][1]["evidence"]))
            payload = {k: d[k] for k in FIELDS}
            payload.update(
                evidence_ids=links,
                links=sorted(referenced),
                error_bound=d.get("error_bound"),
                verified_preconditions=d.get("verified_preconditions"),
            )
            observe(
                res,
                d["rule_ids"],
                d["source_refs"],
                d["status"],
                d["description"],
                payload,
                reviewed=True,
            )
            resolved.update(links)
        except (KeyError, TypeError, ValueError) as exc:
            issue(res, exc, "decision", "parse_error")
    if res["issues"]:
        res["execution"] = "parse_error"
        res["observations"].clear()
        resolved.clear()
    res["objects"] = len(res["observations"])
    return res, resolved


def inventory(data, geometry):
    locs = {}
    for doc in data["documents"]:
        locs[doc["id"]] = f"{doc['id']} ({doc.get('version', 'unknown')})"
    for s in geometry["series"]:
        doc = s.get("doc_id", "")
        locs[s["id"]] = " ".join(
            str(v)
            for v in (
                locs.get(doc, doc),
                f"p.{s['page']}" if s.get("page") else s.get("ref"),
                s.get("figure"),
                s.get("subfigure"),
                s.get("label"),
                s["id"],
            )
            if v
        )
    return locs


def screen_counts(stages):
    ts = stages["tables"].get("screen", {})
    cs = stages["curves"].get("screen", {})
    return {
        "T2": ts.get("same_document_pairs", 0),
        "T3": ts.get("eligible_pairs", 0),
        "T4": ts.get("affine_pairs", 0),
        "T5": ts.get("eligible_frontiers", 0),
        "T6": ts.get("baseline_pairs", 0),
        "F3": cs.get("line_pairs", 0),
        "F4": cs.get("residual_pairs", 0),
        "F7": cs.get("scatter_pairs", 0),
        "F8": stages["images"].get("compared", 0) - stages["images"].get("unresolved_pairs", 0),
    }


def mark_scope(rule, data, scope):
    if (scope.get("figure") or scope.get("bbox")) and not (
        rule.startswith("F") or rule == "C2" or (rule in ("D3", "D4") and data.get("scoped_records"))
    ):
        return "Outside the requested figure scope."
    if rule.startswith("C"):
        works = {
            d.get("work_id", d["id"])
            for d in data["documents"]
            if d.get("role") != "support" or d.get("work_id")
        }
        for k in ("tables", "media", "series"):
            for item in data[k]:
                if item.get("paper_role") != "support" or item.get("work_id"):
                    work = item.get("work_id") or item.get("doc_id")
                    if isinstance(work, str):
                        works.add(work)
        if len(works) < 2:
            return "No independent comparison paper supplied or retrieved."
    if rule.startswith("D") and not (
        data["artifacts"] or data["runs"] or any(s.get("method") == "source" for s in data["series"])
    ):
        return "No supporting code, logs or equivalent source material."
    return ""


def coverage(data, stages, observations, scope):
    rules = {}
    counts = screen_counts(stages)
    original = {
        o["evidence_id"]: o
        for stage, res in stages.items()
        if stage != "review"
        for o in res["observations"]
    }
    for rid in RULES:
        rows = [(name, o) for name, o in observations if rid in o["rule_ids"]]
        blocked = mark_scope(rid, data, scope)
        if blocked:
            counts[rid] = 0
            rows = []
        known = [o for _, o in rows if o["status"] != UNKNOWN]
        unknown = [o for _, o in rows if o["status"] == UNKNOWN]

        def count_rows(items):
            return sum(
                max(
                    1,
                    sum(
                        rid in original[k]["rule_ids"]
                        for k in o["evidence"].get("evidence_ids", [])
                        if k in original
                    ),
                )
                if o.get("reviewed")
                else 1
                for o in items
            )

        pending_n = count_rows(unknown)
        withheld = sum(
            1
            for o in unknown
            for k in o["evidence"].get("evidence_ids", [])
            if o.get("reviewed")
            and k in original
            and original[k]["status"] != UNKNOWN
            and rid in original[k]["rule_ids"]
        )
        executed = max(count_rows(known), counts.get(rid, 0) - withheld)
        status = next(
            (s for s in STATES[:2] if any(o["status"] == s for o in known)),
            CLEAR if executed else UNKNOWN,
        )
        stage_name = {"T": "tables", "F": "curves", "C": "similarity", "E": "records", "D": "records"}[
            rid[0]
        ]
        stage_name = {
            "F1": "rng",
            "F2": "rng",
            "F8": "images",
            "E1": "tables",
            "E4": "tables",
            "C1": "tables",
            "C2": "curves",
            "C3": "tables",
            "C4": "tables",
            "C6": "records",
        }.get(rid, stage_name)
        reason = (
            (blocked or REASONS[rid])
            if not executed
            else "Only the listed objects and configured numerical screen were checked."
        )
        pending = [{"refs": o["source_refs"], "reason": o["summary"]} for o in unknown]
        if unknown and not executed:
            reason = unknown[0]["summary"]
        issues = stages[stage_name].get("issues", [])
        if issues:
            reason += f" See {stage_name} limitations ({len(issues)})."
        paths = sorted(
            {STAGE_PATHS[n] for n, _ in rows}
            | {p for _, o in rows if o.get("reviewed") for p in o["evidence"]["links"]}
            | ({STAGE_PATHS[stage_name]} if executed or issues else set())
        )
        rules[rid] = {
            "applicability": "out_of_scope"
            if blocked.startswith("Outside")
            else "unavailable"
            if blocked and not executed
            else "applicable"
            if executed
            else "undetermined",
            "executed": bool(executed),
            "objects": executed + pending_n,
            "checked": executed,
            "status": status,
            "reason": reason,
            "uncovered": pending,
            "evidence_paths": paths,
            "assessments": [
                {"evidence_id": o["evidence_id"], "source_refs": o["source_refs"], "status": o["status"]}
                for _, o in rows
            ],
        }
    return {
        "rules": rules,
        "scope": scope,
        "limitations": {n: s["issues"] for n, s in stages.items() if s.get("issues")},
        "input_limitations": data["issues"],
        "count_basis": "Eligible comparisons or linked objects. A missing inventory is unknown, never a pass.",
    }


def fmt(x):
    if isinstance(x, (float, np.floating)):
        return f"{x:.8g}"
    return str(x)


def concise(ev, zh=False):
    if "comparisons" in ev:
        if zh:
            return "，".join(
                f"x={fmt(v['max_at'])}，图中 {fmt(v['observed'])}，复算 {fmt(v['recomputed'])}，最大绝对差 {fmt(v['max_abs'])}，误差界 {fmt(v['bound'])}"
                for v in ev["comparisons"]
            )
        return " | ".join(
            f"x={fmt(v['max_at'])}, observed {fmt(v['observed'])}, recomputed {fmt(v['recomputed'])}, max |Δ|={fmt(v['max_abs'])}, bound {fmt(v['bound'])}"
            for v in ev["comparisons"]
        )
    if "generator" in ev:
        model = ev["generator"]
        if zh:
            prefix = "只重建相对已观测参考线的差值。" if ev.get("conditional_on") else ""
            return (
                prefix
                + f"{model['engine']}({model['seed']})，{model['distribution']}，跳过 {model['skip']} 个数，{model['trend']}，{model['smoothing']}。留出 RMSE {fmt(ev['candidate']['holdout']['rmse'])}，最大绝对差 {fmt(ev['candidate']['holdout']['max_abs'])}，提取误差 {fmt(ev['error'])}。"
            )
        prefix = "Difference from the observed reference only. " if ev.get("conditional_on") else ""
        return (
            prefix
            + f"{model['engine']}({model['seed']}), {model['distribution']}, skip {model['skip']}, {model['trend']}, {model['smoothing']}. Holdout RMSE {fmt(ev['candidate']['holdout']['rmse'])}, maximum {fmt(ev['candidate']['holdout']['max_abs'])}, extraction error {fmt(ev['error'])}."
        )
    if "changes" in ev:
        if zh:
            return "，".join(
                f"{k} 原值 {r['original']}，现值 {r['current']}，恢复后第一名 {r['restored']['winners'] if r['restored'] else '方向未知'}"
                for k, r in ev["changes"].items()
            )
        return " | ".join(
            f"{k} {r['original']} → {r['current']}, winners after restoration {r['restored']['winners'] if r['restored'] else 'direction unknown'}"
            for k, r in ev["changes"].items()
        )
    keys = (
        "reported",
        "recomputed",
        "absolute_error",
        "bound",
        "current",
        "original",
        "differences",
        "scale",
        "offset",
        "interval",
        "n",
        "holdout_rmse",
        "points",
        "matched",
        "max_distance",
        "after",
        "correlation",
        "lag",
        "pairs",
        "matches",
        "cosine",
        "coverage",
        "column",
        "printed",
        "neighbors",
        "target",
        "omitted_n",
        "full",
        "selected",
    )
    cn = dict(
        reported="报告值",
        recomputed="复算值",
        absolute_error="绝对差",
        bound="误差界",
        offset="偏移",
        scale="系数",
        points="点数",
        holdout_rmse="留出 RMSE",
        coverage="覆盖率",
        cosine="余弦相似度",
        neighbors="相邻可达值",
        printed="打印值",
        matches="匹配层级",
    )
    vals = [f"{cn.get(k, k) if zh else k}={fmt(clean(ev[k]))}" for k in keys if k in ev]
    return ", ".join(vals)[:600] if vals else json.dumps(clean(ev), ensure_ascii=False)[:450]


def alternatives(rule, zh=False):
    if zh:
        if rule in ("F1", "F2", "F4", "F7"):
            return "核查模拟、重采样、配对试验、共享种子及提取误差。单凭匹配不能确定来源。"
        return {
            "T": "检查表头、舍入、权重、引用来源、重跑及评测协议。",
            "F": "核查图例、采样网格、平滑方式、误差定义和归一化。",
            "C": "核查共同来源、引文、通用说明、既有版本和发表时间。",
        }.get(rule[0], "核实计分口径、数据来源、披露、筛选规则和日志完整性。")
    if rule[0] == "T":
        return "Check header alignment, rounding, weighting, cited baselines, reruns and protocol changes against the page."
    if rule in ("F1", "F2", "F4", "F7"):
        return "Check simulation, resampling, paired trials, shared seeds, preprocessing and extraction error. A match alone does not establish origin."
    if rule[0] == "F":
        return "Check the legend, alignment, smoothing, shared sources, uncertainty definition and normalization."
    if rule[0] == "C":
        return "Check shared references, quotations, standard descriptions, prior versions and publication timing."
    return "Confirm the applicable protocol, sources, disclosures, selection rules and completeness of the records."


def assemble(stages, data, geometry, review, decided, replay, zh=False):
    excluded = {rid for rid in RULES if mark_scope(rid, data, data["scope"])}
    observations = [
        (name, o)
        for name, res in stages.items()
        for o in res["observations"]
        if o["evidence_id"] not in decided and not excluded.issuperset(o["rule_ids"])
    ]
    locs = inventory(data, geometry)
    findings = []
    groups = {}
    for name, o in observations:
        if o["status"] not in (CANDIDATE, VERIFIED):
            continue
        ev = o["evidence"]
        key = (
            tuple(o["source_refs"]),
            o["status"],
            name,
            tuple(o["rule_ids"])
            if o.get("reviewed")
            else "shape"
            if o["rule_ids"][0] in ("F3", "F4")
            else o["evidence_id"],
        )
        if key in groups:
            prev = groups[key]
            prev["rule_ids"] = list(dict.fromkeys(prev["rule_ids"] + o["rule_ids"]))
            prev["evidence_ids"].append(o["evidence_id"])
            prev["evidence"] += " | " + concise(ev, zh)
            prev["evidence_paths"] = list(dict.fromkeys([*prev["evidence_paths"], *file_refs(ev)]))
            continue
        rid = o["rule_ids"][0]
        paths = [STAGE_PATHS[name], *file_refs(ev)]
        if o.get("reviewed"):
            paths.extend(ev["links"])
            fields = {k: ev[k] for k in FIELDS}
        else:
            fields = {
                "location": " · ".join(locs.get(k, k) for k in o["source_refs"]),
                "description": ZH_OBSERVATIONS.get(rid, o["summary"]) if zh else o["summary"],
                "method": ZH_METHODS.get(rid, "核对记录来源、条件、计算值和所对应的声明。")
                if zh
                else METHODS.get(
                    rid, "Inspect the recorded inputs, align conditions and compare the linked evidence."
                ),
                "evidence": concise(ev, zh),
                "alternatives": alternatives(rid, zh),
                "impact": "需结合对应声明和独立支撑证据判断影响。"
                if zh
                else "Review the affected claim and independent support before drawing conclusions.",
            }
            if rid in ("F5", "F6") and not ev.get("definition", {}).get("confirmed"):
                fields["description"] = (
                    ("图例含义尚未确认。" + fields["description"]) if zh else fields["description"]
                )
            if rid in ("D3", "D4") and "comparisons" in ev:
                transform = json.dumps(ev["transform"], ensure_ascii=False, sort_keys=True)
                aggregate = ev["aggregation"]
                fields["method"] = (
                    f"对齐原始观测步骤，按 {aggregate} 汇总并应用 {transform}，比较处理前后的逐点误差。不插值。"
                    if zh
                    else f"Align observed steps without interpolation. Apply {aggregate} and {transform}, then compare pointwise errors before and after processing."
                )
                if rid == "D4":
                    fields["description"] = (
                        "经指定处理后才能在误差内复算图中数值。需核实处理方式是否披露。"
                        if zh
                        else "The specified processing brings the series within the error bound. Check whether it was disclosed."
                    )
            if rid == "T6" and ev.get("changed_winners"):
                keys = ", ".join(ev["changed_winners"])
                fields["impact"] = (
                    f"恢复后第一名或并列关系改变的列为 {keys}。需核实原值是否适用于当前设置。"
                    if zh
                    else f"Restoration changes the winners or ties for {keys}. Check whether the earlier values apply to the current protocol."
                )
        row = {
            "finding_id": uid("finding", o["rule_ids"], o["source_refs"], o["evidence_id"]),
            "rule_ids": [rid for rid in o["rule_ids"] if rid not in excluded],
            "status": o["status"],
            "source_refs": o["source_refs"],
            "evidence_paths": list(dict.fromkeys(paths)),
            "evidence_ids": [o["evidence_id"]],
            "reproduction": {"command": replay, "manifest": "manifest.json"},
            "reviewed": o.get("reviewed", False),
            **fields,
        }
        findings.append(row)
        groups[key] = row
    findings.sort(
        key=lambda o: (STATES.index(o["status"]), not o["reviewed"], "T6" not in o["rule_ids"])
    )
    return findings, coverage(data, stages, observations, data["scope"])


def escape(text):
    return re.sub(r"([\\\[\]\x60*_#|])", r"\\\1", html.escape(str(text).replace("\n", " "), quote=False))


def render(findings, cov, review, language):
    zh = language == "zh"

    def tr(a, b):
        return b if zh else a

    def label(x):
        return ZH[x] if zh else x

    top = findings[0] if findings else None
    headline = review.get("summary")
    if not headline:
        if top:
            headline = (
                tr("First item to verify", "优先复核")
                + " — "
                + top["location"]
                + ". "
                + top["evidence"][:260]
                + " "
                + top["impact"]
            )
        elif not any(v["executed"] for v in cov["rules"].values()):
            headline = tr(
                "No check could be completed on the supplied materials. The limitations below explain what is missing.",
                "所给材料暂时无法完成任何核验。下方列出了缺失材料或受限条件。",
            )
        else:
            headline = tr(
                "The completed checks produced no unresolved numerical flags. See the limits below.",
                "已完成的数值检查未产生待复核线索。具体范围和限制见下表。",
            )
    lines = [
        "# PaperDetective",
        "",
        escape(headline),
        "",
        tr(
            "The evidence is limited to indexed inputs and declared assumptions. Unreviewed candidates require page and provenance checks.",
            "结果限于已索引材料和所列前提。未复核的候选仍需查原页与来源。",
        ),
        "",
        "## " + tr("Coverage", "覆盖概览"),
        "",
    ]
    for state in STATES:
        ids = [i for i, v in cov["rules"].items() if v["status"] == state]
        lines.append(f"- **{label(state)}** ({len(ids)})  " + ", ".join(ids))
    lines.extend(
        [
            "",
            tr(
                "See [coverage](coverage.json) for per-object exceptions, [manifest](manifest.json) for versions and [findings](findings.json) for evidence IDs.",
                "各对象限制、输入版本和证据 ID 见 [覆盖清单](coverage.json)、[材料清单](manifest.json) 和 [发现](findings.json)。",
            ),
            "",
        ]
    )
    for i, row in enumerate(findings, 1):
        lines.extend([f"## {i:02d} · {label(row['status'])} · {', '.join(row['rule_ids'])}", ""])
        for k, title in zip(FIELDS, CN if zh else EN):
            text = escape(row[k])
            if k == "method":
                text = ", ".join(row["rule_ids"]) + " · " + text
            if k == "evidence":
                links = " · ".join(f"[{Path(p).name}]({p})" for p in row["evidence_paths"])
                text += (
                    f"  \n   {links}  \n   "
                    + tr("Replay using the variables in the manifest", "使用材料清单中的变量复跑")
                    + f"  \n   \x60\x60{row['reproduction']['command']}\x60\x60"
                )
            lines.extend([f"- **{title}**  {text}", ""])
    lines.extend(["## " + tr("Scope and limitations", "范围与限制"), ""])
    for rule, o in cov["rules"].items():
        if o["status"] == UNKNOWN or o["uncovered"]:
            reason = o["reason"]
            if zh:
                base = reason.split(" See ")[0]
                reason = ZH_SCOPES.get(base, ZH_REASONS[rule] if base == REASONS[rule] else base)
                if o["uncovered"]:
                    reason = f"有 {len(o['uncovered'])} 项未能确认，具体对象及原始原因见覆盖清单。"
            lines.append(f"- {rule} · {label(o['status'])}  {escape(reason)}")
    seen = set()
    for item in (
        cov["input_limitations"]
        + cov.get("geometry_limitations", [])
        + [v for items in cov["limitations"].values() for v in items]
    ):
        reason = item.get("reason", "")
        if reason not in seen and len(seen) < 25:
            lines.append("- " + escape(reason))
            seen.add(reason)
    return "\n".join(lines) + "\n"


def replay_command(a):
    args = ['"$PD_PYTHON"', '"$PD_SKILL/scripts/extract_pdf.py"']
    mapping = {}

    def var(value):
        key = "PD_INPUT_" + str(len(mapping) + 1)
        mapping[key] = public_ref(value)
        return '"$' + key + '"'

    for item in a.inputs:
        args.append(var(item))
    args += [
        "--audit",
        "--out-dir",
        '"$PD_OUT"',
        "--language",
        a.language,
        "--ocr",
        a.ocr,
        "--ocr-language",
        shlex.quote(a.ocr_language),
        "--timeout",
        str(a.timeout),
    ]
    for k in ("pages", "figure", "versions", "bbox"):
        value = getattr(a, k)
        if value:
            items = value if isinstance(value, list) else [value]
            args += ["--" + k] + [shlex.quote(str(x)) for x in items]
    if a.review:
        args += ["--review", var(str(a.review))]
    if a.offline:
        args.append("--offline")
    if a.render:
        args.append("--render")
    return " ".join(args), mapping


def public_ref(value):
    if "://" in value:
        from extract_pdf import public_url

        try:
            return public_url(value)
        except ValueError:
            return "unsupported URL"
    return Path(value).name


def claim_index(data, stages):
    """Link each explicit claim to indexed results, material IDs and check outcomes."""
    tables = {v["id"]: v for v in data["tables"] if "id" in v}
    series = {v["id"]: v for v in data["series"] if "id" in v}
    claims = []
    for item in data["claims"]:
        ref = item.get("ref", uid("claim", item))
        targets = []
        if isinstance(item.get("table"), str) and item["table"] in tables:
            t = tables[item["table"]]
            for row in t["rows"]:
                if item.get("row") in (row.get("name"), row.get("id")):
                    targets.append(
                        {
                            "document": t.get("doc_id"),
                            "table": t["id"],
                            "page": t.get("page"),
                            "row": row["name"],
                            "row_id": row.get("id"),
                            "column": item.get("column"),
                            "source": row.get("source"),
                            "conditions": row.get("conditions", t.get("conditions")),
                        }
                    )
        ids = item.get("series", [])
        for key in ids if isinstance(ids, list) else [ids]:
            if isinstance(key, str) and key in series:
                s = series[key]
                targets.append(
                    {
                        "series": key,
                        "document": s.get("doc_id"),
                        "page": s.get("page"),
                        "figure": s.get("figure"),
                        "subfigure": s.get("subfigure"),
                        "label": s.get("label"),
                        "source": s.get("source", s.get("ref")),
                    }
                )
        checks = [
            {"path": STAGE_PATHS[name], "evidence_id": o["evidence_id"], "status": o["status"]}
            for name, stage_result in stages.items()
            for o in stage_result["observations"]
            if ref in o["source_refs"]
        ]
        claims.append(
            {"id": uid("claim", item), "claim": item, "ref": ref, "targets": targets, "checks": checks}
        )
    return {
        "claims": claims,
        "basis": "Explicitly aligned claims only. Missing links require source review.",
    }


def audit(a, extract, argv):
    out = a.out_dir
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        print("Choose an empty, independent --out-dir. Existing results are preserved.", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    version_files = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    manifest = {
        "schema": 1,
        "created_utc": now(),
        "versions": versions(),
        "script_sha256": version_files,
        "inputs": [],
        "review": None,
        "scope": {},
    }
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mplcache"))
    cmd, mapping = replay_command(a)
    manifest["reproduction"] = {
        "command": cmd,
        "inputs": mapping,
        "PD_SKILL": "absolute installed skill directory",
        "PD_PYTHON": "Python executable with requirements installed",
        "PD_OUT": "fresh output path",
    }
    data = extract(a, out / "extracted")
    original = data
    review = {}
    if a.review:
        try:
            review = read_json(a.review)
            if not isinstance(review, dict):
                raise ValueError("Review must be a JSON object")
            manifest["review"] = {"name": a.review.name, "sha256": file_hash(a.review)}
            if not isinstance(review.get("decisions", []), list) or not all(
                isinstance(v, dict) for v in review.get("decisions", [])
            ):
                raise ValueError("Decisions must be objects")
            # A bad later annotation must not partially confirm an earlier table.
            staged = {
                **data,
                **{k: copy.deepcopy(data[k]) for k in ("tables", "media", "series", "artifacts")},
                "documents": [
                    {**doc, "pages": [dict(p) for p in doc["pages"]]} for doc in data["documents"]
                ],
            }
            for k in (
                "claims",
                "experiments",
                "protocols",
                "calculations",
                "groups",
                "citations",
                "searches",
                "regions",
            ):
                staged[k] = list(data[k])
            context(staged, review)
            data = staged
        except (AttributeError, ValueError, KeyError, OSError, TypeError) as e:
            issue(data, "Review input could not be aligned: " + str(e), "review", "parse_error")
            review = {}
    from extract_curves import extract as geometry_fn

    geometry = geometry_fn(data, a.figure, a.bbox)
    try:
        if a.figure or a.bbox:
            # Only admit explicitly linked source records for a target actually in this panel.
            targets = {s["id"] for s in geometry["series"] if s.get("method") != "source"}
            linked = [
                exp
                for exp in review.get("experiments", [])
                if exp.get("trajectory", {}).get("target") in targets
            ]
            if linked:
                ids = {k for exp in linked for k in exp["trajectory"]["members"]}
                selected = {s["id"] for s in geometry["series"]}
                geometry["record_inputs"] = [
                    s
                    for s in data["series"]
                    if s.get("method") == "source" and s["id"] in ids - selected
                ]
                data["scoped_records"] = linked
        apply_series(geometry["series"] + geometry.get("record_inputs", []), review)
    except (AttributeError, KeyError, ValueError, TypeError) as exc:
        review = {}
        data = original
        issue(data, "Series context did not match: " + str(exc), "review", "parse_error")
        geometry = geometry_fn(data, a.figure, a.bbox)
    manifest.update(inputs=data["sources"], scope=data["scope"], searches=data.get("searches", []))
    write_json(out / "extracted/index.json", data)
    write_json(out / "extracted/curves.json", geometry)
    import _records
    import check_curves
    import check_images
    import check_rng
    import check_similarity
    import check_tables

    combined = {**data, "series": geometry["series"], "issues": []}
    if a.figure or a.bbox:
        for key in (
            "tables",
            "calculations",
            "protocols",
            "artifacts",
            "runs",
            "splits",
            "experiments",
            "citations",
            "media",
            "documents",
        ):
            combined[key] = []
        combined["claims"] = [c for c in combined["claims"] if "series" in c]
    records = combined
    if data.get("scoped_records"):
        records = {
            **combined,
            "series": combined["series"] + geometry["record_inputs"],
            "experiments": data["scoped_records"],
        }
    stages = {}
    for name, fn in [
        ("tables", lambda: check_tables.check(combined)),
        ("curves", lambda: check_curves.check(combined, out)),
        ("rng", lambda: check_rng.check(combined, out)),
        ("images", lambda: check_images.check(combined)),
        ("similarity", lambda: check_similarity.check(combined)),
        ("records", lambda: _records.check(records, out)),
    ]:
        stages[name] = stage(out, name, fn)
    assessed, resolved = reviewed(out, review, stages)
    if assessed["issues"]:
        review.pop("summary", None)
    write_json(out / STAGE_PATHS["review"], assessed)
    stages["review"] = assessed
    write_json(out / "extracted/claims.json", claim_index(combined, stages))
    findings, cov = assemble(stages, data, geometry, review, resolved, cmd, a.language == "zh")
    cov["geometry_limitations"] = geometry.get("issues", [])
    manifest["stages"] = {
        n: {"execution": s["execution"], "objects": s.get("objects", 0), "output": STAGE_PATHS[n]}
        for n, s in stages.items()
    }
    write_json(out / "findings.json", {"findings": findings})
    write_json(out / "coverage.json", cov)
    with (out / "report.md").open("x", encoding="utf-8") as f:
        f.write(render(findings, cov, review, a.language))
    manifest["artifacts"] = {
        p.relative_to(out).as_posix(): file_hash(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and ".mplcache" not in p.parts
    }
    write_json(out / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "report": str(out / "report.md"),
                "execution": data["execution"],
                "findings": len(findings),
                "rules": dict(collections.Counter(v["status"] for v in cov["rules"].values())),
            }
        )
    )
    return {"ok": 0, "parse_error": 3, "missing_data": 2}[data["execution"]]
