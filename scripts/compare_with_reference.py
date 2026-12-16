"""生成本体与 tau_retail 参考本体对照脚本（严格区分确定性结构校验与需人工判断的语义内容）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ontology_builder.core.action_guards import tool_binding_diagnostics
from ontology_builder.core.ir import Ontology
from ontology_builder.retrieval.ingest import normalize_json_tool_signatures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_REF_ONT = REPO_ROOT / "ontology_agent" / "ontology_agent" / "benchmarks" / "tau_retail" / "ontology_tool_schema.json"
DEFAULT_TOOLS = REPO_ROOT / "ontology_agent" / "ontology_agent" / "benchmarks" / "tau_retail" / "tool_signatures.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_ref_criteria(action_dict: dict[str, Any]) -> tuple[list[str], list[str]]:
    formal = []
    for sc in action_dict.get("submissionCriteria") or []:
        cid = sc.get("criterionId", "")
        msg = sc.get("failureMessage", "")
        cond = json.dumps(sc.get("condition"), ensure_ascii=False)
        formal.append(f"- `{cid}`: {msg} (`{cond}`)")
    unformal = []
    for uc in action_dict.get("unformalizedCriteria") or []:
        unformal.append(f"- {uc.get('text', '')}（原因：{uc.get('reason', '')}）")
    return formal, unformal


def _format_gen_criteria(action_dict: dict[str, Any]) -> tuple[list[str], list[str]]:
    formal = []
    for sc in action_dict.get("submissionCriteria") or []:
        cid = sc.get("criterionId", "")
        msg = sc.get("failureMessage", "")
        cond = json.dumps(sc.get("condition"), ensure_ascii=False)
        formal.append(f"- `{cid}`: {msg} (`{cond}`)")
    unformal = []
    for uc in action_dict.get("unformalizedCriteria") or []:
        unformal.append(f"- {uc.get('text', '')}（原因：{uc.get('reason', '')}）")
    return formal, unformal


def build_comparison_report(
    *,
    run_dir: Path,
    ref_ontology_path: Path = DEFAULT_REF_ONT,
    tools_path: Path = DEFAULT_TOOLS,
) -> Path:
    gen_raw = _load_json(run_dir / "ontology.json")
    gen_ont = Ontology.model_validate(gen_raw)
    items_data: list[dict[str, Any]] = _load_json(run_dir / "items.json")
    lint_report: dict[str, Any] = _load_json(run_dir / "lint_report.json")
    token_data: dict[str, Any] = _load_json(run_dir / "token_usage.json")
    run_meta: dict[str, Any] = _load_json(run_dir / "run_result.json")

    ref_raw: dict[str, Any] = _load_json(ref_ontology_path)
    tools_raw = _load_json(tools_path)
    norm_sigs = normalize_json_tool_signatures(tools_raw, filename=tools_path.name)

    gen_actions_by_api = {a["apiName"]: a for a in (gen_raw.get("actionTypes") or [])}
    ref_actions_by_api = {a["apiName"]: a for a in (ref_raw.get("actionTypes") or [])}

    read_tool_names = [s["name"] for s in norm_sigs if s.get("kind") == "read"]
    anchored_reads = {a.tool_name for a in gen_ont.read_only_anchors}
    covered_reads = [n for n in read_tool_names if n in anchored_reads]
    uncovered_reads = [n for n in read_tool_names if n not in anchored_reads]

    token_usage = token_data.get("tokenUsage") or {}
    failed_items = [it for it in items_data if it.get("status") != "done"]

    lines: list[str] = [
        "# tau_retail 真实模型验收对照报告",
        "",
        "> **声明**：本报告严格区分**确定性结构校验结果**（IR 校验、护栏 A、Lint、统计计数）与**语义对照信息**（供人工审阅判断，脚本不做任何“语义等价”或“语义准确”的自动判定）。",
        "",
        "## 1. 运行总览（确定性统计）",
        f"- 模型：`{run_meta.get('provider')}` / `{run_meta.get('model')}`（凭据来源：`{run_meta.get('credentialSource')}`）",
        f"- 总耗时：`{token_data.get('elapsedSeconds')}` 秒",
        f"- 总 Token：`{token_usage.get('totalTokens', 0)}`（prompt `{token_usage.get('promptTokens', 0)}` / completion `{token_usage.get('completionTokens', 0)}`）",
        f"- 生成规模：`ObjectType={len(gen_ont.object_types)}`、`LinkType={len(gen_ont.link_types)}`、`ActionType={len(gen_ont.action_types)}`、`ReadOnlyAnchor={len(gen_ont.read_only_anchors)}`",
        f"- Lint 结果：`valid={lint_report.get('valid')}`，`errorCount={lint_report.get('errorCount')}`，`warningCount={lint_report.get('warningCount')}`",
        f"- 只读锚点覆盖：`{len(covered_reads)} / {len(read_tool_names)}`（未锚定读工具：{uncovered_reads or '无'}）",
        f"- 清单执行条目：共 `{len(items_data)}` 条，成功 `{len(items_data) - len(failed_items)}` 条，未完成/失败 `{len(failed_items)}` 条",
        "",
        "## 2. 动作覆盖与护栏 A 校验（参考 7 个动作）",
        "| 参考动作 (`apiName`) | 生成是否存在 | 绑定工具名 | 护栏 A (`tool_binding_diagnostics`) | 生成规则数 (形式化 / 非形式化) | 参考规则数 (形式化 / 非形式化) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for api_name, ref_act in ref_actions_by_api.items():
        gen_act = gen_actions_by_api.get(api_name)
        ref_f = len(ref_act.get("submissionCriteria") or [])
        ref_u = len(ref_act.get("unformalizedCriteria") or [])
        if gen_act is None:
            lines.append(f"| `{api_name}` | 否 | - | 未生成 | 0 / 0 | {ref_f} / {ref_u} |")
            continue
        gen_at_obj = gen_ont.action_type(api_name)
        assert gen_at_obj is not None
        tb_diags = tool_binding_diagnostics(gen_at_obj, gen_ont, norm_sigs)
        tb_errs = [d for d in tb_diags if d.get("severity") == "error"]
        tb_warns = [d for d in tb_diags if d.get("severity") == "warning"]
        guard_a_str = (
            f"通过 ({len(tb_warns)} warning)"
            if not tb_errs
            else f"未通过 ({len(tb_errs)} error: {', '.join(d['code'] for d in tb_errs)})"
        )
        tool_name = (gen_act.get("toolBinding") or {}).get("toolName") or "(无)"
        gen_f = len(gen_act.get("submissionCriteria") or [])
        gen_u = len(gen_act.get("unformalizedCriteria") or [])
        lines.append(f"| `{api_name}` | 是 | `{tool_name}` | {guard_a_str} | {gen_f} / {gen_u} | {ref_f} / {ref_u} |")

    extra_actions = sorted(set(gen_actions_by_api) - set(ref_actions_by_api))
    if extra_actions:
        lines.append(f"\n- 参考之外额外生成的动作：`{extra_actions}`")

    lines.extend([
        "",
        "## 3. 逐动作规则并排对照（供人工核对语义）",
        "> 以下仅按原样列出参考本体与生成本体的形式化条件与非形式化条款，不做自动语义等价判定。",
    ])

    all_action_names = list(ref_actions_by_api.keys()) + extra_actions
    for api_name in all_action_names:
        ref_act = ref_actions_by_api.get(api_name)
        gen_act = gen_actions_by_api.get(api_name)
        lines.append(f"\n### 动作 `{api_name}`")
        if ref_act:
            rf, ru = _format_ref_criteria(ref_act)
            lines.append(f"**参考本体**（形式化 {len(rf)} 条 / 非形式化 {len(ru)} 条）：")
            lines.extend(rf or ["- （无形式化规则）"])
            if ru:
                lines.append("参考非形式化条款：")
                lines.extend(ru)
        else:
            lines.append("**参考本体**：（不存在此动作）")

        if gen_act:
            gf, gu = _format_gen_criteria(gen_act)
            lines.append(f"**生成本体**（形式化 {len(gf)} 条 / 非形式化 {len(gu)} 条）：")
            lines.extend(gf or ["- （无形式化规则）"])
            if gu:
                lines.append("生成非形式化条款：")
                lines.extend(gu)
        else:
            lines.append("**生成本体**：（未生成此动作）")

    lines.extend([
        "",
        "## 4. 实体与属性差异（供人工判断，命名不同不代表语义不同）",
    ])
    ref_ots = {o["apiName"]: set((o.get("properties") or {}).keys()) for o in (ref_raw.get("objectTypes") or [])}
    gen_ots = {o["apiName"]: set((o.get("properties") or {}).keys()) for o in (gen_raw.get("objectTypes") or [])}
    all_ot_names = sorted(set(ref_ots) | set(gen_ots))
    for ot_name in all_ot_names:
        r_props = ref_ots.get(ot_name)
        g_props = gen_ots.get(ot_name)
        if r_props is None:
            lines.append(f"- `{ot_name}`：仅生成本体存在，属性={sorted(g_props or set())}")
        elif g_props is None:
            lines.append(f"- `{ot_name}`：仅参考本体存在，属性={sorted(r_props)}")
        else:
            only_ref = sorted(r_props - g_props)
            only_gen = sorted(g_props - r_props)
            lines.append(f"- `{ot_name}`：共同 {len(r_props & g_props)} 个属性 | 参考独有={only_ref} | 生成独有={only_gen}")

    lines.extend([
        "",
        "## 5. Lint 诊断与失败条目详情",
    ])
    if lint_report.get("errors"):
        lines.append("### Lint Errors")
        lines.extend(f"- {e}" for e in lint_report["errors"])
    if lint_report.get("warnings"):
        lines.append("### Lint Warnings")
        lines.extend(f"- {w}" for w in lint_report["warnings"])
    if not lint_report.get("errors") and not lint_report.get("warnings"):
        lines.append("- （无 Lint errors/warnings）")

    lines.append("\n### 失败条目详情")
    if not failed_items:
        lines.append("- （全部条目均已完成，无失败条目）")
    else:
        for fi in failed_items:
            lines.append(f"- **{fi.get('actionApiName')}** (`status={fi.get('status')}`, `steps={fi.get('steps')}`)")
            lines.append(f"  - `lastError`: {fi.get('lastError') or fi.get('error')}")
            guard_hits: list[Any] = []
            for tr in fi.get("traces") or []:
                if not tr.get("ok"):
                    guard_hits.append(
                        {
                            "toolName": tr.get("toolName"),
                            "summary": tr.get("summary"),
                        }
                    )
            if guard_hits:
                lines.append(f"  - 失败工具轨迹摘要: `{json.dumps(guard_hits, ensure_ascii=False)}`")

    report_path = run_dir / "comparison_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare generated ontology against tau_retail reference schema")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ref-ontology", type=Path, default=DEFAULT_REF_ONT)
    parser.add_argument("--tools", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()

    out = build_comparison_report(run_dir=args.run_dir, ref_ontology_path=args.ref_ontology, tools_path=args.tools)
    print(f"[compare_with_reference] 报告已生成: {out}")


if __name__ == "__main__":
    main()
