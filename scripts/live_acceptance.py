"""真实模型验收脚本（tau_retail）：建项目 -> 接入文档与工具签名 -> run_verb_plan -> 落盘结果。

安全约束：
- 仅通过 ontology_builder.agent.credentials 读取密钥（内存传递，绝不写入日志或输出文件）；
- 仅以只读方式读取 benchmarks 原文件，所有产物输出至 runs/<日期时间>-tau-retail/。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService
from ontology_builder.agent.credentials import get_any_api_key, get_api_key, resolve_provider_config
from ontology_builder.harness.evaluator import evaluate_ontology_quality
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.ingest import ingest_uploaded_file
from ontology_builder.web.app import _merge_tool_signatures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_DOC = REPO_ROOT / "ontology_agent" / "ontology_agent" / "benchmarks" / "tau_retail" / "document.md"
DEFAULT_TOOLS = REPO_ROOT / "ontology_agent" / "ontology_agent" / "benchmarks" / "tau_retail" / "tool_signatures.json"


async def run_acceptance(
    *,
    doc_path: Path,
    tools_path: Path,
    out_dir: Path,
    provider: str | None = None,
    model: str | None = None,
    max_iters_per_item: int = 8,
) -> Path:
    if provider is None:
        api_key, key_source, resolved_prov = get_any_api_key()
    else:
        resolved_prov = provider
        api_key, key_source = get_api_key(resolved_prov)

    prov, _, resolved_model = resolve_provider_config(resolved_prov, model)
    if not api_key:
        raise RuntimeError("未检测到可用 API Key（请配置环境变量或 macOS Keychain 后重试）")

    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "workspace.sqlite"
    store = ProjectMemoryStore(db_path=db_path)

    try:
        ws = store.create_project(title="tau-retail-live-acceptance", api_name="tau-retail")

        for fpath in (doc_path, tools_path):
            raw = fpath.read_bytes()
            parsed = ingest_uploaded_file(fpath.name, raw, start_index=len(ws.segments) + 1)
            if parsed["kind"] == "sop":
                ws.segments.extend(parsed["segments"])
            elif parsed["toolSignatures"]:
                ts = parsed["toolSignatures"]
                incoming = ts if isinstance(ts, list) else [ts]
                _merge_tool_signatures(ws.tool_signatures, incoming)
            if fpath.name not in ws.uploaded_files:
                ws.uploaded_files.append(fpath.name)
        store.save_project(ws)

        print(
            f"[live_acceptance] 开始运行: provider={prov}, model={resolved_model}, "
            f"credentialSource={key_source}, segments={len(ws.segments)}, tools={len(ws.tool_signatures)}"
        )

        agent_service = OntologyBuilderAgentService(store)
        t0 = time.perf_counter()
        plan_res = await agent_service.run_verb_plan(
            ws.project_id,
            provider=prov,
            model=resolved_model,
            max_iters_per_item=max_iters_per_item,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)

        reloaded = store.get_project(ws.project_id)
        assert reloaded is not None
        chat_rows = store.list_chat(ws.project_id, limit=200)
        quality = evaluate_ontology_quality(reloaded.ontology)

        traces_by_action: dict[str, list[dict[str, Any]]] = {}
        for row in chat_rows:
            content = str(row.get("content") or "")
            if content.startswith("[动作执行: "):
                action_name = content.split("[动作执行: ", 1)[1].split("]", 1)[0].strip()
                traces_by_action[action_name] = list(row.get("traces") or [])

        vp_by_action = {
            it.action_api_name: it.model_dump(mode="json", by_alias=True, exclude_none=True)
            for it in reloaded.verb_plan
        }
        items_detail: list[dict[str, Any]] = []
        for item_summary in plan_res.get("items") or []:
            aname = str(item_summary.get("actionApiName") or "")
            vp_item = vp_by_action.get(aname, {})
            items_detail.append(
                {
                    **item_summary,
                    "lastError": vp_item.get("lastError", ""),
                    "verbPlanItem": vp_item,
                    "traces": traces_by_action.get(aname, []),
                }
            )

        ont_dict = reloaded.ontology.model_dump(mode="json", by_alias=True)
        token_payload = {
            "tokenUsage": plan_res.get("tokenUsage") or {},
            "planningTokenUsage": plan_res.get("planningTokenUsage"),
            "perItemTokens": [
                {"actionApiName": it.get("actionApiName"), "tokens": it.get("tokens")}
                for it in (plan_res.get("items") or [])
            ],
            "elapsedSeconds": elapsed_s,
        }
        run_meta = {
            "projectId": reloaded.project_id,
            "provider": prov,
            "model": resolved_model,
            "credentialSource": key_source,
            "elapsedSeconds": elapsed_s,
            "ontologyVersion": reloaded.ontology.version,
            "segmentCount": len(reloaded.segments),
            "toolSignatureCount": len(reloaded.tool_signatures),
            "quality": quality,
            "schemaInductionReport": plan_res.get("schemaInductionReport"),
            "calibrationReport": plan_res.get("calibrationReport"),
            "verbPlanSummary": [
                {
                    "actionApiName": it.action_api_name,
                    "toolName": it.tool_name,
                    "status": it.status,
                    "lastError": it.last_error,
                }
                for it in reloaded.verb_plan
            ],
        }

        (out_dir / "ontology.json").write_text(json.dumps(ont_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "items.json").write_text(json.dumps(items_detail, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "lint_report.json").write_text(
            json.dumps(plan_res.get("lintReport") or {}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "token_usage.json").write_text(json.dumps(token_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "run_result.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[live_acceptance] 完成，输出目录: {out_dir}")
        return out_dir
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live tau_retail acceptance on OntologyBuilderAgentService")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--tools", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-iters-per-item", type=int, default=8)
    args = parser.parse_args()

    out_dir = args.out_dir
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = PROJECT_ROOT / "runs" / f"{stamp}-tau-retail"

    asyncio.run(
        run_acceptance(
            doc_path=args.doc,
            tools_path=args.tools,
            out_dir=out_dir,
            provider=args.provider,
            model=args.model,
            max_iters_per_item=args.max_iters_per_item,
        )
    )


if __name__ == "__main__":
    main()
