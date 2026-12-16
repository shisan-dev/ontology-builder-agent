"""P3 动词优先动作清单规划单元测试（确定性骨架 / 批量补全 / 状态流转 / 旧库迁移 / 上下文）。"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService, _compact_working_messages
from ontology_builder.agent.verb_planner import enrich_verb_plan
from ontology_builder.context.manager import BuilderContextManager
from ontology_builder.core.ir import ObjectTypeDef, Ontology, PropertyDef
from ontology_builder.core.verb_plan import VerbPlanItem, build_verb_plan_skeleton
from ontology_builder.mcp.server import create_builder_mcp_server
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.retrieval.ingest import normalize_json_tool_signatures
from ontology_builder.tools.registry import OPENAI_TOOL_SCHEMAS, OntologyToolSuite


def _sample_signatures() -> list[dict[str, Any]]:
    return normalize_json_tool_signatures(
        {
            "writeTools": [
                {
                    "name": "cancel_pending_order",
                    "parameters": [
                        {"name": "order_id", "type": "str"},
                        {"name": "reason", "type": "str"},
                    ],
                    "returnType": "dict",
                },
                {
                    "name": "schedule_work_slots",
                    "parameters": [
                        {"name": "order_id", "type": "str"},
                        {
                            "name": "work_slots",
                            "type": "List[SlotSpec]",
                            "itemFields": {"unit_id": "str", "slot_date": "str"},
                        },
                    ],
                    "returnType": "dict",
                },
            ],
            "readTools": [
                {
                    "name": "get_order_details",
                    "parameters": [{"name": "order_id", "type": "str"}],
                    "returnType": "dict",
                }
            ],
            "unknownTools": [
                {
                    "name": "transfer_to_human",
                    "parameters": [{"name": "summary", "type": "str"}],
                    "returnType": "str",
                }
            ],
        },
        filename="sample_tools.json",
    )


def test_deterministic_skeleton_from_write_tools_and_refresh() -> None:
    """写工具数等于条目数；读/未分类工具不生成条目；参数一致且 refresh 保留 done 状态。"""
    sigs = _sample_signatures()
    items = build_verb_plan_skeleton(sigs)
    assert len(items) == 2
    assert [it.action_api_name for it in items] == ["cancel-pending-order", "schedule-work-slots"]
    assert all(it.status == "pending" for it in items)

    # 参数与签名（含 itemFields）严格一致
    assert [(p.name, p.type) for p in items[0].parameters] == [("order_id", "str"), ("reason", "str")]
    assert items[1].parameters[1].item_fields == {"unit_id": "str", "slot_date": "str"}

    # refresh=False 时，已有条目（含 status='done'）不重复创建
    items_with_done = [items[0].model_copy(update={"status": "done", "evidence_ids": ["S1"]}), items[1]]
    merged = build_verb_plan_skeleton(sigs, items_with_done, refresh=False)
    assert len(merged) == 2
    assert merged[0].status == "done"
    assert merged[0].evidence_ids == ["S1"]

    # refresh=True 时重新生成骨架，但保留原有 done 状态
    refreshed = build_verb_plan_skeleton(sigs, items_with_done, refresh=True)
    assert len(refreshed) == 2
    assert refreshed[0].status == "done"
    assert refreshed[1].status == "pending"


def test_enrich_verb_plan_validation_invalid_evidence_unknown_action_and_bad_json() -> None:
    """批量补全校验：正常字段落入、非法证据剔除、未知动作丢弃、非法 JSON 保留骨架、超长 SOP 走检索。"""
    sigs = _sample_signatures()
    skeleton = build_verb_plan_skeleton(sigs)
    segments = [
        Segment("S1", "只有 pending 状态的订单才能被取消，取消时需要记录原因。", "sop.md"),
        Segment("S2", "取消订单前必须口头向客户确认是否需要退款原路退回。", "sop.md"),
    ]
    retriever = HybridSegmentRetriever(segments)

    async def fake_llm_valid(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        payload = {
            "verbFrames": [
                {
                    "actionApiName": "cancel-pending-order",
                    "formalPreconditions": [
                        {
                            "summary": "订单必须为 pending 状态",
                            "referencedPaths": ["param.order.status"],
                            "evidenceIds": ["S1", "S999"],
                        }
                    ],
                    "unformalizedPreconditions": [
                        {
                            "text": "口头确认退款方式",
                            "reason": "依赖对话口头陈述",
                            "evidenceIds": ["S2", "S888"],
                        }
                    ],
                    "stateEffects": [
                        {"target": "Order", "writes": ["status"], "evidenceIds": ["S1"]},
                    ],
                    "evidenceIds": ["S1", "S777"],
                },
                {
                    "actionApiName": "hallucinated-extra-action",
                    "formalPreconditions": [],
                    "evidenceIds": ["S1"],
                },
            ]
        }
        return {
            "content": f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```",
            "tool_calls": [],
            "usage": {"prompt_tokens": 210, "completion_tokens": 95, "total_tokens": 305},
        }

    enriched, report = asyncio.run(enrich_verb_plan(skeleton, segments, retriever, fake_llm_valid))
    assert report["ok"] is True
    assert report["sopMode"] == "full"
    assert report["enrichedCount"] == 1
    assert set(report["invalidEvidenceIds"]) == {"S999", "S888", "S777"}
    assert report["droppedUnknownActions"] == ["hallucinated-extra-action"]

    cancel_item = next(it for it in enriched if it.action_api_name == "cancel-pending-order")
    assert len(cancel_item.formal_preconditions) == 1
    assert cancel_item.formal_preconditions[0].evidence_ids == ["S1"]
    assert cancel_item.unformalized_preconditions[0].evidence_ids == ["S2"]
    assert cancel_item.state_effects[0].target == "Order"
    assert cancel_item.evidence_ids == ["S1"]
    # 不改骨架动作名与参数
    assert [p.name for p in cancel_item.parameters] == ["order_id", "reason"]

    # 非法 JSON 返回时保留原确定性骨架并返回明确错误
    async def fake_llm_bad_json(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        return {
            "content": "not valid json {{{",
            "tool_calls": [],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        }

    kept, bad_report = asyncio.run(enrich_verb_plan(skeleton, segments, retriever, fake_llm_bad_json))
    assert bad_report["ok"] is False
    assert "JSON 解析失败" in bad_report["error"]
    assert [it.action_api_name for it in kept] == ["cancel-pending-order", "schedule-work-slots"]

    # SOP 超过 24000 字符时自动切换检索召回模式
    long_segs = [Segment(f"S{i}", f"cancel_pending_order segment {i} " + ("x" * 3000), "long.md") for i in range(1, 12)]
    long_retriever = HybridSegmentRetriever(long_segs)
    captured_prompts: list[str] = []

    async def fake_llm_capture(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        captured_prompts.append(str(messages[1]["content"]))
        return {"content": '{"verbFrames": []}', "tool_calls": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    _, long_report = asyncio.run(enrich_verb_plan(skeleton, long_segs, long_retriever, fake_llm_capture))
    assert long_report["sopMode"] == "retrieved"
    assert len(captured_prompts[0]) < sum(len(s.content) for s in long_segs)


def test_plan_actions_in_react_loop_token_accounting_and_compaction_pinning() -> None:
    """ReAct 循环调用 plan_actions_from_verbs 复用 llm_fn 并计入 token；get_verb_plan_item 豁免压缩。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Verb Plan Loop")
    ws.segments = [Segment("S1", "仅 pending 订单可取消。", "sop.md")]
    ws.tool_signatures = _sample_signatures()
    store.save_project(ws)

    call_log: list[str] = []

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if tools is None:
            # verb_planner 的批量补全调用（tools=None）
            call_log.append("enrich")
            return {
                "content": json.dumps(
                    {
                        "verbFrames": [
                            {
                                "actionApiName": "cancel-pending-order",
                                "formalPreconditions": [
                                    {
                                        "summary": "订单须为 pending",
                                        "referencedPaths": ["param.order.status"],
                                        "evidenceIds": ["S1"],
                                    }
                                ],
                                "unformalizedPreconditions": [],
                                "stateEffects": [{"target": "Order", "writes": ["status"], "evidenceIds": ["S1"]}],
                                "evidenceIds": ["S1"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "tool_calls": [],
                "usage": {"prompt_tokens": 300, "completion_tokens": 80, "total_tokens": 380},
            }

        step = len([c for c in call_log if c == "react"])
        call_log.append("react")
        if step == 0:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_plan",
                        "type": "function",
                        "function": {"name": "plan_actions_from_verbs", "arguments": "{}"},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        if step == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_get_item",
                        "type": "function",
                        "function": {
                            "name": "get_verb_plan_item",
                            "arguments": json.dumps({"action_api_name": "cancel-pending-order"}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
            }
        return {
            "content": "动作清单已生成并查看。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180},
        }

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    turn = asyncio.run(svc.chat(ws.project_id, "请生成动作清单"))

    assert call_log == ["react", "enrich", "react", "react"]
    # ReAct (100+120+150=370) + enrich (300) = 670 prompt; (20+20+30=70) + 80 = 150 completion
    assert turn.token_usage["promptTokens"] == 670
    assert turn.token_usage["completionTokens"] == 150
    assert turn.token_usage["totalTokens"] == 820

    reloaded = store.get_project(ws.project_id)
    assert reloaded is not None
    assert len(reloaded.verb_plan) == 2
    assert reloaded.verb_plan[0].formal_preconditions[0].summary == "订单须为 pending"

    # 验证 _compact_working_messages 对 get_verb_plan_item 返回值豁免压缩
    big_item_payload = json.dumps({"actionApiName": "cancel-pending-order", "detail": "A" * 600})
    big_other_payload = "B" * 600
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_vp", "type": "function", "function": {"name": "get_verb_plan_item", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_vp", "content": big_item_payload},
    ]
    for i in range(5):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"tc_o_{i}", "type": "function", "function": {"name": "search_sop_segments", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"tc_o_{i}", "content": big_other_payload})
    _compact_working_messages(msgs, char_budget=500)
    assert msgs[3]["content"] == big_item_payload
    assert "[已压缩早期工具输出]" in msgs[5]["content"]


def test_verb_plan_auto_status_transitions_and_manual_update() -> None:
    """状态流转：护栏拒盘写 last_error（仍 pending）-> 成功提交变 done -> 删除动作回 pending；MCP 提示手动补充。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Status Transitions")
    ws.segments = [Segment("S1", "仅 pending 订单可取消。", "sop.md")]
    ws.tool_signatures = _sample_signatures()
    ws.ontology = Ontology(
        api_name="retail-status",
        display_name="状态测试本体",
        object_types=[
            ObjectTypeDef(
                api_name="Order",
                display_name="订单",
                primary_key="orderId",
                properties={
                    "orderId": PropertyDef(display_name="订单号", required=True),
                    "status": PropertyDef(display_name="状态", required=True),
                },
            )
        ],
    )
    store.save_project(ws)
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))

    # 1) 同步 plan_actions_from_verbs 生成确定性骨架并附带手动补充说明
    plan_res = suite.plan_actions_from_verbs()
    assert plan_res["ok"] is True
    assert plan_res["count"] == 2
    assert "update_verb_plan_item" in plan_res["note"]

    # 2) 手动 update_verb_plan_item：非法证据被拒绝，合法证据保存成功
    ok_bad_up, err_bad_up = suite.dispatch(
        "update_verb_plan_item",
        {
            "action_api_name": "cancel-pending-order",
            "formal_preconditions": [{"summary": "状态为 pending", "referencedPaths": ["param.order.status"], "evidenceIds": ["S99"]}],
        },
    )
    assert ok_bad_up is False
    assert "S99" in err_bad_up["error"]

    ok_up, res_up = suite.dispatch(
        "update_verb_plan_item",
        {
            "action_api_name": "cancel-pending-order",
            "formal_preconditions": [{"summary": "状态为 pending", "referencedPaths": ["param.order.status"], "evidenceIds": ["S1"]}],
            "evidence_ids": ["S1"],
        },
    )
    assert ok_up is True
    assert res_up["item"]["formalPreconditions"][0]["evidenceIds"] == ["S1"]

    # 3) upsert_action_type 被护栏拒绝 -> last_error 记录摘要，status 仍为 pending，本体版本号不变
    v_before = suite.ws.ontology.version
    ok_rej, _ = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {"order": {"displayName": "订单", "dataType": "objectReference<Order>"}},
            "submission_criteria": [],
            "tool_binding": {"toolName": "cancel_pending_order", "parameterBindings": {"order": "order_id"}},
        },
    )
    assert ok_rej is False
    assert suite.ws.ontology.version == v_before
    item_after_rej = suite.get_verb_plan_item("cancel-pending-order")
    assert item_after_rej["status"] == "pending"
    assert "MISSING_TOOL_PARAM_BINDING" in item_after_rej["lastError"]

    # 4) 修复后 upsert_action_type 成功 -> status="done", last_error=""
    ok_acc, _ = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "reason": {"displayName": "原因", "dataType": "string"},
            },
            "submission_criteria": [
                {
                    "criterionId": "mustBePending",
                    "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                    "failureMessage": "仅 pending 可取消",
                }
            ],
            "tool_binding": {"toolName": "cancel_pending_order", "parameterBindings": {"order": "order_id", "reason": "reason"}},
        },
    )
    assert ok_acc is True
    item_after_ok = suite.get_verb_plan_item("cancel-pending-order")
    assert item_after_ok["status"] == "done"
    assert item_after_ok["lastError"] == ""

    # 5) delete_action_type 删除匹配动作 -> status 回到 "pending"
    ok_del, _ = suite.dispatch("delete_action_type", {"api_name": "cancel-pending-order"})
    assert ok_del is True
    item_after_del = suite.get_verb_plan_item("cancel-pending-order")
    assert item_after_del["status"] == "pending"

    # 6) OPENAI_TOOL_SCHEMAS 与 MCP Server 同步包含 3 个动作清单工具
    schema_names = {s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS}
    assert {"plan_actions_from_verbs", "get_verb_plan_item", "update_verb_plan_item"} <= schema_names
    mcp = create_builder_mcp_server(suite)
    mcp_tools = set(mcp._tool_manager._tools.keys())
    assert {"plan_actions_from_verbs", "get_verb_plan_item", "update_verb_plan_item"} <= mcp_tools


def test_legacy_sqlite_db_auto_migration_for_verb_plan_column(tmp_path: Path) -> None:
    """不含 verb_plan_json 列的旧 SQLite 数据库应能直接打开并自动 ALTER TABLE 迁移。"""
    db_file = tmp_path / "legacy_workspace.sqlite"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            ontology_json TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            tools_json TEXT NOT NULL,
            files_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            traces_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE modeling_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    legacy_ont = Ontology(api_name="legacy-db", display_name="旧库本体")
    conn.execute(
        "INSERT INTO projects(project_id, title, ontology_json, segments_json, tools_json, files_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "proj-legacy01",
            "旧库本体",
            json.dumps(legacy_ont.model_dump(mode="json", by_alias=True), ensure_ascii=False),
            "[]",
            "[]",
            "[]",
            "2026-01-01T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()

    store = ProjectMemoryStore(db_file)
    loaded = store.get_project("proj-legacy01")
    assert loaded is not None
    assert loaded.verb_plan == []

    # 迁移后应支持写入新 verb_plan 并重新读取
    loaded.verb_plan = [VerbPlanItem(action_api_name="cancel-order", tool_name="cancel_order")]
    store.save_project(loaded)
    reloaded = store.get_project("proj-legacy01")
    assert reloaded is not None
    assert len(reloaded.verb_plan) == 1
    assert reloaded.verb_plan[0].action_api_name == "cancel-order"
    store.close()


def test_system_context_verb_plan_summary_and_empty_hint() -> None:
    """系统上下文：有写工具且清单为空时提示先生成；有清单时展示逐条状态与数量。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Context Plan")
    ws.tool_signatures = _sample_signatures()

    ctx_empty = BuilderContextManager(store).build_system_context(ws)
    assert "【动作清单】" in ctx_empty
    assert "尚未生成动作清单，请先调用 plan_actions_from_verbs" in ctx_empty

    ws.verb_plan = [
        VerbPlanItem.model_validate(
            {
                "actionApiName": "cancel-pending-order",
                "toolName": "cancel_pending_order",
                "status": "done",
                "formalPreconditions": [
                    {"summary": "条件1", "referencedPaths": [], "evidenceIds": []},
                    {"summary": "条件2", "referencedPaths": [], "evidenceIds": []},
                ],
                "unformalizedPreconditions": [
                    {"text": "口头确认", "reason": "口头", "evidenceIds": []},
                ],
            }
        )
    ]
    ctx_filled = BuilderContextManager(store).build_system_context(ws)
    assert "- cancel-pending-order [done] 形式化 2 / 非形式化 1" in ctx_filled
