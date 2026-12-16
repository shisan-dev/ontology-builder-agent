"""P7 阶段质量与效率升级单元测试（完全领域无关夹具）。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService, _SUBLOOP_ALLOWED_TOOLS
from ontology_builder.agent.verb_planner import apply_induced_schema, enrich_verb_plan, induce_schema_from_verb_plan
from ontology_builder.core.action_guards import GuardRejected
from ontology_builder.core.ir import (
    ActionParameterDef,
    ActionTypeDef,
    AllCondition,
    Comparison,
    Const,
    EvidenceItem,
    ObjectTypeDef,
    Ontology,
    PropertyDef,
    SubmissionCriterion,
    ToolBindingDef,
)
from ontology_builder.core.ownership import _has_eq
from ontology_builder.core.validator import lint_ontology
from ontology_builder.core.verb_plan import build_verb_plan_skeleton
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.tools.registry import OntologyToolSuite


def _build_domain_suite() -> OntologyToolSuite:
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("维修工单测试")
    ws.segments = [
        Segment("S1", "操作前须校验 session.authenticatedUserId 等于工单申请人，并获得明确确认。"),
        Segment("S2", "仅 pending 状态工单允许替换备件，且新旧备件必须属于同一设备型号。"),
    ]
    ws.tool_signatures = [
        {
            "name": "replace_work_order_parts",
            "actionApiName": "replace-work-order-parts",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [
                {"name": "work_order_id", "type": "str"},
                {"name": "old_part_ids", "type": "List[str]"},
                {"name": "new_part_ids", "type": "List[str]"},
            ],
            "returnType": "dict",
            "summary": "替换工单备件",
        },
        {
            "name": "create_spare_part",
            "actionApiName": "create-spare-part",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [
                {"name": "part_id", "type": "str"},
                {"name": "model_id", "type": "str"},
            ],
            "returnType": "dict",
            "summary": "新建备件",
        },
        {
            "name": "get_work_order_details",
            "actionApiName": "get-work-order-details",
            "kind": "read",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
            "returnType": "dict",
            "summary": "查询工单详情",
        },
    ]
    ws.ontology = Ontology(
        api_name="maintenance-ontology",
        display_name="维护本体",
        object_types=[
            ObjectTypeDef(
                api_name="WorkOrder",
                display_name="工单",
                primary_key="workOrderId",
                properties={
                    "workOrderId": PropertyDef(display_name="工单编号", data_type="string", required=True),
                    "requesterId": PropertyDef(display_name="申请人编号", data_type="string", required=True),
                    "status": PropertyDef(display_name="状态", data_type="string", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="SparePart",
                display_name="备件",
                primary_key="partId",
                properties={
                    "partId": PropertyDef(display_name="备件编号", data_type="string", required=True),
                    "modelId": PropertyDef(display_name="设备型号", data_type="string", required=True),
                    "available": PropertyDef(display_name="是否可用", data_type="boolean", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="IsolatedTag",
                display_name="孤立标签",
                primary_key="tagId",
                properties={
                    "tagId": PropertyDef(display_name="标签编号", data_type="string", required=True),
                },
            ),
        ],
    )
    store.save_project(ws)
    return OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))


def test_guard_path_like_constant_blocks_and_lint_surfaces() -> None:
    suite = _build_domain_suite()
    suite.ws.tool_signatures.append(
        {
            "name": "verify_work_order",
            "actionApiName": "verify-work-order",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
        }
    )
    with pytest.raises(GuardRejected) as exc_info:
        suite.upsert_action_type(
            api_name="verify-work-order",
            display_name="核验工单",
            parameters={
                "workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>", "required": True},
            },
            submission_criteria=[
                {
                    "criterionId": "badSessionConst",
                    "failureMessage": "错误包裹 session 路径",
                    "condition": {
                        "left": "param.workOrder.requesterId",
                        "op": "eq",
                        "right": {"const": "session.authenticatedUserId"},
                    },
                    "evidenceItems": [{"evidenceIds": ["S1"]}],
                }
            ],
            tool_binding={"toolName": "verify_work_order", "parameterBindings": {"workOrder": "work_order_id"}},
            evidence_ids=["S1"],
        )
    codes = [d["code"] for d in exc_info.value.diagnostics]
    assert "PATH_LIKE_CONSTANT" in codes

    # 同时验证直接构造成 ActionTypeDef 在 lint_ontology 中也能检出 PATH_LIKE_CONSTANT（含 now()）
    bad_action = ActionTypeDef(
        api_name="verify-work-order",
        display_name="核验工单",
        parameters={"workOrder": ActionParameterDef(display_name="工单", data_type="objectReference<WorkOrder>")},
        submission_criteria=[
            SubmissionCriterion(
                criterion_id="badNow",
                failure_message="错误包裹 now()",
                condition=Comparison(left="param.workOrder.status", op="eq", right=Const(const="now()")),
                evidence_items=[EvidenceItem(evidence_ids=["S1"])],
            )
        ],
        tool_binding=ToolBindingDef(tool_name="verify_work_order", parameter_bindings={"workOrder": "work_order_id"}),
    )
    suite.ws.ontology.action_types.append(bad_action)
    lint_report = lint_ontology(suite.ws.ontology, tool_signatures=suite.ws.tool_signatures)
    assert any(d.get("code") == "PATH_LIKE_CONSTANT" for d in lint_report["diagnostics"])

    # 修复成裸路径后可正常通过护栏提交
    suite.ws.ontology.action_types.clear()
    ok_res = suite.upsert_action_type(
        api_name="verify-work-order",
        display_name="核验工单",
        parameters={
            "workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>", "required": True},
        },
        submission_criteria=[
            {
                "criterionId": "goodSessionPath",
                "failureMessage": "正确裸路径",
                "condition": {
                    "left": "param.workOrder.requesterId",
                    "op": "eq",
                    "right": "session.authenticatedUserId",
                },
                "evidenceItems": [{"evidenceIds": ["S1"]}],
            }
        ],
        tool_binding={"toolName": "verify_work_order", "parameterBindings": {"workOrder": "work_order_id"}},
        evidence_ids=["S1"],
    )
    assert ok_res["ok"] is True


def test_guard_bare_object_ref_path_binary_only_and_unary_preserved() -> None:
    suite = _build_domain_suite()
    suite.ws.tool_signatures.append(
        {
            "name": "close_work_order",
            "actionApiName": "close-work-order",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
        }
    )

    # 二元比较中的 2 段裸实体引用触发 BARE_OBJECT_REF_PATH
    with pytest.raises(GuardRejected) as bin_exc:
        suite.upsert_action_type(
            api_name="close-work-order",
            display_name="关闭工单",
            parameters={"workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>"}},
            submission_criteria=[
                {
                    "criterionId": "bareBinary",
                    "failureMessage": "裸实体引用比较",
                    "condition": {"left": "param.workOrder", "op": "eq", "right": {"const": "wo_1"}},
                    "evidenceItems": [{"evidenceIds": ["S1"]}],
                }
            ],
            tool_binding={"toolName": "close_work_order", "parameterBindings": {"workOrder": "work_order_id"}},
            evidence_ids=["S1"],
        )
    assert any(d["code"] == "BARE_OBJECT_REF_PATH" for d in bin_exc.value.diagnostics)

    # 一元 non_empty 仍由 PSEUDO_PREDICATE 处理，不误报 BARE_OBJECT_REF_PATH
    with pytest.raises(GuardRejected) as unary_exc:
        suite.upsert_action_type(
            api_name="close-work-order",
            display_name="关闭工单",
            parameters={"workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>"}},
            submission_criteria=[
                {
                    "criterionId": "unaryNonEmpty",
                    "failureMessage": "伪谓词非空校验",
                    "condition": {"left": "param.workOrder", "op": "non_empty"},
                    "evidenceItems": [{"evidenceIds": ["S1"]}],
                }
            ],
            tool_binding={"toolName": "close_work_order", "parameterBindings": {"workOrder": "work_order_id"}},
            evidence_ids=["S1"],
        )
    codes = {d["code"] for d in unary_exc.value.diagnostics}
    assert "PSEUDO_PREDICATE" in codes
    assert "BARE_OBJECT_REF_PATH" not in codes


def test_guard_entity_ref_not_promoted_and_promotion_pass() -> None:
    suite = _build_domain_suite()

    # 1. scalar string + array<string> 退化主键绑定到有状态实体 -> ENTITY_REF_NOT_PROMOTED
    with pytest.raises(GuardRejected) as exc_info:
        suite.upsert_action_type(
            api_name="replace-work-order-parts",
            display_name="替换工单备件",
            parameters={
                "workOrderId": {"displayName": "工单ID", "dataType": "string", "required": True},
                "oldPartIds": {"displayName": "旧备件ID列表", "dataType": "array<string>", "required": True},
                "newPartIds": {"displayName": "新备件ID列表", "dataType": "array<string>", "required": True},
            },
            submission_criteria=[],
            tool_binding={
                "toolName": "replace_work_order_parts",
                "parameterBindings": {
                    "workOrderId": "work_order_id",
                    "oldPartIds": "old_part_ids",
                    "newPartIds": "new_part_ids",
                },
            },
            evidence_ids=["S2"],
        )
    promoted_diags = [d for d in exc_info.value.diagnostics if d["code"] == "ENTITY_REF_NOT_PROMOTED"]
    assert {d["details"]["param"] for d in promoted_diags} == {"workOrderId", "oldPartIds", "newPartIds"}

    # 2. 提升为单值 objectReference 后通过，且可用单步比较规则
    res = suite.upsert_action_type(
        api_name="replace-work-order-parts",
        display_name="替换工单备件",
        parameters={
            "workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>", "required": True},
            "oldPart": {"displayName": "旧备件", "dataType": "objectReference<SparePart>", "required": True},
            "newPart": {"displayName": "新备件", "dataType": "objectReference<SparePart>", "required": True},
        },
        submission_criteria=[
            {
                "criterionId": "sameModel",
                "failureMessage": "新旧备件必须属于同一设备型号",
                "condition": {"left": "param.newPart.modelId", "op": "eq", "right": "param.oldPart.modelId"},
                "evidenceItems": [{"evidenceIds": ["S2"]}],
            }
        ],
        tool_binding={
            "toolName": "replace_work_order_parts",
            "parameterBindings": {
                "workOrder": "work_order_id",
                "oldPart": "old_part_ids",
                "newPart": "new_part_ids",
            },
        },
        evidence_ids=["S2"],
    )
    assert res["ok"] is True

    # 3. create-spare-part 创建 SparePart 不触发 ENTITY_REF_NOT_PROMOTED，孤立单主键实体 IsolatedTag 也不触发
    suite.ws.tool_signatures.append(
        {
            "name": "tag_action",
            "actionApiName": "tag-action",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "tag_id", "type": "str"}],
        }
    )
    res_create = suite.upsert_action_type(
        api_name="create-spare-part",
        display_name="新建备件",
        parameters={
            "partId": {"displayName": "备件编号", "dataType": "string"},
            "modelId": {"displayName": "型号编号", "dataType": "string"},
        },
        submission_criteria=[],
        tool_binding={
            "toolName": "create_spare_part",
            "parameterBindings": {"partId": "part_id", "modelId": "model_id"},
        },
        evidence_ids=["S2"],
    )
    assert res_create["ok"] is True
    res_tag = suite.upsert_action_type(
        api_name="tag-action",
        display_name="标记动作",
        parameters={"tagId": {"displayName": "标签", "dataType": "string"}},
        submission_criteria=[],
        tool_binding={"toolName": "tag_action", "parameterBindings": {"tagId": "tag_id"}},
        evidence_ids=["S1"],
    )
    assert res_tag["ok"] is True


@pytest.mark.anyio
async def test_induce_schema_fault_tolerance_and_legacy_db_meta_migration(tmp_path: Path) -> None:
    # 1. 验证不含 meta_json 列的旧数据库自动迁移与默认值
    legacy_db = tmp_path / "legacy_p6.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            ontology_json TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            tools_json TEXT NOT NULL,
            files_json TEXT NOT NULL,
            verb_plan_json TEXT NOT NULL DEFAULT '[]',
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
    conn.execute(
        "INSERT INTO projects(project_id, title, ontology_json, segments_json, tools_json, files_json, verb_plan_json, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "proj-legacy",
            "旧库项目",
            json.dumps({"apiName": "legacy-ont", "displayName": "旧本体"}),
            "[]",
            "[]",
            "[]",
            "[]",
            "2026-12-01T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()

    store = ProjectMemoryStore(legacy_db)
    ws = store.get_project("proj-legacy")
    assert ws is not None
    assert ws.principal_object_type is None
    assert ws.require_write_confirmation is True

    # 2. 验证 induce_schema_from_verb_plan + apply_induced_schema 容错落盘与 extra 键清洗
    ws.segments = [Segment("S1", "申请人只能操作名下工单，写操作需用户确认。")]
    ws.tool_signatures = [
        {
            "name": "close_work_order",
            "actionApiName": "close-work-order",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
        },
        {
            "name": "get_work_order_details",
            "actionApiName": "get-work-order-details",
            "kind": "read",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
        },
    ]
    ws.verb_plan = build_verb_plan_skeleton(ws.tool_signatures)
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))

    async def fake_induce_llm(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        payload = {
            "principalObjectType": "Requester",
            "requireWriteConfirmation": True,
            "objectTypes": [
                {
                    "apiName": "Requester",
                    "displayName": "申请人",
                    "primaryKey": "requesterId",
                    # 故意漏写主键属性，测试自动补全；并注入 extra 字段 inducedBy 测试清洗
                    "properties": {
                        "fullName": {"displayName": "姓名", "dataType": "string", "inducedBy": "get_work_order_details"},
                    },
                    "evidenceIds": ["S1", "S999"],
                },
                {
                    "apiName": "WorkOrder",
                    "displayName": "工单",
                    "primaryKey": "workOrderId",
                    "properties": {
                        "workOrderId": {"displayName": "工单编号", "dataType": "string", "required": True},
                        "status": {"displayName": "状态", "dataType": "string", "enum": ["pending", "closed"]},
                    },
                    "evidenceIds": ["S1"],
                },
            ],
            "linkTypes": [
                {
                    "apiName": "requesterWorkOrders",
                    "displayName": "申请人名下工单",
                    "sourceObjectType": "Requester",
                    "targetObjectType": "WorkOrder",
                    "cardinality": "ONE_TO_MANY",
                    "forwardName": "workOrders",
                    "reverseName": "requester",
                    # 故意未在 WorkOrder.properties 中预写 requesterId，验证自动补外键
                    "foreignKeyProperty": "requesterId",
                    "evidenceIds": ["S1"],
                }
            ],
            "readOnlyAnchors": [
                {
                    "toolName": "get_work_order_details",
                    "objectType": "WorkOrder",
                    "lookupProperties": ["workOrderId", "nonExistentFilter"],
                    "returnedProperties": ["missingReturnedProp"],
                    "evidenceIds": ["S1", "S404"],
                }
            ],
        }
        return {"content": json.dumps(payload, ensure_ascii=False), "usage": {"prompt_tokens": 20, "completion_tokens": 10}}

    induced, induce_report = await induce_schema_from_verb_plan(
        ws.verb_plan, ws.tool_signatures, ws.segments, suite.retriever, fake_induce_llm
    )
    assert induce_report["ok"] is True
    apply_report = apply_induced_schema(suite, induced)
    assert apply_report["objectTypesCount"] == 2
    assert apply_report["linkTypesCount"] == 1
    assert apply_report["readOnlyAnchorsCount"] == 1

    reloaded = store.get_project("proj-legacy")
    assert reloaded is not None
    assert reloaded.principal_object_type == "Requester"
    assert reloaded.require_write_confirmation is True
    req_ot = reloaded.ontology.object_type("Requester")
    wo_ot = reloaded.ontology.object_type("WorkOrder")
    assert req_ot is not None and "requesterId" in req_ot.properties
    assert wo_ot is not None and "requesterId" in wo_ot.properties
    assert len(reloaded.ontology.read_only_anchors) == 1
    anchor = reloaded.ontology.read_only_anchors[0]
    assert anchor.lookup_properties == ["workOrderId"]
    assert anchor.returned_properties == ["workOrderId"]
    assert anchor.evidence_items[0].evidence_ids == ["S1"]


@pytest.mark.anyio
async def test_cold_start_run_verb_plan_pipeline_and_left_const_ownership() -> None:
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("冷启动工单")
    ws.segments = [
        Segment("S1", "操作前须校验 session.authenticatedUserId 匹配申请人，且需获得用户确认（session.userConfirmed）。"),
        Segment("S2", "仅 pending 状态工单允许取消。"),
        Segment("S3", "经费凭证可修改，新凭证需不同且归属本人。"),
    ]
    ws.tool_signatures = [
        {
            "name": "cancel_work_order",
            "actionApiName": "cancel-work-order",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
            "summary": "取消待处理工单",
        },
        {
            "name": "get_work_order_details",
            "actionApiName": "get-work-order-details",
            "kind": "read",
            "kindSource": "explicit",
            "parameters": [{"name": "work_order_id", "type": "str"}],
            "summary": "获取工单详情",
        },
    ]
    store.save_project(ws)

    recorded_calls: list[dict[str, Any]] = []

    async def fake_complete(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        call_idx = len(recorded_calls) + 1
        recorded_calls.append({"messages": messages, "tools": tools})
        sys_text = messages[0]["content"]
        # 调用 1：01-verbs 补全（验证 user 消息带上了只读工具摘要）
        if "Verb-First Action Planner" in sys_text:
            assert "get_work_order_details" in messages[1]["content"]
            return {
                "content": json.dumps(
                    {
                        "verbFrames": [
                            {
                                "actionApiName": "cancel-work-order",
                                "formalPreconditions": [
                                    {
                                        "summary": "工单处于 pending 状态",
                                        "referencedPaths": ["param.workOrder.status"],
                                        "evidenceIds": ["S2"],
                                    }
                                ],
                                "unformalizedPreconditions": [],
                                "stateEffects": [{"target": "WorkOrder", "writes": ["status"], "evidenceIds": ["S2"]}],
                                "evidenceIds": ["S1", "S2"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            }
        # 调用 2：02-induce 反向模式诱导
        if "Stage 02-induce" in sys_text:
            return {
                "content": json.dumps(
                    {
                        "principalObjectType": "Requester",
                        "requireWriteConfirmation": True,
                        "objectTypes": [
                            {
                                "apiName": "Requester",
                                "displayName": "申请人",
                                "primaryKey": "requesterId",
                                "properties": {
                                    "requesterId": {"displayName": "申请人编号", "dataType": "string", "required": True}
                                },
                                "evidenceIds": ["S1"],
                            },
                            {
                                "apiName": "WorkOrder",
                                "displayName": "工单",
                                "primaryKey": "workOrderId",
                                "properties": {
                                    "workOrderId": {"displayName": "工单编号", "dataType": "string", "required": True},
                                    "requesterId": {"displayName": "申请人编号", "dataType": "string", "required": True},
                                    "status": {"displayName": "状态", "dataType": "string", "required": True},
                                },
                                "evidenceIds": ["S2"],
                            },
                        ],
                        "linkTypes": [
                            {
                                "apiName": "requesterWorkOrders",
                                "displayName": "申请人名下工单",
                                "sourceObjectType": "Requester",
                                "targetObjectType": "WorkOrder",
                                "cardinality": "ONE_TO_MANY",
                                "forwardName": "workOrders",
                                "reverseName": "requester",
                                "foreignKeyProperty": "requesterId",
                                "evidenceIds": ["S1"],
                            }
                        ],
                        "readOnlyAnchors": [
                            {
                                "toolName": "get_work_order_details",
                                "objectType": "WorkOrder",
                                "lookupProperties": ["workOrderId"],
                                "returnedProperties": ["workOrderId", "requesterId", "status"],
                                "evidenceIds": ["S2"],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                "usage": {"prompt_tokens": 120, "completion_tokens": 50},
            }

        # 调用 3+：子循环执行（断言 5 工具白名单、实体表预注入位置、左侧 const 写确认不重复注入）
        assert tools is not None
        seen_names = {t["function"]["name"] for t in tools}
        assert seen_names == _SUBLOOP_ALLOWED_TOOLS
        user_msg = messages[1]["content"]
        assert "【当前实体属性与关系表" in user_msg
        assert user_msg.index("【当前实体属性与关系表") < user_msg.index("【当前待处理动作清单条目】")

        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{call_idx}",
                        "type": "function",
                        "function": {
                            "name": "upsert_action_type",
                            "arguments": json.dumps(
                                {
                                    "api_name": "cancel-work-order",
                                    "display_name": "取消工单",
                                    "parameters": {
                                        "workOrder": {
                                            "displayName": "工单",
                                            "dataType": "objectReference<WorkOrder>",
                                            "required": True,
                                        }
                                    },
                                    "submission_criteria": [
                                        {
                                            "criterionId": "pendingOnly",
                                            "failureMessage": "仅 pending 可取消",
                                            "condition": {
                                                "left": "param.workOrder.status",
                                                "op": "eq",
                                                "right": {"const": "pending"},
                                            },
                                            "evidenceItems": [{"evidenceIds": ["S2"]}],
                                        },
                                        {
                                            "criterionId": "leftConstConfirm",
                                            "failureMessage": "写前确认（故意把 true 放在左侧）",
                                            "condition": {
                                                "left": {"const": True},
                                                "op": "eq",
                                                "right": "session.userConfirmed",
                                            },
                                            "evidenceItems": [{"evidenceIds": ["S1"]}],
                                        },
                                    ],
                                    "tool_binding": {
                                        "toolName": "cancel_work_order",
                                        "parameterBindings": {"workOrder": "work_order_id"},
                                    },
                                    "evidence_ids": ["S1", "S2"],
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 30},
            }
        return {"content": "cancel-work-order 已提交完成。", "tool_calls": [], "usage": {"prompt_tokens": 40, "completion_tokens": 10}}

    service = OntologyBuilderAgentService(store, complete_fn=fake_complete)
    res = await service.run_verb_plan(ws.project_id)

    assert len(recorded_calls) == 4
    assert res["schemaInductionReport"]["apply"]["objectTypesCount"] == 2
    assert res["calibrationReport"]["ownershipGraph"]["principalObjectType"] == "Requester"
    assert res["tokenUsage"] == {"promptTokens": 340, "completionTokens": 130, "totalTokens": 470}
    assert res["lintReport"]["errors"] == []

    # 验证左侧 const 写法下 _has_eq 正确识别，未重复注入第二条 userConfirmed 规则，且成功注入归属隔离规则
    final_ws = store.get_project(ws.project_id)
    assert final_ws is not None
    action = final_ws.ontology.action_type("cancel-work-order")
    assert action is not None
    combined = AllCondition(all=[sc.condition for sc in action.submission_criteria])
    assert _has_eq(combined, "session.userConfirmed", const_val=True) is True
    assert _has_eq(combined, "session.authenticatedUserId", "param.workOrder.requesterId") is True
    confirm_count = sum(1 for sc in action.submission_criteria if _has_eq(sc.condition, "session.userConfirmed", const_val=True))
    assert confirm_count == 1


def test_dispatch_validation_error_translates_cmp_and_criterion_id_hints() -> None:
    """dispatch 遇到 condition.cmp 或非法 criterionId 时，应附带直白纠错提示防止模型反复套 cmp。"""
    suite = _build_domain_suite()
    ok, res = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "replace-work-order-parts",
            "display_name": "替换工单备件",
            "parameters": {
                "workOrder": {"displayName": "工单", "dataType": "objectReference<WorkOrder>"},
            },
            "submission_criteria": [
                {
                    "criterionId": "order-status-pending",
                    "condition": {
                        "cmp": {
                            "left": "param.workOrder.status",
                            "op": "eq",
                            "right": {"const": "OPEN"},
                        }
                    },
                    "failureMessage": "工单未处于 OPEN 状态",
                }
            ],
        },
    )
    assert ok is False
    assert "严禁外层套" in res["error"]
    assert "camelCase" in res["error"]
