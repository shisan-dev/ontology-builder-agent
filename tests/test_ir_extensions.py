"""P1 IR 扩展与下游适配单元测试（StructuredParamBinding / UnformalizedCriterion / ReadOnlyAnchorDef）。"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService
from ontology_builder.core.ir import (
    ActionParameterDef,
    ActionTypeDef,
    Comparison,
    Const,
    ObjectTypeDef,
    Ontology,
    PropertyDef,
    ReadOnlyAnchorDef,
    StructuredParamBinding,
    SubmissionCriterion,
    ToolBindingDef,
    UnformalizedCriterion,
)
from ontology_builder.core.sandbox import SandboxEngine
from ontology_builder.core.validator import lint_ontology
from ontology_builder.harness.evaluator import evaluate_ontology_quality
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.tools.registry import OntologyToolSuite
from ontology_builder.web.app import create_app


def test_structured_param_binding_validation() -> None:
    """StructuredParamBinding 必须在 keyFields / field / extract 中严格指定恰好一项。"""
    # 零项报错
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots")

    # 两项报错
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots", key_fields=["unit_id"], field="unit_id")
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots", field="unit_id", extract="length")

    # 三项报错
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots", key_fields=["unit_id"], field="unit_id", extract="length")

    # key_fields 为空或含空白元素报错
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots", key_fields=[])
    with pytest.raises(ValidationError):
        StructuredParamBinding(tool_param="work_slots", key_fields=["unit_id", "  "])

    # 三种合法形式 + ToolBindingDef 混合字符串与结构化绑定
    b_key = StructuredParamBinding(tool_param="work_slots", key_fields=["unit_id", "slot_date"], key_separator=":")
    b_field = StructuredParamBinding(tool_param="work_slots", field="slot_date")
    b_len = StructuredParamBinding(tool_param="work_slots", extract="length")

    tb = ToolBindingDef(
        tool_name="schedule_work_slots",
        parameter_bindings={
            "order": "order_id",
            "slot": b_key,
            "slotDate": b_field,
            "slotCount": b_len,
        },
    )
    assert isinstance(tb.parameter_bindings["order"], str)
    assert isinstance(tb.parameter_bindings["slot"], StructuredParamBinding)
    assert tb.parameter_bindings["slot"].key_fields == ["unit_id", "slot_date"]


def test_upsert_persist_reload_and_export_with_new_ir_fields() -> None:
    """带结构化绑定、非形式化条款和只读锚点的动作可 upsert、持久化、重新加载并完整导出。"""
    app = create_app(db_path=":memory:")
    store: ProjectMemoryStore = app.state.store
    client = TestClient(app)

    pid = client.post("/api/projects").json()["projectId"]
    ws = store.get_project(pid)
    assert ws is not None
    ws.segments = [
        Segment("S1", "取消订单前仅待发货订单可取消。", "sop.md"),
        Segment("S2", "须在对话中确认用户真实退款意图并口头告知到账时间。", "sop.md"),
    ]
    ws.ontology = Ontology(
        api_name="retail-ops",
        display_name="零售本体",
        object_types=[
            ObjectTypeDef(
                api_name="Order",
                display_name="订单",
                primary_key="orderId",
                properties={
                    "orderId": PropertyDef(display_name="订单号", required=True),
                    "status": PropertyDef(display_name="状态", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="OrderItem",
                display_name="订单明细",
                primary_key="itemId",
                properties={
                    "itemId": PropertyDef(display_name="明细ID", required=True),
                    "orderId": PropertyDef(display_name="订单号", required=True),
                },
            ),
        ],
        read_only_anchors=[
            ReadOnlyAnchorDef(
                tool_name="get_order_details",
                object_type="Order",
                lookup_properties=["orderId"],
                returned_properties=["status"],
            )
        ],
    )
    store.save_project(ws)

    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    ok, res = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "modify-order-items",
            "display_name": "修改订单明细",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>", "required": True},
                "item": {"displayName": "订单明细", "dataType": "objectReference<OrderItem>", "required": True},
                "itemCount": {"displayName": "明细数量", "dataType": "integer", "required": False},
            },
            "submission_criteria": [
                {
                    "criterionId": "mustBePending",
                    "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                    "failureMessage": "仅待发货订单可修改",
                }
            ],
            "tool_binding": {
                "toolName": "modify_pending_order_items",
                "parameterBindings": {
                    "order": "order_id",
                    "item": {"toolParam": "items", "keyFields": ["item_id"]},
                    "itemCount": {"toolParam": "items", "extract": "length"},
                },
            },
            "evidence_ids": ["S1"],
            "unformalized_criteria": [
                {
                    "text": "须确认用户真实意图并口头告知到账时间",
                    "reason": "依赖对话口头陈述，无法用条件 DSL 表达",
                    "evidence_ids": ["S2"],
                }
            ],
        },
    )
    assert ok is True
    assert res["unformalizedCount"] == 1

    # 重新从 SQLite 加载，校验字段完整
    reloaded = store.get_project(pid)
    assert reloaded is not None
    at = reloaded.ontology.action_type("modify-order-items")
    assert at is not None
    assert at.tool_binding is not None
    assert at.tool_binding.parameter_bindings["order"] == "order_id"
    assert isinstance(at.tool_binding.parameter_bindings["item"], StructuredParamBinding)
    assert at.tool_binding.parameter_bindings["item"].key_fields == ["item_id"]
    assert isinstance(at.tool_binding.parameter_bindings["itemCount"], StructuredParamBinding)
    assert at.tool_binding.parameter_bindings["itemCount"].extract == "length"
    assert len(at.unformalized_criteria) == 1
    assert at.unformalized_criteria[0].text == "须确认用户真实意图并口头告知到账时间"
    assert at.unformalized_criteria[0].evidence_items[0].evidence_ids == ["S2"]
    assert "对话中确认" in at.unformalized_criteria[0].evidence_items[0].quote

    summary = reloaded.ontology.compact_summary()
    assert summary["actionTypes"][0]["unformalizedCount"] == 1
    assert summary["readOnlyAnchors"] == ["get_order_details -> Order"]

    # 导出 JSON 自动包含新字段
    exported = client.get(f"/api/projects/{pid}/export").json()
    assert exported["readOnlyAnchors"][0]["toolName"] == "get_order_details"
    assert exported["actionTypes"][0]["unformalizedCriteria"][0]["reason"] == "依赖对话口头陈述，无法用条件 DSL 表达"
    assert exported["actionTypes"][0]["toolBinding"]["parameterBindings"]["item"]["keyFields"] == ["item_id"]


def test_legacy_ontology_json_backward_compatibility() -> None:
    """不含 P1 新字段的旧格式 ontology JSON 必须可直接通过 Ontology.model_validate 加载。"""
    legacy_json = {
        "apiName": "legacy-ont",
        "displayName": "旧版订单本体",
        "version": 2,
        "objectTypes": [
            {
                "apiName": "Order",
                "displayName": "订单",
                "primaryKey": "orderId",
                "properties": {"orderId": {"displayName": "订单号", "dataType": "string", "required": True}},
            }
        ],
        "linkTypes": [],
        "actionTypes": [
            {
                "apiName": "cancel-order",
                "displayName": "取消订单",
                "parameters": {"order": {"displayName": "订单", "dataType": "objectReference<Order>", "required": True}},
                "submissionCriteria": [],
                "toolBinding": {
                    "toolName": "cancel_order",
                    "parameterBindings": {"order": "order_id"},
                },
            }
        ],
    }
    ont = Ontology.model_validate(legacy_json)
    assert ont.read_only_anchors == []
    at = ont.action_type("cancel-order")
    assert at is not None
    assert at.unformalized_criteria == []
    assert at.tool_binding is not None
    assert at.tool_binding.parameter_bindings["order"] == "order_id"


def test_unformalized_criteria_provenance_guard_blocks_invalid_evidence_id() -> None:
    """unformalized_criteria[*].evidence_ids 中引用不存在段落 ID 时应被 EvidenceProvenanceGuard 拦截。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("证据拦截测试")
    ws.segments = [Segment("S1", "需要人工核对用户口头说明的退货原因。", "sop.md")]
    store.save_project(ws)

    scripted: list[dict[str, Any]] = [
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_bad_ev",
                    "function": {
                        "name": "upsert_action_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "cancel-order",
                                "display_name": "取消订单",
                                "parameters": {"reason": {"displayName": "原因", "dataType": "string", "required": True}},
                                "submission_criteria": [],
                                "unformalized_criteria": [
                                    {
                                        "text": "核对用户口头退货原因",
                                        "reason": "依赖对话口头陈述",
                                        "evidence_ids": ["S99"],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        },
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_good_ev",
                    "function": {
                        "name": "upsert_action_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "cancel-order",
                                "display_name": "取消订单",
                                "parameters": {"reason": {"displayName": "原因", "dataType": "string", "required": True}},
                                "submission_criteria": [],
                                "unformalized_criteria": [
                                    {
                                        "text": "核对用户口头退货原因",
                                        "reason": "依赖对话口头陈述",
                                        "evidence_ids": ["S1"],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
        },
        {
            "content": "已修正证据编号并完成建模。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 140, "completion_tokens": 20, "total_tokens": 160},
        },
    ]
    idx = {"i": 0}

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        step = idx["i"]
        idx["i"] += 1
        return scripted[step]

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    turn = asyncio.run(svc.chat(ws.project_id, "添加 cancel-order"))

    assert turn.tool_traces[0].ok is False
    assert "EvidenceProvenanceGuard" in turn.tool_traces[0].summary
    assert "S99" in turn.tool_traces[0].summary
    assert turn.tool_traces[1].ok is True

    reloaded = store.get_project(ws.project_id)
    assert reloaded is not None
    at = reloaded.ontology.action_type("cancel-order")
    assert at is not None
    assert at.unformalized_criteria[0].evidence_items[0].evidence_ids == ["S1"]


def test_validator_lint_structured_binding_and_blank_unformalized() -> None:
    """lint_ontology 兼容结构化绑定，同时拦截未声明参数键及纯空白 unformalized_criteria。"""
    ont = Ontology(
        api_name="lint-ext",
        display_name="校验扩展",
        object_types=[
            ObjectTypeDef(
                api_name="Order",
                display_name="订单",
                primary_key="orderId",
                properties={"orderId": PropertyDef(display_name="订单号", required=True)},
            )
        ],
        action_types=[
            ActionTypeDef(
                api_name="update-order",
                display_name="更新订单",
                parameters={"order": ActionParameterDef(display_name="订单", data_type="objectReference<Order>")},
                submission_criteria=[],
                tool_binding=ToolBindingDef(
                    tool_name="update_order",
                    parameter_bindings={
                        "order": StructuredParamBinding(tool_param="order_items", key_fields=["order_id"]),
                        "ghostParam": StructuredParamBinding(tool_param="x", extract="length"),
                    },
                ),
                unformalized_criteria=[
                    UnformalizedCriterion(text="   ", reason="   "),
                ],
            )
        ],
    )
    rep = lint_ontology(ont)
    assert rep["valid"] is False
    joined = "\n".join(rep["errors"])
    assert "ghostParam" in joined
    assert "text 不能为空白" in joined
    assert "reason 不能为空白" in joined


def test_sandbox_unformalized_criteria_and_requires_human_review() -> None:
    """沙箱验证时，有非形式化条款则 requiresHumanReview=True，且 allowed 仍只由形式化规则决定。"""
    ont = Ontology(
        api_name="sb-ext",
        display_name="沙箱扩展",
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
        action_types=[
            ActionTypeDef(
                api_name="cancel-order",
                display_name="取消订单",
                parameters={"order": ActionParameterDef(display_name="订单", data_type="objectReference<Order>")},
                submission_criteria=[
                    SubmissionCriterion(
                        criterion_id="mustBePending",
                        condition=Comparison(left="param.order.status", op="eq", right=Const(const="pending")),
                        failure_message="仅 pending 订单可取消",
                    )
                ],
                unformalized_criteria=[
                    UnformalizedCriterion(text="确认客户口头同意退款政策", reason="依赖对话口头陈述"),
                ],
            ),
            ActionTypeDef(
                api_name="close-order",
                display_name="关闭订单",
                parameters={"order": ActionParameterDef(display_name="订单", data_type="objectReference<Order>")},
                submission_criteria=[],
            ),
        ],
    )
    sb = SandboxEngine(ont)
    sb.load_seed(
        {
            "Order": [
                {"orderId": "O1", "status": "pending"},
                {"orderId": "O2", "status": "shipped"},
            ]
        }
    )

    # 形式化规则放行 + 有非形式化条款 -> allowed=True, requiresHumanReview=True
    ok_res = sb.validate_action("cancel-order", {"order": "O1"}, {})
    assert ok_res["allowed"] is True
    assert ok_res["requiresHumanReview"] is True
    assert ok_res["unformalizedCriteria"] == ["确认客户口头同意退款政策"]

    # 形式化规则拦截 + 有非形式化条款 -> allowed=False, requiresHumanReview=True
    blk_res = sb.validate_action("cancel-order", {"order": "O2"}, {})
    assert blk_res["allowed"] is False
    assert blk_res["requiresHumanReview"] is True
    assert blk_res["unformalizedCriteria"] == ["确认客户口头同意退款政策"]

    # 无非形式化条款 -> requiresHumanReview=False
    clean_res = sb.validate_action("close-order", {"order": "O1"}, {})
    assert clean_res["allowed"] is True
    assert clean_res["requiresHumanReview"] is False
    assert clean_res["unformalizedCriteria"] == []
    sb.close()


def test_evaluator_new_quality_metrics() -> None:
    """evaluate_ontology_quality 应准确统计 unformalizedCriteriaCount、structuredBindingCount、readOnlyAnchorCount。"""
    ont = Ontology(
        api_name="eval-ext",
        display_name="质量统计扩展",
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
        read_only_anchors=[
            ReadOnlyAnchorDef(
                tool_name="get_order_details",
                object_type="Order",
                lookup_properties=["orderId"],
                returned_properties=["status"],
            ),
            ReadOnlyAnchorDef(
                tool_name="list_orders",
                object_type="Order",
                returned_properties=["orderId", "status"],
            ),
        ],
        action_types=[
            ActionTypeDef(
                api_name="modify-order",
                display_name="修改订单",
                parameters={
                    "order": ActionParameterDef(display_name="订单", data_type="objectReference<Order>"),
                    "count": ActionParameterDef(display_name="数量", data_type="integer"),
                },
                tool_binding=ToolBindingDef(
                    tool_name="modify_order",
                    parameter_bindings={
                        "order": StructuredParamBinding(tool_param="items", key_fields=["order_id"]),
                        "count": StructuredParamBinding(tool_param="items", extract="length"),
                    },
                ),
                unformalized_criteria=[
                    UnformalizedCriterion(text="条款1", reason="原因1"),
                    UnformalizedCriterion(text="条款2", reason="原因2"),
                ],
            )
        ],
    )
    q = evaluate_ontology_quality(ont)
    assert q["unformalizedCriteriaCount"] == 2
    assert q["structuredBindingCount"] == 2
    assert q["readOnlyAnchorCount"] == 2
