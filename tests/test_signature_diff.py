"""P6 工具签名增量对比、动作清单状态同步与 Lint 告警单元测试。"""
from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from ontology_builder.context.manager import BuilderContextManager
from ontology_builder.core.ir import ObjectTypeDef, Ontology, PropertyDef
from ontology_builder.core.signature_diff import diff_tool_signatures
from ontology_builder.core.validator import lint_ontology
from ontology_builder.core.verb_plan import VerbPlanItem
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever
from ontology_builder.tools.registry import OntologyToolSuite
from ontology_builder.web.app import create_app


def _setup_initial_project(app: Any) -> tuple[TestClient, ProjectMemoryStore, str]:
    client = TestClient(app)
    store: ProjectMemoryStore = app.state.store
    pid = client.post("/api/projects").json()["projectId"]

    # 初次上传两个写工具签名
    init_tools = {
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
                "name": "modify_pending_order_payment",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "payment_method_id", "type": "str"},
                ],
                "returnType": "dict",
            },
        ],
        "readTools": [],
    }
    up = client.post(
        f"/api/projects/{pid}/upload",
        files=[("files", ("tools.json", json.dumps(init_tools).encode("utf-8"), "application/json"))],
    )
    assert up.status_code == 200

    # 建立实体 + 1 个已完成的动作，以及对应的非空动作清单
    ws = store.get_project(pid)
    assert ws is not None
    ws.ontology = Ontology(
        api_name="diff-ont",
        display_name="签名对比测试本体",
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
    suite.plan_actions_from_verbs()
    ok, _ = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消待发货订单",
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
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {"order": "order_id", "reason": "reason"},
            },
        },
    )
    assert ok is True
    return client, store, pid


def test_diff_tool_signatures_incremental_and_replace_all() -> None:
    """验证 diff_tool_signatures 的增量模式与 replace_all=True 全量模式。"""
    old = [
        {
            "name": "cancel_order",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "order_id", "type": "str"}, {"name": "legacy_flag", "type": "bool"}],
        },
        {
            "name": "old_removed_tool",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "id", "type": "str"}],
        },
    ]
    new = [
        {
            "name": "cancel_order",
            "kind": "read",
            "kindSource": "explicit",
            "parameters": [{"name": "order_id", "type": "int"}, {"name": "note", "type": "str"}],
        },
        {
            "name": "new_added_tool",
            "kind": "write",
            "kindSource": "explicit",
            "parameters": [{"name": "x", "type": "str"}],
        },
    ]

    inc_diff = diff_tool_signatures(old, new, replace_all=False)
    assert inc_diff["addedTools"] == ["new_added_tool"]
    assert inc_diff["removedTools"] == []
    assert len(inc_diff["changedTools"]) == 1
    chg = inc_diff["changedTools"][0]
    assert chg["name"] == "cancel_order"
    assert chg["addedParams"] == ["note"]
    assert chg["removedParams"] == ["legacy_flag"]
    assert chg["typeChanged"] == [{"param": "order_id", "old": "str", "new": "int"}]
    assert chg["kindChanged"] == {"old": "write", "new": "read"}

    full_diff = diff_tool_signatures(old, new, replace_all=True)
    assert full_diff["removedTools"] == ["old_removed_tool"]


def test_upload_added_write_tool_adds_pending_item_to_nonempty_plan() -> None:
    """已有非空清单时上传新增写工具 -> 清单新增 pending 条目，且已有动作不被改动。"""
    app = create_app(db_path=":memory:")
    client, store, pid = _setup_initial_project(app)

    new_only = {
        "writeTools": [
            {
                "name": "modify_user_address",
                "parameters": [{"name": "user_id", "type": "str"}, {"name": "city", "type": "str"}],
                "returnType": "dict",
            }
        ]
    }
    resp = client.post(
        f"/api/projects/{pid}/upload",
        files=[("files", ("more_tools.json", json.dumps(new_only).encode("utf-8"), "application/json"))],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["signatureDiff"]["addedTools"] == ["modify_user_address"]
    assert body["signatureDiff"]["removedTools"] == []
    assert body["totalTools"] == 3

    reloaded = store.get_project(pid)
    assert reloaded is not None
    by_api = {it.action_api_name: it for it in reloaded.verb_plan}
    assert "modify-user-address" in by_api
    assert by_api["modify-user-address"].status == "pending"
    # 原有已完成条目和已有动作均保持不变
    assert by_api["cancel-pending-order"].status == "done"
    assert reloaded.ontology.action_type("cancel-pending-order") is not None


def test_upload_param_added_marks_needs_review_and_lint_binding_outdated() -> None:
    """参数增加后重新上传 -> 清单对应条目 status='needs_review'，Lint 报 BINDING_OUTDATED，且已有动作不被自动修改。"""
    app = create_app(db_path=":memory:")
    client, store, pid = _setup_initial_project(app)

    before_ws = store.get_project(pid)
    assert before_ws is not None
    before_action = before_ws.ontology.action_type("cancel-pending-order")
    assert before_action is not None

    updated_cancel = {
        "writeTools": [
            {
                "name": "cancel_pending_order",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "reason", "type": "str"},
                    {"name": "notify_customer", "type": "bool"},
                ],
                "returnType": "dict",
            }
        ]
    }
    resp = client.post(
        f"/api/projects/{pid}/upload",
        files=[("files", ("cancel_v2.json", json.dumps(updated_cancel).encode("utf-8"), "application/json"))],
    )
    assert resp.status_code == 200
    diff = resp.json()["signatureDiff"]
    assert diff["changedTools"][0]["name"] == "cancel_pending_order"
    assert diff["changedTools"][0]["addedParams"] == ["notify_customer"]

    reloaded = store.get_project(pid)
    assert reloaded is not None
    vp_item = next(it for it in reloaded.verb_plan if it.action_api_name == "cancel-pending-order")
    assert vp_item.status == "needs_review"
    assert "notify_customer" in vp_item.last_error
    assert [p.name for p in vp_item.parameters] == ["order_id", "reason", "notify_customer"]

    # 已有 ActionType 绝不被自动删除或改写
    after_action = reloaded.ontology.action_type("cancel-pending-order")
    assert after_action is not None
    assert after_action.model_dump() == before_action.model_dump()

    # Lint 报出 BINDING_OUTDATED warning
    rep = lint_ontology(reloaded.ontology, tool_signatures=reloaded.tool_signatures)
    outdated = [d for d in rep["diagnostics"] if d["code"] == "BINDING_OUTDATED"]
    assert len(outdated) == 1
    assert outdated[0]["severity"] == "warning"
    assert outdated[0]["action"] == "cancel-pending-order"
    assert any("BINDING_OUTDATED" in w for w in rep["warnings"])


def test_upload_replace_all_marks_orphaned_and_lint_orphaned_action() -> None:
    """replaceAll=false 不标记删除；replaceAll=true 且删除工具 -> 条目 orphaned、Lint 报 ORPHANED_ACTION，且不删除 ActionType。"""
    app = create_app(db_path=":memory:")
    client, store, pid = _setup_initial_project(app)

    replacement_only = {
        "writeTools": [
            {
                "name": "modify_pending_order_payment",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "payment_method_id", "type": "str"},
                ],
                "returnType": "dict",
            }
        ]
    }

    # 1) replaceAll 缺省（false）时，不将旧工具 cancel_pending_order 标为删除
    resp_inc = client.post(
        f"/api/projects/{pid}/upload",
        files=[("files", ("partial.json", json.dumps(replacement_only).encode("utf-8"), "application/json"))],
    )
    assert resp_inc.status_code == 200
    assert resp_inc.json()["signatureDiff"]["removedTools"] == []
    ws_inc = store.get_project(pid)
    assert ws_inc is not None
    assert next(it for it in ws_inc.verb_plan if it.action_api_name == "cancel-pending-order").status == "done"

    # 2) replaceAll=true 时，标记 removedTools 且清单条目变成 orphaned，但不删除已建好的 ActionType
    resp_full = client.post(
        f"/api/projects/{pid}/upload?replaceAll=true",
        files=[("files", ("full.json", json.dumps(replacement_only).encode("utf-8"), "application/json"))],
    )
    assert resp_full.status_code == 200
    assert resp_full.json()["signatureDiff"]["removedTools"] == ["cancel_pending_order"]
    assert resp_full.json()["totalTools"] == 1

    ws_full = store.get_project(pid)
    assert ws_full is not None
    vp_cancel = next(it for it in ws_full.verb_plan if it.action_api_name == "cancel-pending-order")
    assert vp_cancel.status == "orphaned"
    # 已有 ActionType 仍然完整保留
    assert ws_full.ontology.action_type("cancel-pending-order") is not None

    # Lint 报出 ORPHANED_ACTION warning
    rep = lint_ontology(ws_full.ontology, tool_signatures=ws_full.tool_signatures)
    orphans = [d for d in rep["diagnostics"] if d["code"] == "ORPHANED_ACTION"]
    assert len(orphans) == 1
    assert orphans[0]["severity"] == "warning"
    assert orphans[0]["action"] == "cancel-pending-order"
    assert any("ORPHANED_ACTION" in w for w in rep["warnings"])


def test_system_context_displays_orphaned_and_needs_review_status() -> None:
    """系统上下文的动作清单摘要自然体现 orphaned 与 needs_review 状态及变更原因。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Context Diff Status")
    ws.verb_plan = [
        VerbPlanItem(
            action_api_name="cancel-pending-order",
            tool_name="cancel_pending_order",
            status="orphaned",
            last_error="工具已移除",
        ),
        VerbPlanItem(
            action_api_name="modify-order",
            tool_name="modify_order",
            status="needs_review",
            last_error="新增参数 ['note']",
        ),
    ]
    ctx = BuilderContextManager(store).build_system_context(ws)
    assert "cancel-pending-order [orphaned]" in ctx
    assert "modify-order [needs_review]" in ctx
    assert "新增参数 ['note']" in ctx
