"""P5 只读查询锚点、未使用属性 Lint 与评估器一致性单元测试。"""
from __future__ import annotations

from typing import Any

from ontology_builder.context.manager import BuilderContextManager
from ontology_builder.core.ir import ObjectTypeDef, Ontology, PropertyDef
from ontology_builder.core.validator import lint_ontology
from ontology_builder.harness.evaluator import evaluate_ontology_quality
from ontology_builder.mcp.server import create_builder_mcp_server
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.retrieval.ingest import normalize_json_tool_signatures
from ontology_builder.tools.registry import OPENAI_TOOL_SCHEMAS, OntologyToolSuite


def _build_anchor_suite() -> tuple[ProjectMemoryStore, OntologyToolSuite]:
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("ReadOnly Anchor Test")
    ws.segments = [Segment("S1", "通过邮箱与邮编检索用户身份信息，但禁止泄露内部备注。", "sop.md")]
    ws.tool_signatures = normalize_json_tool_signatures(
        {
            "writeTools": [
                {
                    "name": "cancel_pending_order",
                    "parameters": [{"name": "order_id", "type": "str"}],
                    "returnType": "dict",
                }
            ],
            "readTools": [
                {
                    "name": "find_user_id_by_email",
                    "parameters": [{"name": "email", "type": "str"}],
                    "returnType": "str",
                },
                {
                    "name": "get_user_details",
                    "parameters": [{"name": "user_id", "type": "str"}],
                    "returnType": "dict",
                },
            ],
            "unknownTools": [
                {
                    "name": "transfer_to_human",
                    "parameters": [{"name": "summary", "type": "str"}],
                    "returnType": "str",
                }
            ],
        },
        filename="anchor_tools.json",
    )
    ws.ontology = Ontology(
        api_name="anchor-ont",
        display_name="只读锚点本体",
        object_types=[
            ObjectTypeDef(
                api_name="User",
                display_name="用户",
                primary_key="userId",
                properties={
                    "userId": PropertyDef(display_name="用户ID", required=True),
                    "email": PropertyDef(display_name="邮箱", required=True),
                    "zip": PropertyDef(display_name="邮编", required=False),
                    "unusedNote": PropertyDef(display_name="未用备注", required=False),
                },
            )
        ],
    )
    store.save_project(ws)
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    return store, suite


def test_upsert_and_delete_read_only_anchor_validation() -> None:
    """写工具不能建锚点；缺失属性返回 MISSING_PROPERTY 诊断且不自动建字段；read/unknown 可幂等更新与删除。"""
    store, suite = _build_anchor_suite()
    user_props_before = set(suite.ws.ontology.object_type("User").properties.keys())  # type: ignore[union-attr]

    # 1) write 工具被拒绝
    ok_w, res_w = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "cancel_pending_order",
            "object_type": "User",
            "lookup_properties": ["email"],
        },
    )
    assert ok_w is False
    assert res_w["guardErrors"][0]["code"] == "TOOL_IS_WRITE_ONLY"

    # 2) 不存在工具被拒绝
    ok_nf, res_nf = suite.dispatch(
        "upsert_read_only_anchor",
        {"tool_name": "nonexistent_read", "object_type": "User"},
    )
    assert ok_nf is False
    assert res_nf["guardErrors"][0]["code"] == "TOOL_NOT_FOUND"

    # 3) 不存在对象类型被拒绝
    ok_ot, res_ot = suite.dispatch(
        "upsert_read_only_anchor",
        {"tool_name": "find_user_id_by_email", "object_type": "Order"},
    )
    assert ok_ot is False
    assert res_ot["guardErrors"][0]["code"] == "OBJECT_TYPE_NOT_FOUND"

    # 4) 属性不存在返回 MISSING_PROPERTY 诊断，且含 nearMatches、不自动建字段
    ok_mp, res_mp = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["emial"],
            "returned_properties": ["userId"],
        },
    )
    assert ok_mp is False
    mp_err = res_mp["guardErrors"][0]
    assert mp_err["code"] == "MISSING_PROPERTY"
    assert mp_err["details"]["objectType"] == "User"
    assert mp_err["details"]["property"] == "emial"
    assert "email" in mp_err["details"]["nearMatches"]
    assert set(suite.ws.ontology.object_type("User").properties.keys()) == user_props_before  # type: ignore[union-attr]

    # 5) read 与 unknown 工具均可成功创建并幂等更新
    ok_1, _ = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email"],
            "returned_properties": ["userId"],
            "evidence_ids": ["S1"],
        },
    )
    assert ok_1 is True
    ok_1_upd, _ = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email", "zip"],
            "returned_properties": ["userId"],
            "evidence_ids": ["S1"],
        },
    )
    assert ok_1_upd is True
    assert len(suite.ws.ontology.read_only_anchors) == 1
    assert suite.ws.ontology.read_only_anchors[0].lookup_properties == ["email", "zip"]

    ok_unk, _ = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "transfer_to_human",
            "object_type": "User",
            "returned_properties": ["userId"],
        },
    )
    assert ok_unk is True
    assert len(suite.ws.ontology.read_only_anchors) == 2

    # 6) delete_read_only_anchor 正常删除；不存在时返回错误
    ok_del, res_del = suite.dispatch(
        "delete_read_only_anchor",
        {"tool_name": "transfer_to_human", "object_type": "User"},
    )
    assert ok_del is True
    assert res_del["deletedReadOnlyAnchor"] == {"toolName": "transfer_to_human", "objectType": "User"}
    assert len(suite.ws.ontology.read_only_anchors) == 1

    ok_del_missing, _ = suite.dispatch(
        "delete_read_only_anchor",
        {"tool_name": "transfer_to_human", "object_type": "User"},
    )
    assert ok_del_missing is False

    # 7) OPENAI_TOOL_SCHEMAS 与 FastMCP Server 暴露两工具
    schema_names = {s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS}
    assert {"upsert_read_only_anchor", "delete_read_only_anchor"} <= schema_names
    mcp = create_builder_mcp_server(suite)
    mcp_tools = set(mcp._tool_manager._tools.keys())
    assert {"upsert_read_only_anchor", "delete_read_only_anchor"} <= mcp_tools


def test_unused_property_protected_by_read_only_anchor() -> None:
    """认证查询用到的 email 被只读锚点引用时不报 UNUSED_PROPERTY；去掉锚点后报。"""
    _, suite = _build_anchor_suite()

    ok, _ = suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email"],
            "returned_properties": ["userId"],
        },
    )
    assert ok is True

    rep_with_anchor = suite.run_ontology_lint()
    assert rep_with_anchor["valid"] is True  # warning 不阻断 valid
    unused_with = {
        (d["details"]["objectType"], d["details"]["property"])
        for d in rep_with_anchor["diagnostics"]
        if d["code"] == "UNUSED_PROPERTY"
    }
    assert ("User", "email") not in unused_with
    assert ("User", "unusedNote") in unused_with
    assert ("User", "zip") in unused_with

    # 删除只读锚点后，User.email 应报 UNUSED_PROPERTY
    ok_del, _ = suite.dispatch(
        "delete_read_only_anchor",
        {"tool_name": "find_user_id_by_email", "object_type": "User"},
    )
    assert ok_del is True

    rep_without_anchor = suite.run_ontology_lint()
    unused_without = {
        (d["details"]["objectType"], d["details"]["property"])
        for d in rep_without_anchor["diagnostics"]
        if d["code"] == "UNUSED_PROPERTY"
    }
    assert ("User", "email") in unused_without


def test_read_tool_unanchored_warning() -> None:
    """未建立只读锚点的 kind=read 工具报 READ_TOOL_UNANCHORED，已锚定后消除。"""
    _, suite = _build_anchor_suite()

    rep1 = suite.run_ontology_lint()
    unanchored_1 = {d["details"]["toolName"] for d in rep1["diagnostics"] if d["code"] == "READ_TOOL_UNANCHORED"}
    assert unanchored_1 == {"find_user_id_by_email", "get_user_details"}

    suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email"],
            "returned_properties": ["userId"],
        },
    )
    rep2 = suite.run_ontology_lint()
    unanchored_2 = {d["details"]["toolName"] for d in rep2["diagnostics"] if d["code"] == "READ_TOOL_UNANCHORED"}
    assert unanchored_2 == {"get_user_details"}


def test_evaluator_and_lint_used_property_consistency() -> None:
    """evaluator 的 zombieProperties 与 lint_ontology 的 UNUSED_PROPERTY 对已使用属性的判定严格一致。"""
    _, suite = _build_anchor_suite()

    def _unused_set_from_lint() -> set[str]:
        rep = lint_ontology(suite.ws.ontology)
        return {
            f"{d['details']['objectType']}.{d['details']['property']}"
            for d in rep["diagnostics"]
            if d["code"] == "UNUSED_PROPERTY"
        }

    # 锚定前两者一致
    q_before = evaluate_ontology_quality(suite.ws.ontology)
    assert set(q_before["zombieProperties"]) == _unused_set_from_lint()
    assert "User.email" in q_before["zombieProperties"]

    # 锚定 email 和 zip 后两者仍严格一致
    suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email", "zip"],
            "returned_properties": ["userId"],
        },
    )
    q_after = evaluate_ontology_quality(suite.ws.ontology)
    assert set(q_after["zombieProperties"]) == _unused_set_from_lint()
    assert "User.email" not in q_after["zombieProperties"]
    assert "User.zip" not in q_after["zombieProperties"]
    assert q_after["zombieProperties"] == ["User.unusedNote"]
    assert q_after["readOnlyAnchorCount"] == 1


def test_system_context_displays_read_tool_anchor_status() -> None:
    """系统上下文应显示读工具总数 / 已锚定数及未锚定的读工具名。"""
    store, suite = _build_anchor_suite()
    ctx_before = BuilderContextManager(store).build_system_context(suite.ws)
    assert "读工具 2 个 / 已锚定 0 个" in ctx_before
    assert "find_user_id_by_email" in ctx_before
    assert "get_user_details" in ctx_before

    suite.dispatch(
        "upsert_read_only_anchor",
        {
            "tool_name": "find_user_id_by_email",
            "object_type": "User",
            "lookup_properties": ["email"],
            "returned_properties": ["userId"],
        },
    )
    ctx_after = BuilderContextManager(store).build_system_context(suite.ws)
    assert "读工具 2 个 / 已锚定 1 个" in ctx_after
    assert "get_user_details" in ctx_after
    assert "未锚定: ['get_user_details']" in ctx_after
