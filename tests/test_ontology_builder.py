"""Layered Unit & Integration Tests for Lightweight OntologyBuilder Agent (Native ReAct Loop)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService
from ontology_builder.core.ir import (
    ActionParameterDef,
    ActionTypeDef,
    Comparison,
    Const,
    LinkTypeDef,
    NotCondition,
    ObjectTypeDef,
    Ontology,
    PropertyDef,
    SubmissionCriterion,
)
from ontology_builder.core.ownership import calibrate_ontology_ownership
from ontology_builder.core.sandbox import SandboxEngine
from ontology_builder.core.validator import lint_ontology
from ontology_builder.harness.evaluator import evaluate_ontology_quality
from ontology_builder.harness.guards import EvidenceProvenanceGuard, LoopDetector, MonotonicDriftGuard
from ontology_builder.mcp.server import create_builder_mcp_server
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.retrieval.ingest import parse_python_tool_signatures
from ontology_builder.tools.registry import OntologyToolSuite
from ontology_builder.web.app import create_app


def test_python_ast_ingestion_and_hybrid_rrf_retrieval():
    py_code = '''
class OrderTools:
    def cancel_order(self, order_id: str, *, reason: str = "") -> dict:
        """Cancel a pending order."""
        def _inner_helper(x: int) -> int:
            return x
        return {}
'''
    sigs = parse_python_tool_signatures(py_code, filename="shop_tools.py")
    assert len(sigs["tools"]) == 1
    assert sigs["tools"][0]["name"] == "cancel_order"
    assert sigs["tools"][0]["actionApiName"] == "cancel-order"
    assert [p["name"] for p in sigs["tools"][0]["parameters"]] == ["order_id", "reason"]

    segs = [
        Segment("S1", "用户身份隔离：仅允许操作本人名下的订单。", "sop.md"),
        Segment("S2", "取消待发货订单需要提供取消原因并获用户确认。", "sop.md"),
        Segment("S3", "商品库存不足时禁止更换规格。", "sop.md"),
    ]

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0 if "取消" in t else 0.0, 1.0 if "库存" in t else 0.0, 1.0 if "隔离" in t else 0.0] for t in texts]

    retriever = HybridSegmentRetriever(segs, embed_fn=fake_embed)
    assert retriever.mode == "hybrid_bm25_embedding_rrf"
    res = retriever.retrieve("取消订单", top_k=2)
    assert res["mode"] == "hybrid_bm25_embedding_rrf"
    assert res["results"][0]["segmentId"] == "S2"


def test_core_lint_ownership_calibration_and_sandbox():
    ont = Ontology(
        api_name="retail-ops",
        display_name="零售运维本体",
        object_types=[
            ObjectTypeDef(
                api_name="User",
                display_name="用户",
                primary_key="userId",
                properties={"userId": PropertyDef(display_name="用户ID", required=True)},
            ),
            ObjectTypeDef(
                api_name="Order",
                display_name="订单",
                primary_key="orderId",
                properties={
                    "orderId": PropertyDef(display_name="订单号", required=True),
                    "userId": PropertyDef(display_name="用户ID", required=True),
                    "status": PropertyDef(display_name="状态", required=True),
                },
            ),
        ],
        link_types=[
            LinkTypeDef(
                api_name="userOrders",
                display_name="用户订单",
                source_object_type="User",
                target_object_type="Order",
                cardinality="ONE_TO_MANY",
                forward_name="orders",
                reverse_name="user",
                foreign_key_property="userId",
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
            )
        ],
    )
    assert lint_ontology(ont)["valid"] is True

    cal_ont, cal_rep = calibrate_ontology_ownership(ont, "User", require_write_confirmation=True)
    assert cal_rep["injectedCount"] == 2

    quality = evaluate_ontology_quality(cal_ont)
    assert quality["valid"] is True
    assert quality["ownershipMountRate"] == 1.0
    assert quality["schemaBloatRate"] == 0.0

    sb = SandboxEngine(cal_ont)
    sb.load_seed(
        {
            "User": [{"userId": "u1"}, {"userId": "u2"}],
            "Order": [{"orderId": "O1", "userId": "u2", "status": "pending"}],
        }
    )
    blocked = sb.validate_action("cancel-order", {"order": "O1"}, {"authenticatedUserId": "u1", "userConfirmed": True})
    assert blocked["allowed"] is False
    allowed = sb.validate_action("cancel-order", {"order": "O1"}, {"authenticatedUserId": "u2", "userConfirmed": True})
    assert allowed["allowed"] is True
    sb.close()


def test_one_to_one_forward_navigation_and_negated_ownership_guard():
    ont = Ontology(
        api_name="invoice-ont",
        display_name="发票校验本体",
        object_types=[
            ObjectTypeDef(
                api_name="Account",
                display_name="账户",
                primary_key="accountId",
                properties={
                    "accountId": PropertyDef(display_name="账户ID", data_type="integer", required=True),
                    "tags": PropertyDef(display_name="标签", data_type="string", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="Invoice",
                display_name="发票",
                primary_key="invoiceId",
                properties={
                    "invoiceId": PropertyDef(display_name="发票ID", data_type="integer", required=True),
                    "accountId": PropertyDef(display_name="账户外键", data_type="integer", required=True),
                    "createdAt": PropertyDef(display_name="创建时间", data_type="timestamp", required=True),
                },
            ),
        ],
        link_types=[
            LinkTypeDef(
                api_name="accountPrimaryInvoice",
                display_name="账户主发票",
                source_object_type="Account",
                target_object_type="Invoice",
                cardinality="ONE_TO_ONE",
                forward_name="primaryInvoice",
                reverse_name="account",
                foreign_key_property="accountId",
            )
        ],
        action_types=[
            ActionTypeDef(
                api_name="void-invoice",
                display_name="作废发票",
                parameters={"account": ActionParameterDef(display_name="账户", data_type="objectReference<Account>")},
                submission_criteria=[
                    SubmissionCriterion(
                        criterion_id="checkForwardTimestamp",
                        condition=Comparison(left="param.account.primaryInvoice.createdAt", op="lte", right="now()"),
                        failure_message="发票时间异常",
                    ),
                    SubmissionCriterion(
                        criterion_id="checkTagsContains",
                        condition=Comparison(left="param.account.tags", op="contains", right=Const(const="VIP")),
                        failure_message="仅 VIP 账户支持作废",
                    ),
                    SubmissionCriterion(
                        criterion_id="negatedAuthIsNotOwnership",
                        condition=NotCondition(
                            **{"not": Comparison(left="session.authenticatedUserId", op="eq", right="param.account.accountId")}
                        ),
                        failure_message="非归属校验",
                    ),
                ],
            )
        ],
    )
    q = evaluate_ontology_quality(ont)
    assert q["valid"] is True
    assert q["ownershipMountRate"] == 0.0

    sb = SandboxEngine(ont)
    sb.load_seed(
        {
            "Account": [{"accountId": 1, "tags": "VIP_TIER"}],
            "Invoice": [{"invoiceId": 10, "accountId": 1, "createdAt": "2025-01-01T00:00:00Z"}],
        }
    )
    res = sb.validate_action("void-invoice", {"account": 1}, {"authenticatedUserId": 99})
    assert res["allowed"] is True
    sb.close()


def test_harness_guards_deletion_tools_and_mcp_server():
    prov = EvidenceProvenanceGuard({"S1", "S2"})
    assert prov.check(["S1"]) == (True, [])
    assert prov.check(["S1", "S99"]) == (False, ["S99"])

    loop = LoopDetector(max_identical_calls=2)
    assert loop.record_and_check("run_ontology_lint", {}) is False
    assert loop.record_and_check("run_ontology_lint", {}) is False
    assert loop.record_and_check("run_ontology_lint", {}) is True

    base = Ontology(
        api_name="demo-ont",
        display_name="Demo",
        object_types=[ObjectTypeDef(api_name="Order", display_name="Order", primary_key="orderId", properties={"orderId": PropertyDef(display_name="ID")})],
    )
    drift = MonotonicDriftGuard(base)
    empty = Ontology(api_name="demo-ont", display_name="Demo")
    assert drift.check(empty)["driftDetected"] is True

    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Test MCP")
    ws.ontology = base
    store.save_project(ws)
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    ok_del, res_del = suite.dispatch("delete_object_type", {"api_name": "Order"})
    assert ok_del and res_del["deletedObjectType"] == "Order"

    mcp = create_builder_mcp_server(suite)
    assert mcp is not None


def test_native_react_loop_with_inline_lint_self_repair():
    """Verify the lightweight Native ReAct loop catches a missing FK on exit check and self-repairs in 1 turn."""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("订单本体")
    ws.segments = [Segment("S1", "每个订单属于一名买家，仅待发货订单可取消。", "sop.md")]
    store.save_project(ws)

    scripted_responses: list[dict[str, Any]] = [
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "upsert_object_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "User",
                                "display_name": "买家",
                                "primary_key": "userId",
                                "properties": {"userId": {"displayName": "用户ID", "dataType": "string", "required": True}},
                                "evidence_ids": ["S1"],
                            }
                        ),
                    },
                },
                {
                    "id": "c2",
                    "function": {
                        "name": "upsert_object_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "Order",
                                "display_name": "订单",
                                "primary_key": "orderId",
                                "properties": {
                                    "orderId": {"displayName": "订单号", "dataType": "string", "required": True},
                                    "status": {"displayName": "状态", "dataType": "string", "required": True},
                                },
                                "evidence_ids": ["S1"],
                            }
                        ),
                    },
                },
                {
                    "id": "c3",
                    "function": {
                        "name": "upsert_link_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "userOrders",
                                "display_name": "买家订单",
                                "source_object_type": "User",
                                "target_object_type": "Order",
                                "cardinality": "ONE_TO_MANY",
                                "forward_name": "orders",
                                "reverse_name": "user",
                                "foreign_key_property": "userId",
                                "evidence_ids": ["S1"],
                            }
                        ),
                    },
                },
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
        },
        {
            "content": "初稿已完成。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 150, "completion_tokens": 20, "total_tokens": 170},
        },
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "c4",
                    "function": {
                        "name": "upsert_object_type",
                        "arguments": json.dumps(
                            {
                                "api_name": "Order",
                                "display_name": "订单",
                                "primary_key": "orderId",
                                "properties": {
                                    "orderId": {"displayName": "订单号", "dataType": "string", "required": True},
                                    "userId": {"displayName": "用户ID", "dataType": "string", "required": True},
                                    "status": {"displayName": "状态", "dataType": "string", "required": True},
                                },
                                "evidence_ids": ["S1"],
                            }
                        ),
                    },
                },
            ],
            "usage": {"prompt_tokens": 180, "completion_tokens": 50, "total_tokens": 230},
        },
        {
            "content": "已补齐 Order.userId 外键并通过静态校验。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 200, "completion_tokens": 25, "total_tokens": 225},
        },
    ]
    idx = {"i": 0}

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        step = idx["i"]
        idx["i"] += 1
        return scripted_responses[step]

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    turn = asyncio.run(svc.chat(ws.project_id, "请根据 SOP 构建订单本体"))

    assert "Order.userId" in turn.reply
    assert turn.token_usage["totalTokens"] == 805
    reloaded = store.get_project(ws.project_id)
    assert reloaded is not None
    assert lint_ontology(reloaded.ontology)["valid"] is True


def test_web_api_upload_dedup_and_export():
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    assert client.get("/").status_code == 200
    pid = client.post("/api/projects").json()["projectId"]

    up = client.post(
        f"/api/projects/{pid}/upload",
        files=[
            ("files", ("sop.md", "1. 买家只能取消本人待发货订单。\n\n2. 已发货订单不可取消。".encode("utf-8"), "text/markdown")),
            ("files", ("tools.py", b"def cancel_order(order_id: str, reason: str) -> dict:\n    return {}\n", "text/x-python")),
        ],
    )
    assert up.status_code == 200
    body = up.json()
    assert body["addedSegments"] == 2
    assert body["addedTools"] == 1

    openai_tools_json = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "cancel_order",
                    "description": "Updated signature",
                    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}}},
                },
            }
        ]
    ).encode("utf-8")
    up2 = client.post(
        f"/api/projects/{pid}/upload",
        files=[("files", ("openai_tools.json", openai_tools_json, "application/json"))],
    )
    assert up2.status_code == 200
    assert up2.json()["totalTools"] == 1

    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["segmentCount"] == 2
    assert proj["toolSignatureCount"] == 1
    assert client.get(f"/api/projects/{pid}/export").status_code == 200


def test_compact_working_messages_pins_signatures_and_compacts_tool_calls() -> None:
    from ontology_builder.agent.builder_agent import _compact_working_messages

    big_sig_payload = json.dumps({"count": 7, "tools": [{"name": f"tool_{i}", "desc": "x" * 100} for i in range(7)]})
    big_upsert_args = json.dumps({"api_name": "Order", "display_name": "订单", "properties": {"p": "y" * 500}}, ensure_ascii=False)
    big_sop_output = "S" * 500

    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "build ontology"},
        # 第 1 轮：查工具签名（必须豁免截断）
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_sig", "type": "function", "function": {"name": "get_tool_signatures", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_sig", "content": big_sig_payload},
        # 第 2 轮：早期大段 upsert 参数 + 大段工具输出（应被压缩）
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_up1", "type": "function", "function": {"name": "upsert_object_type", "arguments": big_upsert_args}}]},
        {"role": "tool", "tool_call_id": "tc_up1", "content": big_sop_output},
    ]
    # 再追加 4 轮工具调用，确保前两轮落入“早期”区间
    for i in range(4):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"tc_recent_{i}", "type": "function", "function": {"name": "upsert_object_type", "arguments": big_upsert_args}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"tc_recent_{i}", "content": big_sop_output})

    _compact_working_messages(messages, char_budget=1000)

    # 1) get_tool_signatures 返回值必须完好无损
    assert messages[3]["content"] == big_sig_payload
    # 2) 早期普通 tool 输出被截断
    assert "[已压缩早期工具输出]" in messages[5]["content"]
    # 3) 早期 assistant.tool_calls 大参数被压缩为合法 JSON 且保留 api_name
    compacted_args = json.loads(messages[4]["tool_calls"][0]["function"]["arguments"])
    assert compacted_args["_compacted"] is True
    assert compacted_args["api_name"] == "Order"
    # 4) 最近 2 轮 assistant.tool_calls 与最近 4 条 tool 输出保持完整
    assert messages[-2]["tool_calls"][0]["function"]["arguments"] == big_upsert_args
    assert messages[-1]["content"] == big_sop_output
