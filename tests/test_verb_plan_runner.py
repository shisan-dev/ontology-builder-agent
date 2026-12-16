"""P4 单条目独立子 ReAct 循环执行器单元测试（上下文隔离 / 局部失败不中断 / Token 汇总 / Web 接口）。"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService
from ontology_builder.core.ir import ObjectTypeDef, Ontology, PropertyDef
from ontology_builder.core.verb_plan import VerbPlanItem
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import Segment
from ontology_builder.retrieval.ingest import normalize_json_tool_signatures
from ontology_builder.web.app import create_app


def _setup_two_item_project(store: ProjectMemoryStore) -> str:
    ws = store.create_project("Runner Test")
    ws.segments = [
        Segment("S1", "仅 pending 订单支持取消，需提供原因。", "sop.md"),
        Segment("S2", "修改支付方式前订单状态须为 pending。", "sop.md"),
    ]
    ws.tool_signatures = normalize_json_tool_signatures(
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
                    "name": "modify_pending_order_payment",
                    "parameters": [
                        {"name": "order_id", "type": "str"},
                        {"name": "payment_method_id", "type": "str"},
                    ],
                    "returnType": "dict",
                },
            ],
            "readTools": [],
        },
        filename="tools.json",
    )
    ws.ontology = Ontology(
        api_name="runner-ont",
        display_name="执行器测试本体",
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
                api_name="PaymentMethod",
                display_name="支付方式",
                primary_key="paymentMethodId",
                properties={
                    "paymentMethodId": PropertyDef(display_name="支付方式ID", required=True),
                },
            ),
        ],
    )
    ws.verb_plan = [
        VerbPlanItem.model_validate(
            {
                "actionApiName": "cancel-pending-order",
                "toolName": "cancel_pending_order",
                "status": "pending",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "reason", "type": "str"},
                ],
                "formalPreconditions": [
                    {"summary": "订单必须为 pending", "referencedPaths": ["param.order.status"], "evidenceIds": ["S1"]}
                ],
                "evidenceIds": ["S1"],
            }
        ),
        VerbPlanItem.model_validate(
            {
                "actionApiName": "modify-pending-order-payment",
                "toolName": "modify_pending_order_payment",
                "status": "pending",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "payment_method_id", "type": "str"},
                ],
                "formalPreconditions": [
                    {"summary": "订单必须为 pending", "referencedPaths": ["param.order.status"], "evidenceIds": ["S2"]}
                ],
                "evidenceIds": ["S2"],
            }
        ),
    ]
    store.save_project(ws)
    return ws.project_id


def test_run_verb_plan_partial_failure_context_isolation_and_token_sum() -> None:
    """第一个条目正常完成、第二个条目抛超时异常 -> 第一个 done、第二个 failed，上下文隔离且 token 严格等于之和。"""
    store = ProjectMemoryStore(":memory:")
    pid = _setup_two_item_project(store)

    recorded_calls: list[list[dict[str, Any]]] = []
    phase_counter = {"cancel_step": 0}

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        # 深拷贝记录每步收到的 messages，便于断言上下文隔离
        recorded_calls.append(json.loads(json.dumps(messages, ensure_ascii=False)))
        user_msg = str(messages[1]["content"])

        if "cancel-pending-order" in user_msg and "modify-pending-order-payment" not in user_msg.split("【当前待处理动作清单条目】")[1].split("【关联 SOP")[0]:
            step = phase_counter["cancel_step"]
            phase_counter["cancel_step"] += 1
            if step == 0:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_cancel",
                            "type": "function",
                            "function": {
                                "name": "upsert_action_type",
                                "arguments": json.dumps(
                                    {
                                        "api_name": "cancel-pending-order",
                                        "display_name": "取消待发货订单",
                                        "parameters": {
                                            "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                                            "reason": {"displayName": "取消原因", "dataType": "string"},
                                        },
                                        "submission_criteria": [
                                            {
                                                "criterionId": "mustBePending",
                                                "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                                                "failureMessage": "仅 pending 订单可取消",
                                            }
                                        ],
                                        "tool_binding": {
                                            "toolName": "cancel_pending_order",
                                            "parameterBindings": {"order": "order_id", "reason": "reason"},
                                        },
                                        "evidence_ids": ["S1"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 40, "total_tokens": 150},
                }
            return {
                "content": "FIRST_ITEM_UNIQUE_MARKER_DONE",
                "tool_calls": [],
                "usage": {"prompt_tokens": 130, "completion_tokens": 20, "total_tokens": 150},
            }

        # 第二个条目模拟底层网络/推理超时异常
        raise TimeoutError("simulated timeout on second item")

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    res = asyncio.run(svc.run_verb_plan(pid))

    assert len(res["items"]) == 2
    first_res, second_res = res["items"]
    assert first_res["actionApiName"] == "cancel-pending-order"
    assert first_res["status"] == "done"
    assert first_res["steps"] == 2
    assert first_res["tokens"] == {"promptTokens": 240, "completionTokens": 60, "totalTokens": 300}
    assert first_res["error"] == ""

    assert second_res["actionApiName"] == "modify-pending-order-payment"
    assert second_res["status"] == "failed"
    assert "TimeoutError" in second_res["error"]
    assert second_res["tokens"] == {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0}

    # token 汇总严格等于各条目之和
    assert res["tokenUsage"]["promptTokens"] == sum(i["tokens"]["promptTokens"] for i in res["items"])
    assert res["tokenUsage"]["completionTokens"] == sum(i["tokens"]["completionTokens"] for i in res["items"])
    assert res["tokenUsage"]["totalTokens"] == sum(i["tokens"]["totalTokens"] for i in res["items"])
    assert res["tokenUsage"]["totalTokens"] == 300

    # 上下文隔离：第二个条目收到的 messages 不包含第一个条目的任何工具输出或回复
    assert len(recorded_calls) == 3  # 第1条2步 + 第2条1步(抛异常)
    second_item_msgs_text = json.dumps(recorded_calls[2], ensure_ascii=False)
    assert "FIRST_ITEM_UNIQUE_MARKER_DONE" not in second_item_msgs_text
    assert '"criteriaCount": 1' not in second_item_msgs_text  # 第1条的工具返回值文本不出现
    assert "tc_cancel" not in second_item_msgs_text
    # 但第2条自己的 SOP 段落与工具签名在其中
    assert "修改支付方式前订单状态须为 pending" in second_item_msgs_text
    assert "modify_pending_order_payment" in second_item_msgs_text
    assert "cancel_pending_order" not in second_item_msgs_text.split("【对应工具签名】")[1]

    # 持久化状态和聊天摘要检查
    reloaded = store.get_project(pid)
    assert reloaded is not None
    assert reloaded.verb_plan[0].status == "done"
    assert reloaded.verb_plan[1].status == "failed"
    assert "TimeoutError" in reloaded.verb_plan[1].last_error

    chat_rows = store.list_chat(pid, limit=10)
    assert len(chat_rows) == 2
    assert "cancel-pending-order" in chat_rows[0]["content"]
    assert "done" in chat_rows[0]["content"]
    assert "modify-pending-order-payment" in chat_rows[1]["content"]
    assert "failed" in chat_rows[1]["content"]


def test_run_verb_plan_auto_plans_when_empty_and_filters_action_names() -> None:
    """清单为空时自动执行一次 plan_actions_from_verbs，并支持 action_names 精确过滤条目。"""
    store = ProjectMemoryStore(":memory:")
    pid = _setup_two_item_project(store)
    ws = store.get_project(pid)
    assert ws is not None
    ws.verb_plan = []
    store.save_project(ws)

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if tools is None:
            # enrich_verb_plan
            return {
                "content": json.dumps(
                    {
                        "verbFrames": [
                            {
                                "actionApiName": "cancel-pending-order",
                                "formalPreconditions": [{"summary": "pending", "referencedPaths": ["param.order.status"], "evidenceIds": ["S1"]}],
                                "evidenceIds": ["S1"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "tool_calls": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }
        # 只会被调到 cancel-pending-order
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {
                        "name": "upsert_action_type",
                        "arguments": json.dumps(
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
                                "tool_binding": {
                                    "toolName": "cancel_pending_order",
                                    "parameterBindings": {"order": "order_id", "reason": "reason"},
                                },
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ]
            if len(messages) == 2
            else [],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        }

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    res = asyncio.run(svc.run_verb_plan(pid, action_names=["cancel-pending-order"]))
    assert len(res["items"]) == 1
    assert res["items"][0]["actionApiName"] == "cancel-pending-order"
    assert res["items"][0]["status"] == "done"

    reloaded = store.get_project(pid)
    assert reloaded is not None
    assert len(reloaded.verb_plan) == 2
    assert reloaded.verb_plan[0].status == "done"
    assert reloaded.verb_plan[1].status == "pending"


def test_run_verb_plan_max_iters_failed_and_tool_allowlist() -> None:
    """子循环屏蔽 plan_actions_from_verbs 与 delete_*；达最大步数未提交成功时标记 failed。"""
    store = ProjectMemoryStore(":memory:")
    pid = _setup_two_item_project(store)
    seen_tool_names: set[str] = set()

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if tools:
            for s in tools:
                seen_tool_names.add(str((s.get("function") or {}).get("name") or ""))
        return {
            "content": "只是空谈，没有调用 upsert_action_type。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    svc = OntologyBuilderAgentService(store, complete_fn=fake_llm)
    res = asyncio.run(svc.run_verb_plan(pid, action_names=["cancel-pending-order"], max_iters_per_item=2))

    assert "plan_actions_from_verbs" not in seen_tool_names
    assert not any(n.startswith("delete_") for n in seen_tool_names)
    assert res["items"][0]["status"] == "failed"
    assert res["items"][0]["error"]


def test_web_api_run_verb_plan_endpoint() -> None:
    """Web 接口 POST /api/projects/{id}/run-verb-plan 返回正确结构并处理 404。"""
    app = create_app(db_path=":memory:")
    store: ProjectMemoryStore = app.state.store
    pid = _setup_two_item_project(store)

    async def fake_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if len(messages) == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_web",
                        "type": "function",
                        "function": {
                            "name": "upsert_action_type",
                            "arguments": json.dumps(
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
                                    "tool_binding": {
                                        "toolName": "cancel_pending_order",
                                        "parameterBindings": {"order": "order_id", "reason": "reason"},
                                    },
                                    "evidence_ids": ["S1"],
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 25},
            }
        return {"content": "完成", "tool_calls": [], "usage": {"prompt_tokens": 70, "completion_tokens": 15}}

    app.state.agent_service.complete_fn = fake_llm
    client = TestClient(app)

    resp = client.post(
        f"/api/projects/{pid}/run-verb-plan",
        json={"actionNames": ["cancel-pending-order"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["actionApiName"] == "cancel-pending-order"
    assert body["items"][0]["status"] == "done"
    assert body["tokenUsage"] == {"promptTokens": 130, "completionTokens": 40, "totalTokens": 170}
    assert "lintReport" in body
    assert body["ontologyVersion"] >= 2

    # 支持空请求体
    resp_empty = client.post(f"/api/projects/{pid}/run-verb-plan")
    assert resp_empty.status_code == 200

    # 不存在项目返回 404
    assert client.post("/api/projects/nonexistent/run-verb-plan", json={}).status_code == 404
