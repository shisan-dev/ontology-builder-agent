"""P0 工具签名解析升级单元测试（读/写分类、itemFields 保留、旧数据兼容与 set_tool_kind）。"""
from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from ontology_builder.context.manager import BuilderContextManager
from ontology_builder.mcp.server import create_builder_mcp_server
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever
from ontology_builder.retrieval.ingest import (
    ingest_uploaded_file,
    normalize_json_tool_signatures,
    normalize_stored_signature,
    parse_python_tool_signatures,
)
from ontology_builder.tools.registry import OPENAI_TOOL_SCHEMAS, OntologyToolSuite
from ontology_builder.web.app import _merge_tool_signatures, create_app


def test_actonto_write_and_read_tools_explicit_classification() -> None:
    """模拟 ActOnto 格式（7 个 writeTools + 7 个 readTools），断言写 7、读 7 且 kindSource 全为 explicit。"""
    payload = {
        "writeTools": [
            {
                "name": f"write_action_{i}",
                "parameters": [{"name": "order_id", "type": "str"}],
                "returnType": "dict",
            }
            for i in range(1, 8)
        ],
        "readTools": [
            {
                "name": f"read_query_{i}",
                "parameters": [{"name": "user_id", "type": "str"}],
                "returnType": "dict",
            }
            for i in range(1, 8)
        ],
    }

    normalized = normalize_json_tool_signatures(payload, filename="actonto_tools.json")
    assert len(normalized) == 14
    writes = [t for t in normalized if t["kind"] == "write"]
    reads = [t for t in normalized if t["kind"] == "read"]
    unknowns = [t for t in normalized if t["kind"] == "unknown"]
    assert len(writes) == 7
    assert len(reads) == 7
    assert len(unknowns) == 0
    assert all(t["kindSource"] == "explicit" for t in normalized)

    ingested = ingest_uploaded_file(
        "actonto_tools.json",
        json.dumps(payload).encode("utf-8"),
    )
    assert ingested["kind"] == "tools"
    assert len(ingested["toolSignatures"]) == 14

    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("ActOnto Tools")
    ws.tool_signatures = ingested["toolSignatures"]
    store.save_project(ws)

    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    res = suite.get_tool_signatures()
    assert res["count"] == 14
    assert len(res["writeTools"]) == 7
    assert len(res["readTools"]) == 7
    assert len(res["unknownTools"]) == 0
    assert all(t["kindSource"] == "explicit" for t in res["writeTools"] + res["readTools"])


def test_item_fields_from_type_schemas_direct_and_openai_schema() -> None:
    """验证 direct itemFields、typeSchemas 展开与 OpenAI array-of-object 的 itemFields 提取。"""
    actonto_payload = {
        "typeSchemas": {
            "SlotSpec": {"unit_id": "str", "slot_date": "str"},
        },
        "writeTools": [
            {
                "name": "schedule_work_slots",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "item_ids", "type": "List[str]"},
                    {"name": "work_slots", "type": "List[SlotSpec]"},
                    {
                        "name": "passengers",
                        "type": "list[PassengerSpec]",
                        "itemFields": {"first_name": "str", "last_name": "str"},
                    },
                ],
                "returnType": "dict",
            }
        ],
        "readTools": [],
    }
    sigs = normalize_json_tool_signatures(actonto_payload, filename="slots.json")
    assert len(sigs) == 1
    params = {p["name"]: p for p in sigs[0]["parameters"]}

    assert params["order_id"] == {"name": "order_id", "type": "str"}
    assert "itemFields" not in params["order_id"]
    assert params["item_ids"] == {"name": "item_ids", "type": "List[str]"}
    assert "itemFields" not in params["item_ids"]
    assert params["work_slots"]["itemFields"] == {"unit_id": "str", "slot_date": "str"}
    assert params["passengers"]["itemFields"] == {"first_name": "str", "last_name": "str"}

    openai_payload = [
        {
            "type": "function",
            "function": {
                "name": "modify_pending_order_items",
                "description": "Modify items in an order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "line_items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "item_id": {"type": "string"},
                                    "quantity": {"type": "integer"},
                                },
                            },
                        },
                    },
                },
            },
        }
    ]
    oa_sigs = normalize_json_tool_signatures(openai_payload, filename="openai.json")
    assert len(oa_sigs) == 1
    oa_params = {p["name"]: p for p in oa_sigs[0]["parameters"]}
    assert "itemFields" not in oa_params["order_id"]
    assert "itemFields" not in oa_params["tags"]
    assert oa_params["line_items"]["itemFields"] == {"item_id": "string", "quantity": "integer"}


def test_heuristic_classification_and_explicit_kind_override() -> None:
    """验证启发式分类（read/write/unknown）与元素自带 kind 的显式覆盖。"""
    tools_payload = {
        "tools": [
            {"name": "get_order_details", "parameters": []},
            {"name": "find_user_id_by_email", "parameters": []},
            {"name": "list_all_airports", "parameters": []},
            {"name": "search_flight_route", "parameters": []},
            {"name": "query_balance", "parameters": []},
            {"name": "lookup_policy", "parameters": []},
            {"name": "check_eligibility", "parameters": []},
            {"name": "calculate_refund_amount", "parameters": []},
            {"name": "cancel_order", "parameters": []},
            {"name": "transfer_to_human", "parameters": []},
            {"name": "get_or_mutate_flag", "kind": "write", "parameters": []},
        ]
    }
    sigs = {s["name"]: s for s in normalize_json_tool_signatures(tools_payload, filename="mixed.json")}

    for rname in (
        "get_order_details",
        "find_user_id_by_email",
        "list_all_airports",
        "search_flight_route",
        "query_balance",
        "lookup_policy",
        "check_eligibility",
        "calculate_refund_amount",
    ):
        assert sigs[rname]["kind"] == "read"
        assert sigs[rname]["kindSource"] == "heuristic"

    assert sigs["cancel_order"]["kind"] == "write"
    assert sigs["cancel_order"]["kindSource"] == "heuristic"

    assert sigs["transfer_to_human"]["kind"] == "unknown"
    assert sigs["transfer_to_human"]["kindSource"] == "heuristic"

    # 输入元素自带 kind 字段时，优先以显式 kind 为准
    assert sigs["get_or_mutate_flag"]["kind"] == "write"
    assert sigs["get_or_mutate_flag"]["kindSource"] == "explicit"

    # .py AST 解析也必须补全 kind 与 kindSource
    py_code = """
def get_order_details(order_id: str) -> dict:
    return {}

def cancel_order(order_id: str) -> dict:
    return {}

def transfer_to_human(summary: str) -> str:
    return ""
"""
    ast_res = parse_python_tool_signatures(py_code, filename="tools.py")
    ast_by_name = {t["name"]: t for t in ast_res["tools"]}
    assert ast_by_name["get_order_details"]["kind"] == "read"
    assert ast_by_name["get_order_details"]["kindSource"] == "heuristic"
    assert ast_by_name["cancel_order"]["kind"] == "write"
    assert ast_by_name["cancel_order"]["kindSource"] == "heuristic"
    assert ast_by_name["transfer_to_human"]["kind"] == "unknown"
    assert ast_by_name["transfer_to_human"]["kindSource"] == "heuristic"


def test_legacy_stored_signature_backward_compatibility() -> None:
    """验证无 kind 字段的旧签名经 normalize_stored_signature 和 SQLite 读取后兼容可用。"""
    legacy_sig: dict[str, Any] = {
        "name": "get_user_details",
        "actionApiName": "get-user-details",
        "parameters": [{"name": "user_id", "type": "str"}],
        "returnType": "dict",
        "summary": "Fetch user",
        "source": "legacy.py",
    }
    norm = normalize_stored_signature(legacy_sig)
    # 不原地修改输入字典
    assert "kind" not in legacy_sig
    assert norm["kind"] == "read"
    assert norm["kindSource"] == "heuristic"

    # 直接写入旧格式 tools_json 到 SQLite，验证 ProjectMemoryStore.get_project 自动补全
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Legacy Project")
    legacy_list = [
        legacy_sig,
        {"name": "cancel_pending_order", "parameters": [{"name": "order_id", "type": "str"}]},
        {"name": "transfer_to_human_agents", "parameters": []},
    ]
    store.conn.execute(
        "UPDATE projects SET tools_json = ? WHERE project_id = ?",
        (json.dumps(legacy_list, ensure_ascii=False), ws.project_id),
    )

    loaded = store.get_project(ws.project_id)
    assert loaded is not None
    by_name = {t["name"]: t for t in loaded.tool_signatures}
    assert by_name["get_user_details"]["kind"] == "read"
    assert by_name["get_user_details"]["kindSource"] == "heuristic"
    assert by_name["cancel_pending_order"]["kind"] == "write"
    assert by_name["cancel_pending_order"]["kindSource"] == "heuristic"
    assert by_name["transfer_to_human_agents"]["kind"] == "unknown"
    assert by_name["transfer_to_human_agents"]["kindSource"] == "heuristic"


def test_set_tool_kind_persistence_reupload_preservation_and_validation() -> None:
    """验证 set_tool_kind 持久化、容错校验、再次上传保留 user 设定，以及 Schema/MCP 暴露。"""
    app = create_app(db_path=":memory:")
    store: ProjectMemoryStore = app.state.store
    client = TestClient(app)

    pid = client.post("/api/projects").json()["projectId"]
    up = client.post(
        f"/api/projects/{pid}/upload",
        files=[
            (
                "files",
                (
                    "tools.py",
                    b"def transfer_to_human(summary: str) -> str:\n    return summary\n",
                    "text/x-python",
                ),
            )
        ],
    )
    assert up.status_code == 200

    ws = store.get_project(pid)
    assert ws is not None
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))

    # 初始为 unknown
    assert len(suite.get_tool_signatures()["unknownTools"]) == 1

    # 1) dispatch 调用 set_tool_kind 将其改设为 write
    ok, res = suite.dispatch("set_tool_kind", {"tool_name": "transfer_to_human", "kind": "write"})
    assert ok is True
    assert res["ok"] is True
    assert res["previousKind"] == "unknown"
    assert res["kind"] == "write"
    assert res["kindSource"] == "user"

    # 2) 重新从 SQLite 加载，确认已持久化
    reloaded = store.get_project(pid)
    assert reloaded is not None
    assert reloaded.tool_signatures[0]["kind"] == "write"
    assert reloaded.tool_signatures[0]["kindSource"] == "user"
    reloaded_suite = OntologyToolSuite(reloaded, store, HybridSegmentRetriever(reloaded.segments))
    grouped = reloaded_suite.get_tool_signatures()
    assert len(grouped["writeTools"]) == 1
    assert len(grouped["unknownTools"]) == 0

    # 3) 再次上传同名工具（哪怕来自 readTools 或启发式），仍保留 user 设定的 kind
    up2 = client.post(
        f"/api/projects/{pid}/upload",
        files=[
            (
                "files",
                (
                    "updated_tools.json",
                    json.dumps(
                        {
                            "readTools": [
                                {
                                    "name": "transfer_to_human",
                                    "description": "Updated description",
                                    "parameters": [{"name": "summary", "type": "str"}],
                                }
                            ]
                        }
                    ).encode("utf-8"),
                    "application/json",
                ),
            )
        ],
    )
    assert up2.status_code == 200
    after_reupload = store.get_project(pid)
    assert after_reupload is not None
    assert after_reupload.tool_signatures[0]["kind"] == "write"
    assert after_reupload.tool_signatures[0]["kindSource"] == "user"
    assert after_reupload.tool_signatures[0]["summary"] == "Updated description"

    # 直接单元测试 _merge_tool_signatures 也保留 kindSource="user"
    existing = [{"name": "check_quota", "kind": "write", "kindSource": "user"}]
    _merge_tool_signatures(existing, [{"name": "check_quota", "kind": "read", "kindSource": "explicit"}])
    assert existing[0]["kind"] == "write"
    assert existing[0]["kindSource"] == "user"

    # 4) 非法 kind / 不存在工具名通过 dispatch 返回结构化错误
    ok_bad_kind, err_bad_kind = suite.dispatch("set_tool_kind", {"tool_name": "transfer_to_human", "kind": "invalid"})
    assert ok_bad_kind is False
    assert err_bad_kind["ok"] is False

    ok_missing, err_missing = suite.dispatch("set_tool_kind", {"tool_name": "nonexistent_tool", "kind": "read"})
    assert ok_missing is False
    assert err_missing["ok"] is False

    # 5) 验证 OPENAI_TOOL_SCHEMAS 和 FastMCP Server 暴露 set_tool_kind
    schema_names = {s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS}
    assert "set_tool_kind" in schema_names
    assert "get_tool_signatures" in schema_names

    mcp = create_builder_mcp_server(suite)
    mcp_tool_names = set(mcp._tool_manager._tools.keys())
    assert "set_tool_kind" in mcp_tool_names


def test_system_context_displays_tool_kind_breakdown() -> None:
    """验证系统上下文分别显示写工具数、读工具数、未分类数。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Context Breakdown")
    ws.tool_signatures = [
        {"name": "cancel_order", "kind": "write", "kindSource": "explicit"},
        {"name": "modify_order", "kind": "write", "kindSource": "explicit"},
        {"name": "get_order", "kind": "read", "kindSource": "explicit"},
        {"name": "transfer_to_human"},  # 旧数据缺 kind，应统计为未分类 1
    ]
    ctx = BuilderContextManager(store).build_system_context(ws)
    assert "写工具 2" in ctx
    assert "读工具 1" in ctx
    assert "未分类 1" in ctx
