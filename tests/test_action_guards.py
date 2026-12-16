"""P2 动作提交确定性护栏单元测试（签名对齐 / 字段缺口反推 / 伪谓词拦截）。"""
from __future__ import annotations

from typing import Any

from ontology_builder.core.ir import (
    ActionParameterDef,
    ActionTypeDef,
    Comparison,
    Const,
    ObjectTypeDef,
    Ontology,
    PropertyDef,
    SubmissionCriterion,
    ToolBindingDef,
)
from ontology_builder.core.validator import lint_ontology
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever
from ontology_builder.retrieval.ingest import normalize_json_tool_signatures
from ontology_builder.tools.registry import OntologyToolSuite


def _build_retail_workspace() -> tuple[ProjectMemoryStore, OntologyToolSuite]:
    """内联构造 tau_retail 风格实体与 7 个写工具 + 2 个读工具签名。"""
    ont = Ontology(
        api_name="retail-guards",
        display_name="零售护栏测试本体",
        object_types=[
            ObjectTypeDef(
                api_name="User",
                display_name="用户",
                primary_key="userId",
                properties={
                    "userId": PropertyDef(display_name="用户ID", required=True),
                    "email": PropertyDef(display_name="邮箱", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="Order",
                display_name="订单",
                primary_key="orderId",
                properties={
                    "orderId": PropertyDef(display_name="订单号", required=True),
                    "userId": PropertyDef(display_name="用户ID", required=True),
                    "status": PropertyDef(display_name="状态", required=True),
                    "total": PropertyDef(display_name="总金额", data_type="decimal", required=True),
                },
            ),
            ObjectTypeDef(
                api_name="Item",
                display_name="商品明细",
                primary_key="itemId",
                properties={
                    "itemId": PropertyDef(display_name="明细ID", required=True),
                    "productId": PropertyDef(display_name="商品ID", required=True),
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
            ObjectTypeDef(
                api_name="WorkSlot",
                display_name="工位排班",
                primary_key="slotKey",
                properties={
                    "slotKey": PropertyDef(display_name="排班键", required=True),
                },
            ),
        ],
    )
    raw_sigs: dict[str, Any] = {
        "writeTools": [
            {
                "name": "modify_pending_order_address",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "address1", "type": "str"},
                    {"name": "address2", "type": "str"},
                    {"name": "city", "type": "str"},
                    {"name": "state", "type": "str"},
                    {"name": "country", "type": "str"},
                    {"name": "zip", "type": "str"},
                ],
                "returnType": "dict",
            },
            {
                "name": "cancel_pending_order",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "reason", "type": "str"},
                ],
                "returnType": "dict",
            },
            {
                "name": "return_delivered_order_items",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "item_ids", "type": "List[str]"},
                    {"name": "payment_method_id", "type": "str"},
                ],
                "returnType": "dict",
            },
            {
                "name": "modify_pending_order_items",
                "parameters": [
                    {"name": "order_id", "type": "str"},
                    {"name": "item_ids", "type": "List[str]"},
                    {"name": "new_item_ids", "type": "List[str]"},
                    {"name": "payment_method_id", "type": "str"},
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
            {
                "name": "modify_user_address",
                "parameters": [
                    {"name": "user_id", "type": "str"},
                    {"name": "address1", "type": "str"},
                    {"name": "city", "type": "str"},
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
                        "itemFields": {"unit_id": "str", "slot_date": "str", "hours": "int"},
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
            },
            {
                "name": "get_user_details",
                "parameters": [{"name": "user_id", "type": "str"}],
                "returnType": "dict",
            },
        ],
    }

    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("Retail Guards")
    ws.ontology = ont
    ws.tool_signatures = normalize_json_tool_signatures(raw_sigs, filename="retail_tools.json")
    store.save_project(ws)
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    return store, suite


def test_address_action_missing_tool_params_rejected_then_fixed() -> None:
    """地址动作只声明 newAddress 时触发 MISSING_TOOL_PARAM_BINDING，未落盘；拆成 6 个字段后通过。"""
    store, suite = _build_retail_workspace()
    v_before = suite.ws.ontology.version

    ok_bad, res_bad = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "modify-pending-order-address",
            "display_name": "修改待发货订单地址",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "newAddress": {"displayName": "新地址", "dataType": "string"},
            },
            "submission_criteria": [
                {
                    "criterionId": "mustBePending",
                    "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                    "failureMessage": "仅 pending 可改地址",
                }
            ],
            "tool_binding": {
                "toolName": "modify_pending_order_address",
                "parameterBindings": {"order": "order_id", "newAddress": "address1"},
            },
        },
    )
    assert ok_bad is False
    assert res_bad["ok"] is False
    errs = {d["code"]: d for d in res_bad["guardErrors"]}
    assert "MISSING_TOOL_PARAM_BINDING" in errs
    assert errs["MISSING_TOOL_PARAM_BINDING"]["details"]["missingParams"] == [
        "address2",
        "city",
        "state",
        "country",
        "zip",
    ]
    assert "address2" in errs["MISSING_TOOL_PARAM_BINDING"]["hint"]
    # 拒绝后未落盘，版本号未变
    assert suite.ws.ontology.version == v_before
    assert suite.ws.ontology.action_type("modify-pending-order-address") is None
    reloaded = store.get_project(suite.ws.project_id)
    assert reloaded is not None and reloaded.ontology.action_type("modify-pending-order-address") is None

    # 拆成 6 个地址参数并完整绑定 -> 通过
    ok_good, res_good = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "modify-pending-order-address",
            "display_name": "修改待发货订单地址",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "address1": {"displayName": "地址1", "dataType": "string"},
                "address2": {"displayName": "地址2", "dataType": "string"},
                "city": {"displayName": "城市", "dataType": "string"},
                "state": {"displayName": "州/省", "dataType": "string"},
                "country": {"displayName": "国家", "dataType": "string"},
                "zip": {"displayName": "邮编", "dataType": "string"},
            },
            "submission_criteria": [
                {
                    "criterionId": "mustBePending",
                    "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                    "failureMessage": "仅 pending 可改地址",
                }
            ],
            "tool_binding": {
                "toolName": "modify_pending_order_address",
                "parameterBindings": {
                    "order": "order_id",
                    "address1": "address1",
                    "address2": "address2",
                    "city": "city",
                    "state": "state",
                    "country": "country",
                    "zip": "zip",
                },
            },
        },
    )
    assert ok_good is True
    assert res_good["ok"] is True
    assert suite.ws.ontology.version == v_before + 1


def test_list_str_and_list_dict_structured_bindings() -> None:
    """List[str] 用 keyFields 报 INVALID_STRUCTURED_BINDING；List[Dict] 用字符串报 STRUCTURED_BINDING_REQUIRED。"""
    _, suite = _build_retail_workspace()

    # 1) item_ids(List[str]) 误用 keyFields -> INVALID_STRUCTURED_BINDING
    ok1, res1 = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "return-delivered-order-items",
            "display_name": "退回已送达订单商品",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "item": {"displayName": "商品", "dataType": "objectReference<Item>"},
                "paymentMethod": {"displayName": "支付方式", "dataType": "objectReference<PaymentMethod>"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "return_delivered_order_items",
                "parameterBindings": {
                    "order": "order_id",
                    "item": {"toolParam": "item_ids", "keyFields": ["item_id"]},
                    "paymentMethod": "payment_method_id",
                },
            },
        },
    )
    assert ok1 is False
    assert any(d["code"] == "INVALID_STRUCTURED_BINDING" for d in res1["guardErrors"])

    # 改用字符串简写 -> 通过
    ok1_fixed, _ = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "return-delivered-order-items",
            "display_name": "退回已送达订单商品",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "item": {"displayName": "商品", "dataType": "objectReference<Item>"},
                "paymentMethod": {"displayName": "支付方式", "dataType": "objectReference<PaymentMethod>"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "return_delivered_order_items",
                "parameterBindings": {
                    "order": "order_id",
                    "item": "item_ids",
                    "paymentMethod": "payment_method_id",
                },
            },
        },
    )
    assert ok1_fixed is True

    # 2) work_slots(List[SlotSpec] 有 itemFields) 绑定 objectReference 却用字符串 -> STRUCTURED_BINDING_REQUIRED
    ok2, res2 = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "schedule-work-slots",
            "display_name": "安排工位排班",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "slot": {"displayName": "工位排班", "dataType": "objectReference<WorkSlot>"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "schedule_work_slots",
                "parameterBindings": {"order": "order_id", "slot": "work_slots"},
            },
        },
    )
    assert ok2 is False
    assert any(d["code"] == "STRUCTURED_BINDING_REQUIRED" for d in res2["guardErrors"])

    # 3) extract="length" 用在 string 动作参数 -> INVALID_STRUCTURED_BINDING
    ok3, res3 = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "schedule-work-slots",
            "display_name": "安排工位排班",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "slot": {"displayName": "工位排班", "dataType": "objectReference<WorkSlot>"},
                "slotCount": {"displayName": "排班数量", "dataType": "string"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "schedule_work_slots",
                "parameterBindings": {
                    "order": "order_id",
                    "slot": {"toolParam": "work_slots", "keyFields": ["unit_id", "slot_date"]},
                    "slotCount": {"toolParam": "work_slots", "extract": "length"},
                },
            },
        },
    )
    assert ok3 is False
    assert any(d["code"] == "INVALID_STRUCTURED_BINDING" for d in res3["guardErrors"])

    # 4) keyFields + integer extract="length" + field 组合正确绑定 -> 通过
    ok4, _ = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "schedule-work-slots",
            "display_name": "安排工位排班",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "slot": {"displayName": "工位排班", "dataType": "objectReference<WorkSlot>"},
                "slotCount": {"displayName": "排班数量", "dataType": "integer"},
                "slotHours": {"displayName": "排班工时", "dataType": "integer"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "schedule_work_slots",
                "parameterBindings": {
                    "order": "order_id",
                    "slot": {"toolParam": "work_slots", "keyFields": ["unit_id", "slot_date"]},
                    "slotCount": {"toolParam": "work_slots", "extract": "length"},
                    "slotHours": {"toolParam": "work_slots", "field": "hours"},
                },
            },
        },
    )
    assert ok4 is True


def test_tool_binding_guard_errors_and_name_mismatch_warning() -> None:
    """覆盖 TOOL_IS_READ_ONLY / TOOL_NOT_FOUND / MISSING_TOOL_BINDING / TOOL_ALREADY_BOUND / 参数错误及 ACTION_NAME_MISMATCH。"""
    _, suite = _build_retail_workspace()

    # 1) 绑定 kind=read 的工具 -> TOOL_IS_READ_ONLY
    ok_read, res_read = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "fetch-order",
            "display_name": "查询订单",
            "parameters": {"order": {"displayName": "订单", "dataType": "objectReference<Order>"}},
            "submission_criteria": [],
            "tool_binding": {"toolName": "get_order_details", "parameterBindings": {"order": "order_id"}},
        },
    )
    assert ok_read is False
    assert res_read["guardErrors"][0]["code"] == "TOOL_IS_READ_ONLY"

    # 2) 绑定不存在工具 -> TOOL_NOT_FOUND
    ok_nf, res_nf = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "ghost-action",
            "display_name": "幽灵动作",
            "parameters": {},
            "submission_criteria": [],
            "tool_binding": {"toolName": "nonexistent_tool", "parameterBindings": {}},
        },
    )
    assert ok_nf is False
    assert res_nf["guardErrors"][0]["code"] == "TOOL_NOT_FOUND"

    # 3) 与写工具同名但缺少 toolBinding -> MISSING_TOOL_BINDING
    ok_mb, res_mb = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {"order": {"displayName": "订单", "dataType": "objectReference<Order>"}},
            "submission_criteria": [],
        },
    )
    assert ok_mb is False
    assert res_mb["guardErrors"][0]["code"] == "MISSING_TOOL_BINDING"

    # 4) 未知工具参数 + 未绑定动作参数 + 重复工具参数 + 类型不兼容
    ok_mix, res_mix = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "reasonInt": {"displayName": "原因整数", "dataType": "integer"},
                "extraParam": {"displayName": "多余参数", "dataType": "string"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {
                    "order": "order_id",
                    "reasonInt": "order_id",
                    "extraParam": "not_a_param",
                },
            },
        },
    )
    assert ok_mix is False
    codes_mix = {d["code"] for d in res_mix["guardErrors"]}
    assert {"UNKNOWN_TOOL_PARAM", "DUPLICATE_TOOL_PARAM_BINDING", "PARAM_TYPE_INCOMPATIBLE", "MISSING_TOOL_PARAM_BINDING"} <= codes_mix

    # 未绑定动作参数（合法参数未写进 parameterBindings）
    ok_ub, res_ub = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "reason": {"displayName": "原因", "dataType": "string"},
                "extraNote": {"displayName": "多余备注", "dataType": "string"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {"order": "order_id", "reason": "reason"},
            },
        },
    )
    assert ok_ub is False
    assert any(d["code"] == "UNBOUND_ACTION_PARAM" for d in res_ub["guardErrors"])

    # 5) 动作名与工具 actionApiName 不一致 -> ACTION_NAME_MISMATCH (仅 warning，正常落盘并返回 warnings)
    ok_warn, res_warn = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-order-alias",
            "display_name": "取消订单别名",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "reason": {"displayName": "原因", "dataType": "string"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {"order": "order_id", "reason": "reason"},
            },
        },
    )
    assert ok_warn is True
    assert any(w["code"] == "ACTION_NAME_MISMATCH" and w["severity"] == "warning" for w in res_warn["warnings"])

    # 6) 另一动作再次绑定 cancel_pending_order -> TOOL_ALREADY_BOUND
    ok_dup_tool, res_dup_tool = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消订单",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "reason": {"displayName": "原因", "dataType": "string"},
            },
            "submission_criteria": [],
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {"order": "order_id", "reason": "reason"},
            },
        },
    )
    assert ok_dup_tool is False
    assert any(d["code"] == "TOOL_ALREADY_BOUND" for d in res_dup_tool["guardErrors"])


def test_missing_property_guard_inferred_types_and_near_matches() -> None:
    """规则引用不存在实体属性时触发 MISSING_PROPERTY，正确推断类型和 nearMatches，且不自动建字段。"""
    _, suite = _build_retail_workspace()
    order_props_before = set(suite.ws.ontology.object_type("Order").properties.keys())  # type: ignore[union-attr]

    ok, res = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "modify-pending-order-payment",
            "display_name": "修改支付方式",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "paymentMethod": {"displayName": "支付方式", "dataType": "objectReference<PaymentMethod>"},
            },
            "submission_criteria": [
                {
                    "criterionId": "checkTotalAmount",
                    "condition": {"left": "param.order.totalAmount", "op": "gt", "right": {"const": 100}},
                    "failureMessage": "金额需大于100",
                },
                {
                    "criterionId": "checkVipFlag",
                    "condition": {"left": "param.order.isGift", "op": "eq", "right": {"const": True}},
                    "failureMessage": "需礼品订单",
                },
                {
                    "criterionId": "checkTier",
                    "condition": {"left": "param.order.channel", "op": "eq", "right": {"const": "app"}},
                    "failureMessage": "仅 app 渠道",
                },
            ],
            "tool_binding": {
                "toolName": "modify_pending_order_payment",
                "parameterBindings": {"order": "order_id", "paymentMethod": "payment_method_id"},
            },
        },
    )
    assert ok is False
    by_prop = {d["details"]["property"]: d for d in res["guardErrors"] if d["code"] == "MISSING_PROPERTY"}
    assert set(by_prop.keys()) == {"totalAmount", "isGift", "channel"}

    assert by_prop["totalAmount"]["details"]["objectType"] == "Order"
    assert by_prop["totalAmount"]["details"]["inferredType"] == "decimal"
    assert "total" in by_prop["totalAmount"]["details"]["nearMatches"]
    assert "拼写相近，不代表语义相同" in by_prop["totalAmount"]["hint"]

    assert by_prop["isGift"]["details"]["inferredType"] == "boolean"
    assert by_prop["channel"]["details"]["inferredType"] == "string"

    # 护栏绝不自动往 Order 身上建字段
    assert set(suite.ws.ontology.object_type("Order").properties.keys()) == order_props_before  # type: ignore[union-attr]


def test_pseudo_predicate_guard_blocks_fabricated_criteria() -> None:
    """主键 non_empty、实体引用 non_empty、恒真比较、跨实体主键比较均触发 PSEUDO_PREDICATE。"""
    _, suite = _build_retail_workspace()

    ok, res = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "modify-pending-order-payment",
            "display_name": "修改支付方式",
            "parameters": {
                "order": {"displayName": "订单", "dataType": "objectReference<Order>"},
                "paymentMethod": {"displayName": "支付方式", "dataType": "objectReference<PaymentMethod>"},
            },
            "submission_criteria": [
                {
                    "criterionId": "pkNotEmpty",
                    "condition": {"left": "param.order.orderId", "op": "non_empty"},
                    "failureMessage": "订单ID不能为空",
                },
                {
                    "criterionId": "objRefNotEmpty",
                    "condition": {"left": "param.order", "op": "non_empty"},
                    "failureMessage": "订单不能为空",
                },
                {
                    "criterionId": "tautology",
                    "condition": {"left": "param.order.status", "op": "eq", "right": "param.order.status"},
                    "failureMessage": "恒真",
                },
                {
                    "criterionId": "crossEntityPk",
                    "condition": {"left": "param.order.orderId", "op": "eq", "right": "param.paymentMethod.paymentMethodId"},
                    "failureMessage": "跨实体主键比较",
                },
            ],
            "tool_binding": {
                "toolName": "modify_pending_order_payment",
                "parameterBindings": {"order": "order_id", "paymentMethod": "payment_method_id"},
            },
        },
    )
    assert ok is False
    pseudo_errs = [d for d in res["guardErrors"] if d["code"] == "PSEUDO_PREDICATE"]
    assert len(pseudo_errs) == 4
    assert all("unformalized_criteria" in d["hint"] for d in pseudo_errs)


def test_guard_a_skipped_when_no_tool_signatures() -> None:
    """未上传任何工具签名时，护栏 A 整体跳过，不阻止纯 SOP 驱动动作提交。"""
    store = ProjectMemoryStore(":memory:")
    ws = store.create_project("No Tools")
    ws.ontology = Ontology(
        api_name="pure-sop",
        display_name="纯SOP本体",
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

    ok, res = suite.dispatch(
        "upsert_action_type",
        {
            "api_name": "cancel-pending-order",
            "display_name": "取消待发货订单",
            "parameters": {"order": {"displayName": "订单", "dataType": "objectReference<Order>"}},
            "submission_criteria": [
                {
                    "criterionId": "mustBePending",
                    "condition": {"left": "param.order.status", "op": "eq", "right": {"const": "pending"}},
                    "failureMessage": "仅待发货可取消",
                }
            ],
        },
    )
    assert ok is True
    assert res["ok"] is True


def test_lint_ontology_reports_write_tool_without_action() -> None:
    """lint_ontology(tool_signatures=...) 与 run_ontology_lint 应报出 WRITE_TOOL_WITHOUT_ACTION。"""
    _, suite = _build_retail_workspace()
    # 先合法提交其中 1 个动作，其余 6 个写工具尚未绑定
    ok, _ = suite.dispatch(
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
            "tool_binding": {
                "toolName": "cancel_pending_order",
                "parameterBindings": {"order": "order_id", "reason": "reason"},
            },
        },
    )
    assert ok is True

    rep = suite.run_ontology_lint()
    assert rep["valid"] is True
    missing_diags = [d for d in rep["diagnostics"] if d["code"] == "WRITE_TOOL_WITHOUT_ACTION"]
    missing_tools = {d["details"]["toolName"] for d in missing_diags}
    assert missing_tools == {
        "modify_pending_order_address",
        "return_delivered_order_items",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "schedule_work_slots",
    }
    # 只读工具 get_order_details / get_user_details 不应出现在 WRITE_TOOL_WITHOUT_ACTION 中
    assert "get_order_details" not in missing_tools
    assert "get_user_details" not in missing_tools

    # 直接调用 lint_ontology(ont, tool_signatures=...) 同样生效
    rep_direct = lint_ontology(suite.ws.ontology, tool_signatures=suite.ws.tool_signatures)
    assert any(d["code"] == "WRITE_TOOL_WITHOUT_ACTION" for d in rep_direct["diagnostics"])
