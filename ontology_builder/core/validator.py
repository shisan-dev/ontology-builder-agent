"""静态 IR 校验器、单值多跳路径检查器（≤3 跳）与“实体权威绑定”Lint。

本模块完全确定性、零 LLM 依赖，负责把本体里所有结构与路径漏洞提前拦在编译期：
1. ObjectType 主键必须真实声明在 `properties` 里；
2. LinkType 源/目标实体必须存在，`ONE_TO_ONE`/`ONE_TO_MANY` 必须声明 `foreignKeyProperty` 且存在于目标对象上；
3. ActionType 的每条前置条件路径（如 `param.order.user.userId`）必须能沿着单值外键关系合法导航到具体属性，且最多不超过 3 跳；
4. 实体权威绑定提醒（Warning）：如果动作入参把 `orderId` 声明成了普通 `string` 而不是 `objectReference<Order>`，或规则完全没读权威实体属性，主动给出优化建议。
"""
from __future__ import annotations

import re
from typing import Any

from .ir import (
    AllCondition,
    AnyCondition,
    Comparison,
    Condition,
    NotCondition,
    Ontology,
    StructuredParamBinding,
)

_OBJ_REF_RE = re.compile(r"^objectReference<([A-Z][A-Za-z0-9]*)>$")
_ALLOWED_SESSION_FIELDS = frozenset({"authenticatedUserId", "userConfirmed"})
MAX_HOPS = 3  # 路径最大关系跳转次数，避免过深跨表关联


def _collect_paths(cond: Condition, out: list[str]) -> None:
    """递归遍历条件树，把所有字符串形式的路径（排除 Const 常量）收集到 `out` 列表中。"""
    if isinstance(cond, AllCondition):
        for c in cond.all:
            _collect_paths(c, out)
    elif isinstance(cond, AnyCondition):
        for c in cond.any:
            _collect_paths(c, out)
    elif isinstance(cond, NotCondition):
        _collect_paths(cond.not_, out)
    elif isinstance(cond, Comparison):
        for side in (cond.left, cond.right):
            if isinstance(side, str):
                out.append(side)


def _check_path_detail(ont: Ontology, path: str, params: dict[str, str]) -> dict[str, Any] | None:
    """校验单条路径表达式并返回结构化结果；合法返回 None，非法返回含 kind 与 message 的字典。"""
    if path == "now()":
        return None
    parts = path.split(".")
    if any(not p for p in parts):
        return {"kind": "invalid_path", "message": f"路径 {path!r} 含空段"}

    root = parts[0]
    # 1. 会话上下文路径：session.authenticatedUserId / session.userConfirmed
    if root == "session":
        if len(parts) == 2 and parts[1] in _ALLOWED_SESSION_FIELDS:
            return None
        return {
            "kind": "invalid_path",
            "message": f"路径 {path!r} 无效：session 仅支持 {sorted(_ALLOWED_SESSION_FIELDS)}",
        }

    # 2. 用户上下文路径：user.id / user.roles
    if root == "user":
        if len(parts) == 2 and parts[1] in ("id", "roles"):
            return None
        return {"kind": "invalid_path", "message": f"路径 {path!r} 无效：user 仅支持 user.id / user.roles"}

    # 3. 动作参数路径：param.<参数名>[.<关系导航>...].<属性名>
    if root != "param" or len(parts) < 2:
        return {
            "kind": "invalid_path",
            "message": f"路径 {path!r} 必须以 param.<参数名> / session.* / user.* / now() 开头",
        }
    pname = parts[1]
    if pname not in params:
        return {"kind": "invalid_path", "message": f"路径 {path!r} 引用了未定义参数 {pname!r}"}
    dtype = params[pname]
    if len(parts) == 2:
        # 形如 param.reason（直接引用标量入参），合法
        return None

    # 长度 >= 3 时（如 param.order.status），param.<pname> 必须是 objectReference<实体>
    m = _OBJ_REF_RE.match(dtype)
    if not m:
        return {
            "kind": "invalid_path",
            "message": f"路径 {path!r} 尝试点取标量参数 {pname}({dtype}) 的属性；请将 {pname} 声明为 objectReference<T>",
        }

    cur_ot_name = m.group(1)
    hops = 0
    for idx, seg in enumerate(parts[2:]):
        ot = ont.object_type(cur_ot_name)
        if ot is None:
            return {"kind": "invalid_path", "message": f"路径 {path!r} 引用了不存在的对象类型 {cur_ot_name}"}

        # 命中了当前实体的属性：必须是路径最后一段，属性后面不能再点取
        if seg in ot.properties:
            if idx != len(parts[2:]) - 1:
                return {"kind": "invalid_path", "message": f"路径 {path!r} 在属性 {seg} 之后不能继续导航"}
            return None

        # 没命中属性，则尝试走单值外键关系导航：
        # - reverse_name（子 -> 父）：适用于 ONE_TO_MANY 或 ONE_TO_ONE（如 Order.user -> User）
        # - forward_name（父 -> 唯一子）：仅适用于 ONE_TO_ONE（如 Account.primaryInvoice -> Invoice）
        # 注意：ONE_TO_MANY 的 forward_name（如 User.orders）是多值集合，不能直接点取属性！
        next_ot: str | None = None
        collection_hit = False
        for lt in ont.link_types:
            if lt.target_object_type == cur_ot_name and lt.reverse_name == seg:
                if lt.cardinality in ("ONE_TO_MANY", "ONE_TO_ONE") and lt.foreign_key_property:
                    next_ot = lt.source_object_type
                    break
                collection_hit = True
            if lt.source_object_type == cur_ot_name and lt.forward_name == seg:
                if lt.cardinality == "ONE_TO_ONE" and lt.foreign_key_property:
                    next_ot = lt.target_object_type
                    break
                collection_hit = True

        if next_ot is None:
            if collection_hit:
                return {
                    "kind": "invalid_path",
                    "message": f"路径 {path!r}：{cur_ot_name}.{seg} 是多值集合或缺少 foreignKeyProperty，不能直接单对象点取导航",
                }
            msg = f"路径 {path!r}：{cur_ot_name} 不存在属性或单值关系导航 {seg!r}"
            if idx == len(parts[2:]) - 1:
                return {
                    "kind": "missing_property",
                    "message": msg,
                    "objectType": cur_ot_name,
                    "property": seg,
                }
            return {"kind": "invalid_path", "message": msg}

        hops += 1
        if hops > MAX_HOPS:
            return {"kind": "invalid_path", "message": f"路径 {path!r} 超过最大跳数 {MAX_HOPS}"}
        cur_ot_name = next_ot

    # 如果整个循环走完都没落在某个实体的属性上，说明路径停在了关系名（如 param.order.user），必须报错！
    return {
        "kind": "invalid_path",
        "message": f"路径 {path!r} 以关系导航结尾，必须继续指向 {cur_ot_name} 的具体属性",
    }


def _check_path(ont: Ontology, path: str, params: dict[str, str]) -> str | None:
    """校验单条路径表达式是否合法；合法返回 None，非法返回具体中文错误原因。"""
    detail = _check_path_detail(ont, path, params)
    return detail["message"] if detail else None


def _cond_uses_entity_store(cond: Condition) -> bool:
    """判断一条条件是否真实读取了权威实体属性（`param.<obj>.<prop>`），而不是只看表面标量。"""
    paths: list[str] = []
    _collect_paths(cond, paths)
    return any(p.startswith("param.") and len(p.split(".")) >= 3 for p in paths)


def collect_used_properties(ont: Ontology) -> set[tuple[str, str]]:
    """计算本体中所有“确有用途”的 `(ObjectType, property)` 集合（Lint 与 Evaluator 共用）。"""
    used_props: set[tuple[str, str]] = set()
    for o in ont.object_types:
        if o.primary_key in o.properties:
            used_props.add((o.api_name, o.primary_key))
    for lt in ont.link_types:
        if lt.foreign_key_property:
            used_props.add((lt.target_object_type, lt.foreign_key_property))

    for at in ont.action_types:
        param_ots: dict[str, str] = {}
        for pname, pdef in at.parameters.items():
            m = _OBJ_REF_RE.match(pdef.data_type)
            if m:
                ot_name = m.group(1)
                param_ots[pname] = ot_name
                ot = ont.object_type(ot_name)
                if ot is not None and ot.primary_key in ot.properties:
                    used_props.add((ot_name, ot.primary_key))
        # 若 tool_binding 显式引用了动作参数，该实体主键同样已在上面标记为已使用
        paths: list[str] = []
        for sc in at.submission_criteria:
            _collect_paths(sc.condition, paths)
        for path in paths:
            parts = path.split(".")
            if len(parts) < 3 or parts[1] not in param_ots:
                continue
            cur = param_ots[parts[1]]
            for seg in parts[2:]:
                ot = ont.object_type(cur)
                if ot and seg in ot.properties:
                    used_props.add((cur, seg))
                    break
                moved = False
                for lt in ont.link_types:
                    if (
                        lt.cardinality == "ONE_TO_ONE"
                        and lt.foreign_key_property
                        and lt.source_object_type == cur
                        and lt.forward_name == seg
                    ):
                        cur = lt.target_object_type
                        moved = True
                        break
                    if (
                        lt.cardinality in ("ONE_TO_MANY", "ONE_TO_ONE")
                        and lt.foreign_key_property
                        and lt.target_object_type == cur
                        and lt.reverse_name == seg
                    ):
                        cur = lt.source_object_type
                        moved = True
                        break
                if not moved:
                    break

    for anchor in ont.read_only_anchors:
        ot = ont.object_type(anchor.object_type)
        if ot is None:
            continue
        for prop in (*anchor.lookup_properties, *anchor.returned_properties):
            if prop in ot.properties:
                used_props.add((anchor.object_type, prop))

    return used_props


def lint_ontology(ont: Ontology, tool_signatures: Any = None) -> dict[str, Any]:
    """执行全量静态结构校验、多跳路径解析与实体权威绑定 Lint。"""
    from .action_guards import (
        _make_diag,
        _normalize_signatures,
        entity_ref_promotion_diagnostics,
        path_and_const_diagnostics,
        pseudo_predicate_diagnostics,
        tool_binding_diagnostics,
    )

    errors: list[str] = []
    warnings: list[str] = []
    diagnostics: list[dict[str, Any]] = []

    ot_names = {o.api_name for o in ont.object_types}

    # 1. 校验 ObjectType：主键必须在 properties 中有定义
    for ot in ont.object_types:
        if ot.primary_key not in ot.properties:
            errors.append(f"ObjectType {ot.api_name} 的主键 {ot.primary_key!r} 未在 properties 中声明")

    # 2. 校验 LinkType：两端实体存在性 + 外键约束
    for lt in ont.link_types:
        if lt.source_object_type not in ot_names:
            errors.append(f"LinkType {lt.api_name} 引用了不存在的源对象 {lt.source_object_type}")
        if lt.target_object_type not in ot_names:
            errors.append(f"LinkType {lt.api_name} 引用了不存在的目标对象 {lt.target_object_type}")
        if lt.cardinality in ("ONE_TO_ONE", "ONE_TO_MANY") and not lt.foreign_key_property:
            errors.append(
                f"LinkType {lt.api_name} ({lt.cardinality}) 必须在目标对象 {lt.target_object_type} 上声明 foreignKeyProperty"
            )
        if lt.cardinality == "MANY_TO_MANY" and lt.foreign_key_property:
            errors.append(f"LinkType {lt.api_name} 为 MANY_TO_MANY，不能设置 foreignKeyProperty")
        if lt.foreign_key_property:
            tgt = ont.object_type(lt.target_object_type)
            if tgt and lt.foreign_key_property not in tgt.properties:
                errors.append(
                    f"LinkType {lt.api_name} 的外键 {lt.foreign_key_property!r} 未在目标对象 {lt.target_object_type} 中声明"
                )

    # 3. 校验 ActionType：参数引用、工具绑定、前置条件路径、实体权威绑定提醒
    sigs = _normalize_signatures(tool_signatures)
    pk_to_ot = {o.primary_key.lower(): o.api_name for o in ont.object_types}
    for at in ont.action_types:
        param_types = {k: v.data_type for k, v in at.parameters.items()}
        ref_ots: list[str] = []
        for pname, pdef in at.parameters.items():
            m = _OBJ_REF_RE.match(pdef.data_type)
            if m:
                if m.group(1) not in ot_names:
                    errors.append(f"Action {at.api_name} 参数 {pname} 引用了不存在的对象 {m.group(1)}")
                else:
                    ref_ots.append(m.group(1))
            elif pdef.data_type == "string" and pname.lower() in pk_to_ot:
                # 发现参数名撞了某个实体的主键名（如 orderId）却只声明成 string，提醒提升为 objectReference
                matched_ot = pk_to_ot[pname.lower()]
                warnings.append(
                    f"entity_ref_not_promoted:{at.api_name}:{pname}->{matched_ot} "
                    f"（建议将 {pname} 提升为 objectReference<{matched_ot}> 以便在护栏中校验权威实体状态）"
                )

        if at.tool_binding:
            for aparam, bval in at.tool_binding.parameter_bindings.items():
                if aparam not in at.parameters:
                    errors.append(f"Action {at.api_name} toolBinding 引用了未声明参数 {aparam!r}")
                if isinstance(bval, StructuredParamBinding):
                    if not bval.tool_param.strip():
                        errors.append(f"Action {at.api_name} toolBinding 参数 {aparam!r} 的 toolParam 不能为空白")
                elif isinstance(bval, str) and not bval.strip():
                    errors.append(f"Action {at.api_name} toolBinding 参数 {aparam!r} 的绑定工具参数名不能为空白")

        for idx_uc, uc in enumerate(at.unformalized_criteria):
            if not uc.text.strip():
                errors.append(f"Action {at.api_name}.unformalizedCriteria[{idx_uc}] 的 text 不能为空白")
            if not uc.reason.strip():
                errors.append(f"Action {at.api_name}.unformalizedCriteria[{idx_uc}] 的 reason 不能为空白")

        for sc in at.submission_criteria:
            paths: list[str] = []
            _collect_paths(sc.condition, paths)
            for p in paths:
                err = _check_path(ont, p, param_types)
                if err:
                    errors.append(f"Action {at.api_name}.{sc.criterion_id}: {err}")

        if ref_ots and at.submission_criteria and not any(_cond_uses_entity_store(sc.condition) for sc in at.submission_criteria):
            warnings.append(
                f"surface_flag_only_criteria:{at.api_name}（已持有实体引用 {ref_ots}，但规则未校验任何权威实体属性 param.<obj>.<prop>）"
            )

        action_diags: list[dict[str, Any]] = []
        if sigs:
            tb_diags = tool_binding_diagnostics(at, ont, sigs)
            action_diags.extend(tb_diags)
            if at.tool_binding is not None:
                tb_errors = [d for d in tb_diags if d.get("severity") == "error"]
                if any(d.get("code") == "TOOL_NOT_FOUND" for d in tb_errors):
                    action_diags.append(
                        _make_diag(
                            code="ORPHANED_ACTION",
                            severity="warning",
                            action=at.api_name,
                            message=(
                                f"ORPHANED_ACTION: 动作 {at.api_name} 绑定的工具 "
                                f"{at.tool_binding.tool_name!r} 已不在当前工具签名清单中"
                            ),
                            hint=f"请向用户确认是否删除动作 {at.api_name}，切勿擅自删除；或为其改绑新的写工具。",
                            details={"toolName": at.tool_binding.tool_name},
                        )
                    )
                elif tb_errors:
                    err_codes = list(dict.fromkeys(str(d.get("code") or "") for d in tb_errors))
                    err_msgs = [str(d.get("message") or "") for d in tb_errors]
                    action_diags.append(
                        _make_diag(
                            code="BINDING_OUTDATED",
                            severity="warning",
                            action=at.api_name,
                            message=f"BINDING_OUTDATED: 动作 {at.api_name} 的 toolBinding 与当前签名不再对齐（{'；'.join(err_msgs)}）",
                            hint=f"请对照最新工具签名重新对齐动作 {at.api_name} 的 parameters 与 toolBinding。",
                            details={"toolName": at.tool_binding.tool_name, "codes": err_codes, "reasons": err_msgs},
                        )
                    )
        action_diags.extend(path_and_const_diagnostics(at, ont))
        action_diags.extend(entity_ref_promotion_diagnostics(at, ont))
        action_diags.extend(pseudo_predicate_diagnostics(at, ont))
        for d in action_diags:
            diagnostics.append(d)
            msg = str(d.get("message") or "")
            if not msg:
                continue
            if d.get("severity") == "warning":
                if msg not in warnings:
                    warnings.append(msg)
            elif msg not in errors:
                errors.append(msg)

    # 4. 检查未使用属性（warning，不阻断）：排除主键、外键、动作规则路径、只读锚点引用及动作参数引用主键
    all_props = {(o.api_name, p) for o in ont.object_types for p in o.properties}
    used_props = collect_used_properties(ont)
    for ot_name, prop_name in sorted(all_props - used_props):
        diag = _make_diag(
            code="UNUSED_PROPERTY",
            severity="warning",
            action="",
            message=f"UNUSED_PROPERTY: {ot_name}.{prop_name} 暂未被任何动作规则、外键或只读锚点引用",
            hint=(
                f"请先核对 SOP 确认 {ot_name}.{prop_name} 是否为只读查询所需字段（若是请调用 upsert_read_only_anchor 锚定）；"
                "不要直接删除属性，删除属性需要用户明确指令。"
            ),
            details={"objectType": ot_name, "property": prop_name},
        )
        diagnostics.append(diag)
        if diag["message"] not in warnings:
            warnings.append(diag["message"])

    # 5. 若提供工具签名，检查未绑定动作的写工具与未建立只读锚点的读工具
    if sigs:
        bound_tool_names = {
            at.tool_binding.tool_name
            for at in ont.action_types
            if at.tool_binding is not None
        }
        anchored_tool_names = {anchor.tool_name for anchor in ont.read_only_anchors}
        for sig in sigs:
            if sig.get("kind") == "write" and sig["name"] not in bound_tool_names:
                wname = sig["name"]
                expected_api = sig.get("actionApiName") or wname.replace("_", "-")
                diag = _make_diag(
                    code="WRITE_TOOL_WITHOUT_ACTION",
                    severity="warning",
                    action=expected_api,
                    message=f"写工具 {wname} 尚未绑定到任何 ActionType（建议动作名 {expected_api!r}）",
                    hint=f"请调用 upsert_action_type 为写工具 {wname} 建立对应 ActionType 并绑定参数。",
                    details={"toolName": wname, "expectedApiName": expected_api},
                )
                diagnostics.append(diag)
                if diag["message"] not in warnings:
                    warnings.append(diag["message"])
            elif sig.get("kind") == "read" and sig["name"] not in anchored_tool_names:
                rname = sig["name"]
                diag = _make_diag(
                    code="READ_TOOL_UNANCHORED",
                    severity="warning",
                    action="",
                    message=f"READ_TOOL_UNANCHORED: 只读工具 {rname} 尚未建立任何只读锚点",
                    hint=f"请调用 upsert_read_only_anchor 将只读工具 {rname} 映射到对应的 ObjectType 及其查询/返回属性。",
                    details={"toolName": rname},
                )
                diagnostics.append(diag)
                if diag["message"] not in warnings:
                    warnings.append(diag["message"])

    return {
        "valid": len(errors) == 0,
        "errorCount": len(errors),
        "warningCount": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "diagnostics": diagnostics,
    }
