"""动作提交确定性护栏（签名对齐 / 字段缺口反推 / 伪谓词拦截）。

本模块全部为确定性静态检查，不调用任何大模型：
- 护栏 A (`tool_binding_diagnostics`)：单动作提交时的工具签名对齐、类型兼容与结构化绑定校验；
- 护栏 B (`missing_property_diagnostics`)：从前置规则路径缺口反推缺失属性及推荐类型，提供可执行提示但不自动建字段；
- 护栏 C (`pseudo_predicate_diagnostics`)：拦截对实体主键做 `non_empty`、恒真比较或跨实体主键相等之类的伪谓词。
"""
from __future__ import annotations

import difflib
import re
from typing import Any

from ontology_builder.retrieval.ingest import _strip_optional_type, normalize_stored_signature

from .ir import (
    ActionTypeDef,
    AllCondition,
    AnyCondition,
    Comparison,
    Condition,
    Const,
    NotCondition,
    Ontology,
    StructuredParamBinding,
    UNARY_OPS,
)
from .validator import _check_path_detail

_OBJREF_RE = re.compile(r"^(?:array<)?objectReference<([A-Za-z0-9_]+)>>?$")
_ARRAY_SCALAR_RE = re.compile(r"^array<([a-z]+)>$")

_STRUCTURED_BINDING_HINT = (
    "正确写法：List[str] 主键列表使用工具参数名字符串简写；"
    "List[Dict] 绑定实体使用 {\"toolParam\": \"...\", \"keyFields\": [\"...\"]}；"
    "只取列表元素中的单个标量字段使用 {\"toolParam\": \"...\", \"field\": \"...\"}。"
)


class GuardRejected(ValueError):
    """当动作提交护栏存在 severity='error' 的诊断时抛出，阻断落盘并返回结构化修复提示。"""

    def __init__(self, diagnostics: list[dict[str, Any]], warnings: list[dict[str, Any]] | None = None) -> None:
        self.diagnostics = diagnostics
        self.warnings = warnings or []
        codes = list(dict.fromkeys(str(d.get("code") or "") for d in diagnostics if d.get("code")))
        first_msg = str(diagnostics[0].get("message") or "") if diagnostics else "护栏检查未通过"
        summary = f"动作护栏拦截（{len(diagnostics)} 项错误：{', '.join(codes)}）：{first_msg}"
        super().__init__(summary)


def _make_diag(
    code: str,
    severity: str,
    action: str,
    message: str,
    hint: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "action": action,
        "message": message,
        "hint": hint,
        "details": details or {},
    }


def _normalize_signatures(tool_signatures: Any) -> list[dict[str, Any]]:
    """兼容工作区扁平列表和分桶字典两种工具签名输入。"""
    if not tool_signatures:
        return []
    raw_items: list[dict[str, Any]] = []
    if isinstance(tool_signatures, list):
        raw_items = [s for s in tool_signatures if isinstance(s, dict)]
    elif isinstance(tool_signatures, dict):
        for key, fallback_kind in (("writeTools", "write"), ("readTools", "read"), ("unknownTools", "unknown")):
            bucket = tool_signatures.get(key)
            if isinstance(bucket, list):
                for item in bucket:
                    if isinstance(item, dict):
                        entry = dict(item)
                        entry.setdefault("kind", fallback_kind)
                        entry.setdefault("kindSource", "explicit")
                        raw_items.append(entry)
    return [normalize_stored_signature(s) for s in raw_items if s.get("name")]


def _is_list_tool_type(tool_type: str) -> bool:
    """判断上游工具参数类型是否为列表类型。

    移植自 ontology_agent/ontology_agent/tool_guardrail.py::_is_list_tool_type，已适配 Optional 包装与 OpenAI array。
    """
    t = _strip_optional_type(tool_type or "")
    return t.startswith("List[") or t.startswith("list[") or t.lower() == "array"


def _parse_action_param_type(dtype: str) -> tuple[str, str]:
    """解析动作参数的 IR dataType，返回 `(kind, inner_name)`。"""
    s = (dtype or "").strip()
    m_obj = _OBJREF_RE.fullmatch(s)
    if m_obj:
        return "object", m_obj.group(1)
    m_arr = _ARRAY_SCALAR_RE.fullmatch(s)
    if m_arr:
        return "array", m_arr.group(1)
    return "scalar", s


def _tool_type_compatible(tool_type: str, action_param_dtype: str, ontology: Ontology | None = None) -> bool:
    """校验上游工具参数类型与 ActionType 参数 dataType 的兼容性。

    移植自 ontology_agent/ontology_agent/tool_guardrail.py::_tool_type_compatible，已适配 builder IR。
    """
    tt = _strip_optional_type(tool_type or "")
    kind, name = _parse_action_param_type(action_param_dtype)
    if _is_list_tool_type(tt):
        return kind in {"object", "scalar", "array"}
    if tt in {"str", "string"} or tt.startswith("Literal["):
        return kind == "object" or (kind == "scalar" and name in {"string", "date", "timestamp"})
    if tt in {"int", "integer"}:
        if kind == "scalar" and name in {"integer", "long", "decimal", "double"}:
            return True
        if kind == "object" and ontology is not None:
            ot = ontology.object_type(name)
            if ot is not None and ot.primary_key in ot.properties:
                return ot.properties[ot.primary_key].data_type in {"integer", "long"}
        return False
    if tt in {"float", "number", "Decimal", "decimal"}:
        return kind == "scalar" and name in {"double", "decimal", "integer", "long"}
    if tt in {"bool", "boolean"}:
        return kind == "scalar" and name == "boolean"
    if re.fullmatch(r"[A-Z][A-Za-z0-9_]*", tt):
        return kind == "object" or (kind == "scalar" and name in {"string", "date", "timestamp"})
    return True


def tool_binding_diagnostics(
    action: ActionTypeDef,
    ontology: Ontology,
    tool_signatures: Any,
) -> list[dict[str, Any]]:
    """护栏 A：对单个 ActionType 执行工具签名对齐与结构化绑定校验。

    移植并改写自 ontology_agent/ontology_agent/tool_guardrail.py::validate_ontology_tool_bindings，
    已适配 builder IR 单动作提交护栏。
    """
    sigs = _normalize_signatures(tool_signatures)
    if not sigs:
        return []

    all_tools = {s["name"]: s for s in sigs}
    write_by_api = {
        (s.get("actionApiName") or s["name"].replace("_", "-")): s
        for s in sigs
        if s.get("kind") == "write"
    }

    diags: list[dict[str, Any]] = []
    if action.tool_binding is None:
        matched_write = write_by_api.get(action.api_name)
        if matched_write is not None:
            wname = matched_write["name"]
            diags.append(
                _make_diag(
                    code="MISSING_TOOL_BINDING",
                    severity="error",
                    action=action.api_name,
                    message=f"签名清单中存在对应写工具 {wname}，但动作 {action.api_name} 未声明 toolBinding",
                    hint=(
                        f"请调用 get_tool_signatures 查看 {wname} 的参数签名，"
                        f"并在 upsert_action_type 中补齐 tool_binding={{\"toolName\": \"{wname}\", \"parameterBindings\": {{...}}}}。"
                    ),
                    details={"expectedToolName": wname},
                )
            )
        return diags

    tname = action.tool_binding.tool_name
    tool_sig = all_tools.get(tname)
    if tool_sig is None:
        diags.append(
            _make_diag(
                code="TOOL_NOT_FOUND",
                severity="error",
                action=action.api_name,
                message=f"动作 {action.api_name} 绑定的工具 {tname!r} 不在已解析的工具签名清单中",
                hint="请先调用 get_tool_signatures 确认真实存在的工具名，并修正 tool_binding.toolName。",
                details={"toolName": tname},
            )
        )
        return diags

    if tool_sig.get("kind") == "read":
        diags.append(
            _make_diag(
                code="TOOL_IS_READ_ONLY",
                severity="error",
                action=action.api_name,
                message=f"工具 {tname} 为只读查询工具（kind=read），严禁绑定为写操作 ActionType",
                hint=(
                    f"请删除动作 {action.api_name} 对只读工具 {tname} 的绑定（改绑写工具）；"
                    "若分类有误，可先调用 set_tool_kind 修改工具分类。"
                ),
                details={"toolName": tname, "toolKind": "read"},
            )
        )
        return diags

    for other in ontology.action_types:
        if other.api_name != action.api_name and other.tool_binding and other.tool_binding.tool_name == tname:
            diags.append(
                _make_diag(
                    code="TOOL_ALREADY_BOUND",
                    severity="error",
                    action=action.api_name,
                    message=f"写工具 {tname} 已被另一个动作 {other.api_name} 绑定，不能重复绑定",
                    hint=f"请确认是否应直接更新 {other.api_name}，或为 {action.api_name} 绑定其他尚未使用的写工具。",
                    details={"toolName": tname, "boundAction": other.api_name},
                )
            )

    expected_api = tool_sig.get("actionApiName") or tname.replace("_", "-")
    if action.api_name != expected_api:
        diags.append(
            _make_diag(
                code="ACTION_NAME_MISMATCH",
                severity="warning",
                action=action.api_name,
                message=f"动作名 {action.api_name} 与工具 {tname} 对应的建议动作名 {expected_api!r} 不一致",
                hint=f"建议将动作 api_name 对齐为 {expected_api!r} 以保持 1-to-1 命名一致。",
                details={"toolName": tname, "expectedApiName": expected_api},
            )
        )

    tool_params_list = [p for p in (tool_sig.get("parameters") or []) if isinstance(p, dict) and p.get("name")]
    tool_param_specs = {p["name"]: p for p in tool_params_list}
    p_bindings = action.tool_binding.parameter_bindings
    covered_tool_params: set[str] = set()
    seen_plain_tool_params: dict[str, str] = {}
    seen_struct_selectors: dict[tuple[Any, ...], str] = {}

    for act_param, binding in p_bindings.items():
        if act_param not in action.parameters:
            diags.append(
                _make_diag(
                    code="UNBOUND_ACTION_PARAM",
                    severity="error",
                    action=action.api_name,
                    message=f"toolBinding 引用了未在 action.parameters 中声明的参数 {act_param!r}",
                    hint=f"请在 parameters 中声明 {act_param}，或从 parameterBindings 中移除该无效映射。",
                    details={"actionParam": act_param, "reason": "undeclared"},
                )
            )
            continue

        pdef = action.parameters[act_param]
        ref_kind, ref_name = _parse_action_param_type(pdef.data_type)

        if isinstance(binding, str):
            tool_param = binding
            if tool_param not in tool_param_specs:
                diags.append(
                    _make_diag(
                        code="UNKNOWN_TOOL_PARAM",
                        severity="error",
                        action=action.api_name,
                        message=f"toolBinding 将动作参数 {act_param} 映射到了工具 {tname} 不存在的参数 {tool_param!r}",
                        hint=f"请调用 get_tool_signatures 核对 {tname} 的入参名（可选：{list(tool_param_specs)}），修正 parameterBindings[{act_param!r}]。",
                        details={"actionParam": act_param, "toolParam": tool_param, "validToolParams": list(tool_param_specs)},
                    )
                )
                continue

            spec = tool_param_specs[tool_param]
            item_fields = spec.get("itemFields") if isinstance(spec.get("itemFields"), dict) and spec.get("itemFields") else None
            if item_fields is not None and ref_kind == "object":
                diags.append(
                    _make_diag(
                        code="STRUCTURED_BINDING_REQUIRED",
                        severity="error",
                        action=action.api_name,
                        message=(
                            f"动作参数 {act_param}({pdef.data_type}) 绑定到带结构化字段的工具参数 {tool_param}，"
                            "不能使用字符串简写，必须显式声明 keyFields"
                        ),
                        hint=(
                            f"请将 parameterBindings[{act_param!r}] 改为 "
                            f"{{\"toolParam\": \"{tool_param}\", \"keyFields\": [...]}}（可选字段：{sorted(item_fields)}）。"
                            f"{_STRUCTURED_BINDING_HINT}"
                        ),
                        details={"actionParam": act_param, "toolParam": tool_param, "itemFields": item_fields},
                    )
                )
                continue

            if tool_param in seen_plain_tool_params:
                diags.append(
                    _make_diag(
                        code="DUPLICATE_TOOL_PARAM_BINDING",
                        severity="error",
                        action=action.api_name,
                        message=f"工具参数 {tool_param!r} 被重复绑定到动作参数 {seen_plain_tool_params[tool_param]} 与 {act_param}",
                        hint=f"每个标量/字符串简写工具参数只能绑定到一个动作参数；请合并重复参数或改用结构化 field/extract 绑定。",
                        details={"toolParam": tool_param, "actionParams": [seen_plain_tool_params[tool_param], act_param]},
                    )
                )
            seen_plain_tool_params[tool_param] = act_param
            covered_tool_params.add(tool_param)

            tool_ptype = str(spec.get("type") or "Any")
            if not _tool_type_compatible(tool_ptype, pdef.data_type, ontology):
                diags.append(
                    _make_diag(
                        code="PARAM_TYPE_INCOMPATIBLE",
                        severity="error",
                        action=action.api_name,
                        message=f"动作参数 {act_param}({pdef.data_type}) 与工具参数 {tool_param}({tool_ptype}) 类型不兼容",
                        hint=f"请调整动作参数 {act_param} 的 dataType 以匹配工具参数类型 {tool_ptype}。",
                        details={"actionParam": act_param, "actionType": pdef.data_type, "toolParam": tool_param, "toolType": tool_ptype},
                    )
                )
        else:
            assert isinstance(binding, StructuredParamBinding)
            tool_param = binding.tool_param
            if tool_param not in tool_param_specs:
                diags.append(
                    _make_diag(
                        code="UNKNOWN_TOOL_PARAM",
                        severity="error",
                        action=action.api_name,
                        message=f"toolBinding 将动作参数 {act_param} 映射到了工具 {tname} 不存在的参数 {tool_param!r}",
                        hint=f"请调用 get_tool_signatures 核对 {tname} 的入参名（可选：{list(tool_param_specs)}），修正 toolParam。",
                        details={"actionParam": act_param, "toolParam": tool_param, "validToolParams": list(tool_param_specs)},
                    )
                )
                continue

            spec = tool_param_specs[tool_param]
            tool_ptype = str(spec.get("type") or "Any")
            item_fields = spec.get("itemFields") if isinstance(spec.get("itemFields"), dict) and spec.get("itemFields") else None
            covered_tool_params.add(tool_param)

            selector_key = (
                tool_param,
                tuple(binding.key_fields) if binding.key_fields is not None else None,
                binding.field,
                binding.extract,
            )
            if selector_key in seen_struct_selectors:
                diags.append(
                    _make_diag(
                        code="DUPLICATE_TOOL_PARAM_BINDING",
                        severity="error",
                        action=action.api_name,
                        message=f"工具参数 {tool_param} 的相同结构化选择器被重复绑定到 {seen_struct_selectors[selector_key]} 与 {act_param}",
                        hint="请删除重复的参数或为同一列表参数选择不同的 field/extract。",
                        details={"toolParam": tool_param, "actionParams": [seen_struct_selectors[selector_key], act_param]},
                    )
                )
            seen_struct_selectors[selector_key] = act_param

            if binding.extract == "length":
                if not _is_list_tool_type(tool_ptype):
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 的 extract='length' 仅支持列表类型参数，{tool_param} 类型为 {tool_ptype}",
                            hint=f"请改用字符串简写绑定非列表参数 {tool_param}。",
                            details={"actionParam": act_param, "toolParam": tool_param, "toolType": tool_ptype},
                        )
                    )
                elif not (ref_kind == "scalar" and ref_name in {"integer", "long"}):
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 使用 extract='length'，其 dataType 必须为 integer 或 long，实际为 {pdef.data_type}",
                            hint=f"请将参数 {act_param} 的 dataType 修改为 integer 或 long。",
                            details={"actionParam": act_param, "actionType": pdef.data_type, "toolParam": tool_param},
                        )
                    )
            elif binding.key_fields is not None:
                if item_fields is None:
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 使用了 keyFields={binding.key_fields}，但工具参数 {tool_param}({tool_ptype}) 没有 itemFields",
                            hint=f"若 {tool_param} 是 List[str] 主键列表，请直接绑定字符串 \"{tool_param}\"；{_STRUCTURED_BINDING_HINT}",
                            details={"actionParam": act_param, "toolParam": tool_param, "toolType": tool_ptype},
                        )
                    )
                elif ref_kind != "object":
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 使用 keyFields，其 dataType 必须为 objectReference<T>，实际为 {pdef.data_type}",
                            hint=f"请将 {act_param} 声明为 objectReference<Entity>，或改用 field/extract 提取标量。",
                            details={"actionParam": act_param, "actionType": pdef.data_type, "toolParam": tool_param},
                        )
                    )
                elif ontology.object_type(ref_name) is None:
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 引用的目标对象类型 {ref_name} 不存在",
                            hint=f"请先调用 upsert_object_type 创建 {ref_name}，再重新提交动作。",
                            details={"actionParam": act_param, "objectType": ref_name, "toolParam": tool_param},
                        )
                    )
                else:
                    missing_kf = [f for f in binding.key_fields if f not in item_fields]
                    if len(binding.key_fields) != len(set(binding.key_fields)):
                        diags.append(
                            _make_diag(
                                code="INVALID_STRUCTURED_BINDING",
                                severity="error",
                                action=action.api_name,
                                message=f"动作参数 {act_param} 的 keyFields 存在重复字段：{binding.key_fields}",
                                hint=f"请去除重复字段并仅引用 {tool_param}.itemFields 中的字段（可选：{sorted(item_fields)}）。",
                                details={"actionParam": act_param, "toolParam": tool_param, "keyFields": binding.key_fields},
                            )
                        )
                    elif missing_kf:
                        diags.append(
                            _make_diag(
                                code="INVALID_STRUCTURED_BINDING",
                                severity="error",
                                action=action.api_name,
                                message=f"动作参数 {act_param} 的 keyFields 引用了 {tool_param}.itemFields 中不存在的字段：{missing_kf}",
                                hint=f"请从 {tool_param}.itemFields 可选字段 {sorted(item_fields)} 中选择正确字段名；{_STRUCTURED_BINDING_HINT}",
                                details={"actionParam": act_param, "toolParam": tool_param, "missingKeyFields": missing_kf, "itemFields": item_fields},
                            )
                        )
            elif binding.field is not None:
                if item_fields is None:
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 使用了 field={binding.field!r}，但工具参数 {tool_param}({tool_ptype}) 没有 itemFields",
                            hint=f"请改用字符串简写绑定 \"{tool_param}\"；{_STRUCTURED_BINDING_HINT}",
                            details={"actionParam": act_param, "toolParam": tool_param, "field": binding.field},
                        )
                    )
                elif binding.field not in item_fields:
                    diags.append(
                        _make_diag(
                            code="INVALID_STRUCTURED_BINDING",
                            severity="error",
                            action=action.api_name,
                            message=f"动作参数 {act_param} 的 field={binding.field!r} 不存在于 {tool_param}.itemFields ({sorted(item_fields)})",
                            hint=f"请从 {sorted(item_fields)} 中选择有效字段名；{_STRUCTURED_BINDING_HINT}",
                            details={"actionParam": act_param, "toolParam": tool_param, "field": binding.field, "itemFields": item_fields},
                        )
                    )
                elif not _tool_type_compatible(item_fields[binding.field], pdef.data_type, ontology):
                    diags.append(
                        _make_diag(
                            code="PARAM_TYPE_INCOMPATIBLE",
                            severity="error",
                            action=action.api_name,
                            message=(
                                f"动作参数 {act_param}({pdef.data_type}) 与 "
                                f"{tool_param}.{binding.field}({item_fields[binding.field]}) 类型不兼容"
                            ),
                            hint=f"请将参数 {act_param} 的 dataType 调整为与 {item_fields[binding.field]} 兼容的类型。",
                            details={"actionParam": act_param, "actionType": pdef.data_type, "toolParam": tool_param, "field": binding.field},
                        )
                    )

    missing_params = [p["name"] for p in tool_params_list if p["name"] not in covered_tool_params]
    if missing_params:
        missing_str = "、".join(missing_params)
        diags.append(
            _make_diag(
                code="MISSING_TOOL_PARAM_BINDING",
                severity="error",
                action=action.api_name,
                message=f"动作 {action.api_name} 的 toolBinding 遗漏了工具 {tname} 的参数：{missing_params}",
                hint=f"工具 {tname} 还需要 {missing_str}；请在 parameters 中逐个声明对应参数并在 parameterBindings 中绑定。",
                details={"toolName": tname, "missingParams": missing_params},
            )
        )

    unbound_params = sorted(set(action.parameters) - set(p_bindings))
    if unbound_params:
        diags.append(
            _make_diag(
                code="UNBOUND_ACTION_PARAM",
                severity="error",
                action=action.api_name,
                message=f"动作 {action.api_name} 存在未绑定到工具 {tname} 的参数：{unbound_params}",
                hint=f"请为参数 {unbound_params} 在 parameterBindings 中指定对应的工具参数，或删除多余动作参数。",
                details={"toolName": tname, "unboundActionParams": unbound_params},
            )
        )

    return diags


def _collect_path_comparisons(cond: Condition, out: list[tuple[str, str, Any]]) -> None:
    """递归收集条件树中的 `(路径, 比较符, 对侧操作数)` 三元组，用于缺失字段类型推断。"""
    if isinstance(cond, AllCondition):
        for c in cond.all:
            _collect_path_comparisons(c, out)
    elif isinstance(cond, AnyCondition):
        for c in cond.any:
            _collect_path_comparisons(c, out)
    elif isinstance(cond, NotCondition):
        _collect_path_comparisons(cond.not_, out)
    elif isinstance(cond, Comparison):
        if isinstance(cond.left, str):
            out.append((cond.left, cond.op, cond.right))
        if isinstance(cond.right, str):
            out.append((cond.right, cond.op, cond.left))


def _infer_type_from_comparison(op: str, peer: Any) -> str | None:
    """根据比较运算符和对侧常量字面量推断缺失属性的候选标量类型。"""
    if isinstance(peer, Const):
        val = peer.const
        if isinstance(val, bool):
            return "boolean"
        if isinstance(val, (int, float)):
            return "decimal"
        if isinstance(val, str):
            return "string"
        if op in ("in", "not_in") and isinstance(val, list) and val:
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                return "decimal"
            if all(isinstance(x, str) for x in val):
                return "string"
    if op in ("gt", "gte", "lt", "lte"):
        return "decimal"
    return None


def missing_property_diagnostics(action: ActionTypeDef, ontology: Ontology) -> list[dict[str, Any]]:
    """护栏 B：检测规则路径引用的缺失属性并反推候选类型与拼写相近属性（不自动建字段）。"""
    param_types = {k: v.data_type for k, v in action.parameters.items()}
    seen: dict[tuple[str, str], dict[str, Any]] = {}

    for sc in action.submission_criteria:
        path_cmps: list[tuple[str, str, Any]] = []
        _collect_path_comparisons(sc.condition, path_cmps)
        for path, op, peer in path_cmps:
            detail = _check_path_detail(ontology, path, param_types)
            if not detail or detail.get("kind") != "missing_property":
                continue
            ot_name = str(detail["objectType"])
            prop_name = str(detail["property"])
            inferred = _infer_type_from_comparison(op, peer)
            key = (ot_name, prop_name)
            if key in seen:
                if seen[key]["inferredType"] is None and inferred is not None:
                    seen[key]["inferredType"] = inferred
                continue
            ot = ontology.object_type(ot_name)
            existing_props = sorted(ot.properties.keys()) if ot is not None else []
            near_matches = difflib.get_close_matches(prop_name, existing_props, n=3)
            seen[key] = {
                "objectType": ot_name,
                "property": prop_name,
                "inferredType": inferred,
                "nearMatches": near_matches,
                "message": detail["message"],
            }

    diags: list[dict[str, Any]] = []
    for info in seen.values():
        ot_name = info["objectType"]
        prop_name = info["property"]
        inferred = info["inferredType"]
        near_matches = info["nearMatches"]
        inferred_part = f"（推断类型 {inferred}）" if inferred else ""
        hint = (
            f"动作 {action.api_name} 的规则引用了 {ot_name}.{prop_name}{inferred_part}，"
            f"{ot_name} 目前没有这个属性。请先用 search_sop_segments 确认 SOP 依据，"
            f"再调用 upsert_object_type 为 {ot_name} 补上该属性（附 evidence_ids），然后重新提交此动作。"
        )
        if near_matches:
            hint += f"已有相近属性 {near_matches}，这只是拼写相近，不代表语义相同；请根据 SOP 判断复用还是新建。"
        diags.append(
            _make_diag(
                code="MISSING_PROPERTY",
                severity="error",
                action=action.api_name,
                message=info["message"],
                hint=hint,
                details={
                    "objectType": ot_name,
                    "property": prop_name,
                    "inferredType": inferred,
                    "nearMatches": near_matches,
                },
            )
        )
    return diags


def _extract_objref_target(dtype: str) -> str | None:
    """从参数类型字符串中提取 objectReference<T> 的目标实体名。

    移植自 ontology_agent/ontology_agent/schema.py::_extract_objref_target，已适配 builder IR。
    """
    m = _OBJREF_RE.fullmatch((dtype or "").strip())
    return m.group(1) if m else None


def _find_fabricated_criterion_reason(
    cond: Condition,
    action: ActionTypeDef,
    ontology: Ontology | None = None,
) -> str | None:
    """检查单条条件树是否属于确定性伪谓词，命中返回英文/中文技术原因，否则返回 None。

    移植并改写自 ontology_agent/ontology_agent/schema.py::find_fabricated_criterion_reason，
    已适配 builder IR。
    """
    if isinstance(cond, (AllCondition, AnyCondition)):
        children = cond.all if isinstance(cond, AllCondition) else cond.any
        for child in children:
            hit = _find_fabricated_criterion_reason(child, action, ontology)
            if hit:
                return hit
        return None
    if isinstance(cond, NotCondition):
        return _find_fabricated_criterion_reason(cond.not_, action, ontology)
    if isinstance(cond, Comparison) and isinstance(cond.left, str):
        # 1. 对 objectReference<T> 或其主键做 non_empty 空校验
        if cond.op == "non_empty" and cond.left.startswith("param."):
            parts = cond.left.split(".")
            if len(parts) == 2:
                pdef = action.parameters.get(parts[1])
                if pdef is not None and _extract_objref_target(pdef.data_type) is not None:
                    return f"对实体引用参数 {parts[1]} 做无意义的 non_empty 校验"
            elif len(parts) == 3:
                pdef = action.parameters.get(parts[1])
                tgt = _extract_objref_target(pdef.data_type) if pdef is not None else None
                if tgt is not None:
                    ot = ontology.object_type(tgt) if ontology is not None else None
                    if (ot is not None and parts[2] == ot.primary_key) or (ot is None and parts[2].lower().endswith("id")):
                        return f"对已解析实体的主键 {cond.left} 做无意义的 non_empty 校验"
        # 2. 左右同一路径的恒真比较
        if isinstance(cond.right, str) and cond.left == cond.right and cond.op in {"eq", "gte", "lte"}:
            return f"左右操作数相同的恒真比较 {cond.left} {cond.op} {cond.right}"
        # 3. 两个不同实体的主键互相比较
        if (
            ontology is not None
            and isinstance(cond.right, str)
            and cond.left.startswith("param.")
            and cond.right.startswith("param.")
        ):
            lp = cond.left.split(".")
            rp = cond.right.split(".")
            if len(lp) == 3 and len(rp) == 3:
                ltgt = _extract_objref_target(action.parameters[lp[1]].data_type) if lp[1] in action.parameters else None
                rtgt = _extract_objref_target(action.parameters[rp[1]].data_type) if rp[1] in action.parameters else None
                if ltgt and rtgt and ltgt != rtgt:
                    lot = ontology.object_type(ltgt)
                    rot = ontology.object_type(rtgt)
                    if lot and rot and lp[2] == lot.primary_key and rp[2] == rot.primary_key:
                        return f"跨实体主键直接比较 {ltgt}.{lp[2]} {cond.op} {rtgt}.{rp[2]}"
    return None


def pseudo_predicate_diagnostics(action: ActionTypeDef, ontology: Ontology | None) -> list[dict[str, Any]]:
    """护栏 C：拦截编造的伪谓词规则（主键 non_empty、恒真比较、跨实体主键对比）。"""
    diags: list[dict[str, Any]] = []
    for sc in action.submission_criteria:
        reason = _find_fabricated_criterion_reason(sc.condition, action, ontology)
        if reason:
            diags.append(
                _make_diag(
                    code="PSEUDO_PREDICATE",
                    severity="error",
                    action=action.api_name,
                    message=f"动作 {action.api_name} 条件 {sc.criterion_id} 命中伪谓词（{reason}）",
                    hint="该条件不提供任何业务约束。如果 SOP 条款无法用 DSL 表达，请改写到 unformalized_criteria 并说明原因。",
                    details={"criterionId": sc.criterion_id, "reason": reason},
                )
            )
    return diags


def _iter_comparisons(cond: Condition):
    """递归遍历条件树中的所有 Comparison 叶子节点。"""
    if isinstance(cond, AllCondition):
        for child in cond.all:
            yield from _iter_comparisons(child)
    elif isinstance(cond, AnyCondition):
        for child in cond.any:
            yield from _iter_comparisons(child)
    elif isinstance(cond, NotCondition):
        yield from _iter_comparisons(cond.not_)
    elif isinstance(cond, Comparison):
        yield cond


def path_and_const_diagnostics(action: ActionTypeDef, ontology: Ontology | None) -> list[dict[str, Any]]:
    """检查路径字面量错包进 const 与二元比较中的裸实体引用（2 段 param.X 路径）。"""
    diags: list[dict[str, Any]] = []
    seen_const: set[tuple[str, str]] = set()
    seen_bare: set[tuple[str, str]] = set()
    for sc in action.submission_criteria:
        for cmp_node in _iter_comparisons(sc.condition):
            # 1. PATH_LIKE_CONSTANT：禁止把 param./session./user./now() 包进 {"const": ...}
            for side in (cmp_node.left, cmp_node.right):
                if isinstance(side, Const) and isinstance(side.const, str):
                    val = side.const.strip()
                    if val.startswith(("param.", "session.", "user.")) or val == "now()":
                        key = (sc.criterion_id, val)
                        if key not in seen_const:
                            seen_const.add(key)
                            diags.append(
                                _make_diag(
                                    code="PATH_LIKE_CONSTANT",
                                    severity="error",
                                    action=action.api_name,
                                    message=(
                                        f"动作 {action.api_name} 条件 {sc.criterion_id} 将路径/表达式 {val!r} 错误包裹进了 const"
                                    ),
                                    hint=(
                                        f"把路径或表达式包进 {{\"const\": ...}} 会退化为普通字符串字面量比较；"
                                        f"请去掉 const 外壳，直接写成字符串 \"{val}\"。"
                                    ),
                                    details={"criterionId": sc.criterion_id, "value": val},
                                )
                            )
            # 2. BARE_OBJECT_REF_PATH：二元比较禁止停留在 2 段的裸实体引用 param.<pname>
            # 一元运算（如 non_empty）保留给 PSEUDO_PREDICATE 处理，互不干扰。
            if cmp_node.op not in UNARY_OPS:
                for side in (cmp_node.left, cmp_node.right):
                    if isinstance(side, str) and side.startswith("param."):
                        parts = side.split(".")
                        if len(parts) == 2:
                            pname = parts[1]
                            pdef = action.parameters.get(pname)
                            tgt = _extract_objref_target(pdef.data_type) if pdef is not None else None
                            if tgt is not None:
                                key = (sc.criterion_id, side)
                                if key not in seen_bare:
                                    seen_bare.add(key)
                                    ot = ontology.object_type(tgt) if ontology is not None else None
                                    pk_name = ot.primary_key if ot is not None else "id"
                                    diags.append(
                                        _make_diag(
                                            code="BARE_OBJECT_REF_PATH",
                                            severity="error",
                                            action=action.api_name,
                                            message=(
                                                f"动作 {action.api_name} 条件 {sc.criterion_id} 对实体引用 {side} "
                                                f"({tgt}) 进行了裸对象二元比较"
                                            ),
                                            hint=(
                                                f"参数 {pname} 是 objectReference<{tgt}>，不能直接拿对象引用本身做二元比较，"
                                                f"请继续点取具体属性（例如 \"param.{pname}.{pk_name}\"）。"
                                            ),
                                            details={
                                                "criterionId": sc.criterion_id,
                                                "path": side,
                                                "param": pname,
                                                "targetObjectType": tgt,
                                            },
                                        )
                                    )
    return diags


_ROLE_PREFIX_RE = re.compile(
    r"^(?:(?:new|old|target|source|refund|returned|original|current)_|"
    r"(?:new|old|target|source|refund|returned|original|current)(?=[A-Z]))"
)


def _normalize_id_token(name: str) -> str:
    """将工具参数名或动作参数名归一化为无前缀小写标识串，用于匹配实体主键。"""
    s = name.strip()
    if s.endswith("_ids"):
        s = s[:-4] + "_id"
    elif s.endswith("Ids"):
        s = s[:-3] + "Id"
    while True:
        nxt = _ROLE_PREFIX_RE.sub("", s, count=1)
        if nxt == s:
            break
        s = nxt
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _has_state_props(ot_name: str, ontology: Ontology) -> bool:
    """判断实体是否拥有非主键状态属性或参与了关系（排除孤立单主键空壳实体）。"""
    ot = ontology.object_type(ot_name)
    if ot is None:
        return False
    if any(p != ot.primary_key for p in ot.properties):
        return True
    return any(
        lt.source_object_type == ot_name or lt.target_object_type == ot_name
        for lt in ontology.link_types
    )


def entity_ref_promotion_diagnostics(action: ActionTypeDef, ontology: Ontology) -> list[dict[str, Any]]:
    """检测本应提升为 objectReference<Entity> 却退化为 string / array<string> 的参数。"""
    if action.tool_binding is None or not ontology.object_types:
        return []
    pk_map: list[tuple[str, str, str]] = []
    for ot in ontology.object_types:
        if not _has_state_props(ot.api_name, ontology):
            continue
        norm_pk = _normalize_id_token(ot.primary_key)
        if norm_pk:
            pk_map.append((norm_pk, ot.api_name, ot.primary_key))
    if not pk_map:
        return []

    diags: list[dict[str, Any]] = []
    act_norm = re.sub(r"[^a-z0-9]", "", action.api_name.lower())
    is_creation = action.api_name.startswith(("create-", "register-", "add-"))

    for pname, pdef in action.parameters.items():
        if pdef.data_type not in {"string", "array<string>"}:
            continue
        binding_val = action.tool_binding.parameter_bindings.get(pname)
        if not isinstance(binding_val, str) or not binding_val.strip():
            continue
        tool_param = binding_val.strip()
        cand_tokens = {_normalize_id_token(pname), _normalize_id_token(tool_param)} - {""}
        matched_ot: tuple[str, str] | None = None
        for norm_pk, ot_name, ot_pk in pk_map:
            if norm_pk in cand_tokens:
                matched_ot = (ot_name, ot_pk)
                break
        if matched_ot is None:
            continue
        ot_name, ot_pk = matched_ot
        ot_norm = re.sub(r"[^a-z0-9]", "", ot_name.lower())
        if is_creation and ot_norm in act_norm:
            continue
        diags.append(
            _make_diag(
                code="ENTITY_REF_NOT_PROMOTED",
                severity="error",
                action=action.api_name,
                message=(
                    f"动作 {action.api_name} 参数 {pname}（绑定 {tool_param}，类型 {pdef.data_type}）"
                    f"匹配实体 {ot_name} 的主键 {ot_pk}，但未提升为实体引用"
                ),
                hint=(
                    f"请将参数 {pname} 的 dataType 改为单值 \"objectReference<{ot_name}>\""
                    f"（即使上游工具参数 {tool_param} 是 List[str]，动作参数也必须声明为单值 objectReference<{ot_name}> "
                    f"并保持字符串简写绑定 \"{tool_param}\"，运行时会自动逐元素展开校验），"
                    f"并检查补充涉及 {ot_name} 的状态/归属/跨对象比较规则。"
                ),
                details={
                    "param": pname,
                    "toolParam": tool_param,
                    "currentType": pdef.data_type,
                    "targetObjectType": ot_name,
                    "primaryKey": ot_pk,
                },
            )
        )
    return diags


def run_action_commit_guards(
    action: ActionTypeDef,
    ontology: Ontology,
    tool_signatures: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """依次运行签名对齐、路径/常量/裸引用、实体提升、字段缺口与伪谓词护栏，返回 `(errors, warnings)`。"""
    all_diags: list[dict[str, Any]] = []
    all_diags.extend(tool_binding_diagnostics(action, ontology, tool_signatures))
    all_diags.extend(path_and_const_diagnostics(action, ontology))
    all_diags.extend(entity_ref_promotion_diagnostics(action, ontology))
    all_diags.extend(missing_property_diagnostics(action, ontology))
    all_diags.extend(pseudo_predicate_diagnostics(action, ontology))
    errors = [d for d in all_diags if d.get("severity") == "error"]
    warnings = [d for d in all_diags if d.get("severity") == "warning"]
    return errors, warnings
