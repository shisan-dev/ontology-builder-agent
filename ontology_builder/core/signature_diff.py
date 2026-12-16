"""工具签名增量对比与动作清单状态同步（仅标记清单与告警，绝不自动删改已建动作）。"""
from __future__ import annotations

from typing import Any

from ontology_builder.retrieval.ingest import normalize_stored_signature

from .verb_plan import VerbPlanItem, VerbPlanParam, build_verb_plan_skeleton


def _empty_diff() -> dict[str, Any]:
    return {"addedTools": [], "removedTools": [], "changedTools": []}


def diff_tool_signatures(
    old: list[dict[str, Any]],
    new: list[dict[str, Any]],
    *,
    replace_all: bool = False,
) -> dict[str, Any]:
    """对比旧工具签名与新上传签名，返回 addedTools / removedTools / changedTools。

    默认增量上传模式（replace_all=False）下，未出现在新上传文件中的旧工具不视为删除；
    仅当显式传入 replace_all=True 时，才将旧集合中有而新集合中无的工具放入 removedTools。
    """
    old_map: dict[str, dict[str, Any]] = {}
    for raw in old:
        if isinstance(raw, dict) and raw.get("name"):
            norm = normalize_stored_signature(raw)
            old_map[norm["name"]] = norm

    new_map: dict[str, dict[str, Any]] = {}
    for raw in new:
        if isinstance(raw, dict) and raw.get("name"):
            norm = normalize_stored_signature(raw)
            new_map[norm["name"]] = norm

    added_tools = [name for name in new_map if name not in old_map]
    removed_tools = [name for name in old_map if name not in new_map] if replace_all else []
    changed_tools: list[dict[str, Any]] = []

    for name, new_sig in new_map.items():
        if name not in old_map:
            continue
        old_sig = old_map[name]
        old_params = {
            str(p["name"]): p
            for p in (old_sig.get("parameters") or [])
            if isinstance(p, dict) and p.get("name")
        }
        new_params = {
            str(p["name"]): p
            for p in (new_sig.get("parameters") or [])
            if isinstance(p, dict) and p.get("name")
        }

        added_params = [p for p in new_params if p not in old_params]
        removed_params = [p for p in old_params if p not in new_params]
        type_changed: list[dict[str, Any]] = []
        for pname, new_p in new_params.items():
            if pname not in old_params:
                continue
            old_p = old_params[pname]
            old_t = str(old_p.get("type") or "Any")
            new_t = str(new_p.get("type") or "Any")
            old_fields = old_p.get("itemFields")
            new_fields = new_p.get("itemFields")
            if old_t != new_t or old_fields != new_fields:
                old_repr = old_t if old_t != new_t else f"{old_t}({old_fields})"
                new_repr = new_t if old_t != new_t else f"{new_t}({new_fields})"
                type_changed.append({"param": pname, "old": old_repr, "new": new_repr})

        kind_changed: dict[str, str] | None = None
        # 若旧记录为 user 人工设定，增量覆盖时会保留 user 设定，故不误报启发式差异
        preserved_user_kind = old_sig.get("kindSource") == "user" and new_sig.get("kindSource") != "user"
        if not preserved_user_kind and old_sig.get("kind") != new_sig.get("kind"):
            kind_changed = {"old": str(old_sig.get("kind")), "new": str(new_sig.get("kind"))}

        if added_params or removed_params or type_changed or kind_changed:
            changed_tools.append(
                {
                    "name": name,
                    "addedParams": added_params,
                    "removedParams": removed_params,
                    "typeChanged": type_changed,
                    "kindChanged": kind_changed,
                }
            )

    return {
        "addedTools": added_tools,
        "removedTools": removed_tools,
        "changedTools": changed_tools,
    }


def apply_signature_diff_to_verb_plan(
    verb_plan: list[VerbPlanItem],
    merged_signatures: list[dict[str, Any]],
    diff: dict[str, Any],
) -> list[VerbPlanItem]:
    """将签名 diff 反映到现有 VerbPlanItem 状态上，绝不自动删除或修改已建好的 ActionType。"""
    if not verb_plan:
        return []

    sig_by_name: dict[str, dict[str, Any]] = {}
    for raw in merged_signatures:
        if isinstance(raw, dict) and raw.get("name"):
            norm = normalize_stored_signature(raw)
            sig_by_name[norm["name"]] = norm

    removed_set = set(diff.get("removedTools") or [])
    changed_by_name = {
        str(c["name"]): c
        for c in (diff.get("changedTools") or [])
        if isinstance(c, dict) and c.get("name")
    }

    updated: list[VerbPlanItem] = []
    for item in verb_plan:
        if item.tool_name in removed_set:
            updated.append(
                item.model_copy(
                    update={
                        "status": "orphaned",
                        "last_error": f"工具 {item.tool_name} 在全量替换上传后已移除，请向用户确认是否删除对应动作。",
                    }
                )
            )
            continue

        chg = changed_by_name.get(item.tool_name)
        sig = sig_by_name.get(item.tool_name)
        if chg is not None and sig is not None and sig.get("kind") == "write":
            has_param_change = bool(
                chg.get("addedParams") or chg.get("removedParams") or chg.get("typeChanged")
            )
            if has_param_change:
                parts: list[str] = []
                if chg.get("addedParams"):
                    parts.append(f"新增参数 {chg['addedParams']}")
                if chg.get("removedParams"):
                    parts.append(f"移除参数 {chg['removedParams']}")
                if chg.get("typeChanged"):
                    parts.append(f"参数类型变化 {[t['param'] for t in chg['typeChanged']]}")
                new_params = [
                    VerbPlanParam(
                        name=str(p["name"]),
                        type=str(p.get("type") or "Any"),
                        item_fields=dict(p["itemFields"]) if isinstance(p.get("itemFields"), dict) else None,
                    )
                    for p in (sig.get("parameters") or [])
                    if isinstance(p, dict) and p.get("name")
                ]
                updated.append(
                    item.model_copy(
                        update={
                            "status": "needs_review",
                            "last_error": "签名变更：" + "；".join(parts),
                            "parameters": new_params,
                        }
                    )
                )
                continue

        updated.append(item)

    added_names = set(diff.get("addedTools") or [])
    if added_names:
        added_write_sigs = [
            sig_by_name[name]
            for name in diff.get("addedTools") or []
            if name in sig_by_name and sig_by_name[name].get("kind") == "write"
        ]
        if added_write_sigs:
            updated = build_verb_plan_skeleton(added_write_sigs, updated, refresh=False)

    return updated
