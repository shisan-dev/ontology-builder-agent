"""动词优先动作清单数据结构与确定性骨架生成器。"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import Field

from ontology_builder.retrieval.ingest import normalize_stored_signature

from .ir import IRModel, KEBAB

VerbPlanStatus = Literal["pending", "done", "failed", "orphaned", "needs_review", "skipped"]


class VerbPlanParam(IRModel):
    """动作清单中的单个参数定义（直接取自归一化工具签名）。"""

    name: str = Field(min_length=1)
    type: str = "Any"
    item_fields: dict[str, str] | None = None


class FormalPreconditionSpec(IRModel):
    """可形式化为条件 DSL 的前置条件规格。"""

    summary: str = Field(min_length=1)
    referenced_paths: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class UnformalizedPreconditionSpec(IRModel):
    """无法形式化为条件 DSL 的前置条件规格（后续写入 unformalized_criteria）。"""

    text: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class StateEffectSpec(IRModel):
    """动作执行后对实体/属性产生的预期状态变更。"""

    target: str = Field(min_length=1)
    writes: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class VerbPlanItem(IRModel):
    """单条待建模/已建模写动作的动词清单条目。"""

    action_api_name: str = Field(pattern=KEBAB)
    tool_name: str = Field(min_length=1)
    status: VerbPlanStatus = "pending"
    parameters: list[VerbPlanParam] = Field(default_factory=list)
    formal_preconditions: list[FormalPreconditionSpec] = Field(default_factory=list)
    unformalized_preconditions: list[UnformalizedPreconditionSpec] = Field(default_factory=list)
    state_effects: list[StateEffectSpec] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    last_error: str = ""


def _to_kebab(raw: str) -> str:
    """将任意工具/动作名称规整为符合 KEBAB 规范的 kebab-case 标识。"""
    s = (raw or "").strip()
    if re.fullmatch(KEBAB, s):
        return s
    # 先切分驼峰边界，再将非字母数字统一替换成连字符
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    if not s or not s[0].isalpha():
        s = f"action-{s}" if s else "action"
    return s


def build_verb_plan_skeleton(
    tool_signatures: Any,
    existing: list[VerbPlanItem] | None = None,
    *,
    refresh: bool = False,
) -> list[VerbPlanItem]:
    """第一步（确定性）：仅从 kind='write' 的工具签名生成 VerbPlanItem 骨架。

    - 读工具（kind='read'）与未分类工具（kind='unknown'）不生成条目；
    - refresh=False 时：已存在同 action_api_name 的条目保持原样不重复创建；
    - refresh=True 时：按当前写工具重新生成骨架，但保留原有 status='done' 的完成状态。
    """
    raw_list: list[dict[str, Any]] = []
    if isinstance(tool_signatures, list):
        raw_list = [s for s in tool_signatures if isinstance(s, dict)]
    elif isinstance(tool_signatures, dict):
        bucket = tool_signatures.get("writeTools")
        if isinstance(bucket, list):
            for s in bucket:
                if isinstance(s, dict):
                    entry = dict(s)
                    entry.setdefault("kind", "write")
                    entry.setdefault("kindSource", "explicit")
                    raw_list.append(entry)

    skeleton_from_writes: list[VerbPlanItem] = []
    seen_new_apis: set[str] = set()
    for raw_sig in raw_list:
        sig = normalize_stored_signature(raw_sig)
        if not sig.get("name") or sig.get("kind") != "write":
            continue
        action_api = _to_kebab(str(sig.get("actionApiName") or sig["name"]))
        if action_api in seen_new_apis:
            continue
        seen_new_apis.add(action_api)

        params = [
            VerbPlanParam(
                name=str(p["name"]),
                type=str(p.get("type") or "Any"),
                item_fields=dict(p["itemFields"]) if isinstance(p.get("itemFields"), dict) else None,
            )
            for p in (sig.get("parameters") or [])
            if isinstance(p, dict) and p.get("name")
        ]
        skeleton_from_writes.append(
            VerbPlanItem(
                action_api_name=action_api,
                tool_name=str(sig["name"]),
                status="pending",
                parameters=params,
            )
        )

    old_items = list(existing or [])
    if refresh:
        done_apis = {item.action_api_name for item in old_items if item.status == "done"}
        refreshed: list[VerbPlanItem] = []
        for item in skeleton_from_writes:
            if item.action_api_name in done_apis:
                refreshed.append(item.model_copy(update={"status": "done"}))
            else:
                refreshed.append(item)
        return refreshed

    merged = list(old_items)
    existing_apis = {item.action_api_name for item in merged}
    for item in skeleton_from_writes:
        if item.action_api_name not in existing_apis:
            merged.append(item)
            existing_apis.add(item.action_api_name)
    return merged
