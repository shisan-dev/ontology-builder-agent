"""动作清单批量模型补全与反向模式诱导器（01-verbs + 02-induce）。

参考并改写自 ontology_agent/ontology_agent/verb_builder.py::VERB_STAGE_INSTRUCTIONS["01-verbs"] 与 schema 诱导流程，
已适配 builder 骨架补全与 IR 确定性落盘模式。
"""
from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

from pydantic import ValidationError

from ontology_builder.core.verb_plan import (
    FormalPreconditionSpec,
    StateEffectSpec,
    UnformalizedPreconditionSpec,
    VerbPlanItem,
)
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, Segment
from ontology_builder.retrieval.ingest import normalize_stored_signature

SOP_FULL_CHAR_LIMIT = 24000
SOP_PREFIX_CHAR_LIMIT = 8000

_VERB_ENRICH_SYSTEM_PROMPT = """你是可执行本体动作规划师（Verb-First Action Planner）。
参考并改写自 ActOnto Stage 01-verbs：根据给定写工具骨架、只读工具摘要与 SOP 原文段落，为每个给定动作补全前置条件、不可形式化条款、预期状态变更与证据段落 ID。

严格约束：
1. **只补全给定骨架**：严禁新增骨架之外的动作，严禁修改 actionApiName、toolName 与 parameters。
2. **充分使用条件 DSL（能形式化就必须放入 formalPreconditions，严禁保守退避）**：
   当前执行层条件 DSL 原生支持 `Comparison`（`eq / neq / lt / lte / gt / gte / in / not_in / contains / is_null / non_empty`）与逻辑组合 `all / any / not`，完整表达能力如下：
   - **会话上下文（仅限这 2 个合法路径）**：
     * `session.authenticatedUserId`：凡 SOP 要求“先认证请求人身份、仅操作当前会话本人记录”时，必须形式化为本人归属比较（例如 `session.authenticatedUserId eq param.workOrder.requesterId` 或 `session.authenticatedUserId eq param.requester.requesterId`）。
     * `session.userConfirmed`：凡 SOP 要求“执行写操作前列出详情并获得请求人明确确认（如 yes）”时，【必须】形式化为 `session.userConfirmed eq true`，绝不允许以“属于对话交互状态”为由推入 unformalizedPreconditions！
   - **标量入参校验**：枚举限制（`param.reason in ["damaged", "obsolete"]`）、相等/不等、数值比较、必填文本非空（`param.locationLine1 non_empty`）。
   - **实体引用提升与 `List[str]` 单值展开约定**：
     * 写工具入参若是业务实体主键（如 `work_order_id`、`voucher_id`）或实体主键列表（如 `old_part_ids: List[str]`、`new_part_ids: List[str]`），在动作层一律提升为【单值】 `objectReference<Entity>`（例如 `oldPart: objectReference<SparePart>`、`newPart: objectReference<SparePart>`、`voucher: objectReference<FundingVoucher>`），运行时自动对列表逐元素/逐对展开校验。
     * 因此，“新旧备件须属于同一设备型号（`param.newPart.modelId eq param.oldPart.modelId`）”、“新旧备件须不同（`param.newPart.partId neq param.oldPart.partId`）”、“新备件可用（`param.newPart.available eq true`）”、“新凭证须不同于原凭证（`param.voucher.voucherId neq param.workOrder.voucherId`）”、“凭证须归属该工单申请人本人（`param.voucher.requesterId eq param.workOrder.requesterId`）”全部是单步属性比较，【100% 必须放入 formalPreconditions】！
   - **逻辑组合 `all / any / not` 与字段阈值直接比较（不是算术）**：
     * 若 SOP 要求“若改用储值券，余额须足以覆盖工单总额”：`any[param.voucher.sourceType neq "voucher", param.voucher.balance gte param.workOrder.totalAmount]`（直接比较两个字段大小，不含加减乘除，【必须】放入 formalPreconditions！）。
     * 若 SOP 要求“退回原经费凭证，或退回申请人名下已有储值券”：`any[param.voucher.voucherId eq param.workOrder.voucherId, all[param.voucher.sourceType eq "voucher", param.voucher.requesterId eq param.workOrder.requesterId]]`，【必须】放入 formalPreconditions！
   - **一次性动作的当下状态准入**：若 SOP 写“此操作在 X 状态下仅能调用一次，调用后状态变为 X_modified”，其调用当下准入条件就是状态等于 `X`（状态变更后自然无法二次通过），必须把状态等于 `X` 放入 formalPreconditions。
3. **严格限制 `unformalizedPreconditions` 白名单（只有真正超出无算术单步 DSL 时才允许放入）**：
   `reason` 必须明确属于以下五类之一：
   - 跨属性加减乘除算术（如“储值券余额需覆盖新旧备件价格差 `new.price - old.price`”；注意与标量总额直接比大小不是算术）；
   - 对话意图完备性检查（如“确认请求人在单次调用前一次性列全所有待变更条目”）；
   - 多端集合聚合过滤（无标量汇总字段支撑的集合内元素计数或求和）；
   - 多分支 OR 析取中确有某一分支包含算术或时间窗计算（此时整条析取放入 unformalizedPreconditions，勿拆半）；
   - 纯线下/外部系统核验或系统无状态支撑的口头事实。
4. **证据可追溯**：所有 `evidenceIds` 必须引用输入 SOP 段落中真实存在的段落编号（如 S1, S2）。结合只读工具签名摘要识别系统中存在的权威实体与属性，写出准确的 `param.<camelParam>.<prop>` 路径。
5. 输出严格 JSON（不要附带解释文字）：
{
  "verbFrames": [
    {
      "actionApiName": "必须严格匹配给定骨架中的 actionApiName",
      "formalPreconditions": [
        {"summary": "中文说明", "referencedPaths": ["param.workOrder.status"], "evidenceIds": ["S1"]}
      ],
      "unformalizedPreconditions": [
        {"text": "原文规则", "reason": "为何无法用无算术单步 DSL 表达", "evidenceIds": ["S2"]}
      ],
      "stateEffects": [
        {"target": "WorkOrder", "writes": ["status"], "evidenceIds": ["S1"]}
      ],
      "evidenceIds": ["S1"]
    }
  ]
}"""


_SCHEMA_INDUCE_SYSTEM_PROMPT = """你是可执行本体反向模式诱导师（Stage 02-induce Schema Inducer）。
根据已补全的动作清单 `verbFrames`、全部写工具与只读工具签名以及 SOP 原文，一次性反向诱导最小完备的实体对象（objectTypes）、实体关系（linkTypes）、只读锚点（readOnlyAnchors）与全局治理策略（principalObjectType / requireWriteConfirmation）。

严格设计准则：
1. **完整识别领域实体**：
   - 凡 writeTools / readTools 参数中出现 `*_id` / `*_ids` 或 `get_*_details` / `list_all_*` 指向的领域对象，且在 `verbFrames` 的 `referencedPaths` / `stateEffects` 或 SOP 中拥有属性、状态或归属约束（例如申请人 `Requester`、工单 `WorkOrder`、设备型号 `EquipmentModel`、规格备件 `SparePart`、经费凭证 `FundingVoucher`），都必须建立独立的 `ObjectType`（PascalCase）及主键（camelCase）。
   - 禁止漏建被列表 ID（如 `*_ids: List[str]`）或外键 ID（如 `*_voucher_id`）引用的实体！
2. **零僵尸字段铁律（严控冗余）**：
   `ObjectType.properties` 【只允许】声明以下四类属性：
   (a) 主键 `primaryKey`（`required: true`）；
   (b) `LinkType` 所需的外键 `foreignKeyProperty`（如 `requesterId`、`modelId`、`voucherId`）；
   (c) 被任意动作 `formalPreconditions` 真正读取校验的属性（如状态、总额、可用性布尔值、来源类型、余额等）或 `stateEffects` 核心状态写回属性；
   (d) 被只读工具查询过滤（`lookupProperties`）或核心认证/业务返回（`returnedProperties`）依赖的属性。
   **严禁**把仅由调用方透传给外部写工具做整块覆写、但没有任何前置条件和读工具逐字段读取的纯入参（例如多行拆分位置字段）冗余复制到实体属性表上！
3. **关系建模（linkTypes）**：
   - `ONE_TO_MANY` 时 `sourceObjectType` 为 1 端、`targetObjectType` 为多端，`foreignKeyProperty` 必须同时声明在 `targetObjectType.properties` 中。
4. **只读锚点覆盖（readOnlyAnchors）**：
   - 为【每一个】`kind="read"` 的只读工具建立至少一条锚点 `{toolName, objectType, lookupProperties, returnedProperties, evidenceIds}`。
   - 无入参列表查询 `lookupProperties` 填 `[]`，`returnedProperties` 填主键/名称等核心返回字段；
   - 复合条件查询（如按姓名与编码查询申请人）需将所有过滤字段完整列入 `lookupProperties`，并确保目标实体上声明了对应属性。
5. **全局治理策略识别**：
   - 若 SOP 要求先校验会话身份且仅允许操作本人关联数据，`principalObjectType` 填该主体实体名（如 `"Requester"`），否则填 `null`。
   - 若 SOP 要求写操作前向用户确认（如明确答复 yes），`requireWriteConfirmation` 填 `true`，否则填 `false`。
6. **允许的 `dataType` 取值**：仅限 `string`、`integer`、`long`、`decimal`、`boolean`、`date`、`timestamp`。`enum` 仅在 SOP 明确列出有限候选值时填写。
7. 输出严格 JSON（不要附带解释文字）：
{
  "principalObjectType": "Requester",
  "requireWriteConfirmation": true,
  "objectTypes": [
    {
      "apiName": "WorkOrder",
      "displayName": "工单",
      "primaryKey": "workOrderId",
      "description": "业务工单主实体",
      "properties": {
        "workOrderId": {"displayName": "工单编号", "dataType": "string", "required": true},
        "requesterId": {"displayName": "申请人编号", "dataType": "string", "required": true},
        "status": {"displayName": "工单状态", "dataType": "string", "required": true, "enum": ["pending", "completed"]}
      },
      "evidenceIds": ["S1"]
    }
  ],
  "linkTypes": [
    {
      "apiName": "requesterWorkOrders",
      "displayName": "申请人名下工单",
      "sourceObjectType": "Requester",
      "targetObjectType": "WorkOrder",
      "cardinality": "ONE_TO_MANY",
      "forwardName": "workOrders",
      "reverseName": "requester",
      "foreignKeyProperty": "requesterId",
      "evidenceIds": ["S1"]
    }
  ],
  "readOnlyAnchors": [
    {
      "toolName": "get_work_order_details",
      "objectType": "WorkOrder",
      "lookupProperties": ["workOrderId"],
      "returnedProperties": ["workOrderId", "requesterId", "status"],
      "evidenceIds": ["S1"]
    }
  ]
}"""


def _extract_json_payload(raw_text: str) -> Any:
    """从模型文本中提取 JSON（自动剥离 Markdown 代码块围栏）。"""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("模型返回为空")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


def _filter_ev_ids(
    raw_ids: Any,
    valid_seg_ids: set[str],
    invalid_out: list[str],
) -> list[str]:
    """过滤并收集不存在的 SOP 段落引用编号。"""
    if not isinstance(raw_ids, list):
        return []
    kept: list[str] = []
    for raw in raw_ids:
        sid = str(raw).strip()
        if not sid:
            continue
        if valid_seg_ids and sid not in valid_seg_ids:
            if sid not in invalid_out:
                invalid_out.append(sid)
        elif sid not in kept:
            kept.append(sid)
    return kept


def _leading_global_segment_ids(segments: list[Segment], max_count: int = 10) -> list[str]:
    """选取前置全局规范段落 ID，兼顾前 10 段完整覆盖与超长测试下的字符预算。"""
    ids: list[str] = []
    acc = 0
    for seg in segments[:max_count]:
        if ids and acc + len(seg.content) > SOP_PREFIX_CHAR_LIMIT:
            break
        ids.append(seg.segment_id)
        acc += len(seg.content)
    return ids


def _select_sop_segments(
    skeleton: list[VerbPlanItem],
    segments: list[Segment],
    retriever: HybridSegmentRetriever,
) -> tuple[list[Segment], str]:
    """当 SOP 总长不超过 24000 字符时发送全文；超出时保留前置全局段落并按动作召回前 8 段去重。"""
    total_chars = sum(len(s.content) for s in segments)
    if total_chars <= SOP_FULL_CHAR_LIMIT:
        return segments, "full"

    seg_by_id = {s.segment_id: s for s in segments}
    chosen_ids: set[str] = set(_leading_global_segment_ids(segments, max_count=10))
    for item in skeleton:
        query = f"{item.action_api_name} {item.tool_name}".strip()
        res = retriever.retrieve(query, top_k=8)
        for hit in res.get("results") or []:
            sid = str(hit.get("segmentId") or "")
            if sid in seg_by_id:
                chosen_ids.add(sid)
    selected = [s for s in segments if s.segment_id in chosen_ids]
    if not selected:
        selected = segments[:8]
    return selected, "retrieved"


def _format_tool_summaries(tool_signatures: list[dict[str, Any]] | None, kinds: set[str]) -> list[dict[str, Any]]:
    """提取指定 kind 集合的工具只读摘要（name / parameters / returnType / summary）。"""
    if not tool_signatures:
        return []
    out: list[dict[str, Any]] = []
    for raw in tool_signatures:
        if not isinstance(raw, dict):
            continue
        sig = normalize_stored_signature(raw)
        if sig.get("kind") not in kinds:
            continue
        out.append(
            {
                "name": sig["name"],
                "kind": sig["kind"],
                "parameters": sig.get("parameters") or [],
                "returnType": sig.get("returnType") or "",
                "summary": sig.get("summary") or "",
            }
        )
    return out


async def enrich_verb_plan(
    skeleton: list[VerbPlanItem],
    segments: list[Segment],
    retriever: HybridSegmentRetriever,
    llm_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Awaitable[dict[str, Any]]],
    *,
    tool_signatures: list[dict[str, Any]] | None = None,
) -> tuple[list[VerbPlanItem], dict[str, Any]]:
    """对给定动作骨架发起一次批量 LLM 调用，补全前置条件、非形式化条款与状态变更。"""
    if not skeleton:
        return [], {
            "ok": True,
            "enrichedCount": 0,
            "totalItems": 0,
            "sopMode": "none",
            "invalidEvidenceIds": [],
            "droppedUnknownActions": [],
            "usage": {},
        }
    if not segments:
        return list(skeleton), {
            "ok": True,
            "enrichedCount": 0,
            "totalItems": len(skeleton),
            "sopMode": "empty_sop",
            "invalidEvidenceIds": [],
            "droppedUnknownActions": [],
            "usage": {},
        }

    selected_segs, sop_mode = _select_sop_segments(skeleton, segments, retriever)
    skeleton_payload = [
        {
            "actionApiName": item.action_api_name,
            "toolName": item.tool_name,
            "parameters": [p.model_dump(mode="json", by_alias=True, exclude_none=True) for p in item.parameters],
        }
        for item in skeleton
    ]
    sop_block = "\n\n".join(f"[{s.segment_id}] ({s.source})\n{s.content}" for s in selected_segs)
    read_summaries = _format_tool_summaries(tool_signatures, {"read", "unknown"})
    read_block = ""
    if read_summaries:
        read_block = (
            "【只读/查询工具签名摘要（用于识别权威实体与属性，不要为此生成写动作）】\n"
            f"{json.dumps(read_summaries, ensure_ascii=False, indent=2)}\n\n"
        )
    user_prompt = (
        "【给定写工具动作骨架（不可增删动作或修改参数）】\n"
        f"{json.dumps(skeleton_payload, ensure_ascii=False, indent=2)}\n\n"
        f"{read_block}"
        "【SOP 原文段落】\n"
        f"{sop_block}"
    )

    resp = await llm_fn(
        [
            {"role": "system", "content": _VERB_ENRICH_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        None,
    )
    usage = dict(resp.get("usage") or {})

    try:
        parsed = _extract_json_payload(str(resp.get("content") or ""))
    except Exception as exc:
        return list(skeleton), {
            "ok": False,
            "error": f"批量动作清单 JSON 解析失败（已保留确定性骨架）：{exc}",
            "enrichedCount": 0,
            "totalItems": len(skeleton),
            "sopMode": sop_mode,
            "invalidEvidenceIds": [],
            "droppedUnknownActions": [],
            "usage": usage,
        }

    if isinstance(parsed, dict):
        raw_frames = parsed.get("verbFrames")
        if raw_frames is None:
            raw_frames = parsed.get("items")
    elif isinstance(parsed, list):
        raw_frames = parsed
    else:
        raw_frames = None

    if not isinstance(raw_frames, list):
        return list(skeleton), {
            "ok": False,
            "error": "批量动作清单返回结构无效（缺少 verbFrames 列表，已保留确定性骨架）",
            "enrichedCount": 0,
            "totalItems": len(skeleton),
            "sopMode": sop_mode,
            "invalidEvidenceIds": [],
            "droppedUnknownActions": [],
            "usage": usage,
        }

    valid_seg_ids = {s.segment_id for s in segments}
    skeleton_by_api = {item.action_api_name: item for item in skeleton}
    invalid_ev_ids: list[str] = []
    dropped_unknown: list[str] = []
    updates_by_api: dict[str, dict[str, Any]] = {}

    for frame in raw_frames:
        if not isinstance(frame, dict):
            continue
        api_name = str(frame.get("actionApiName") or frame.get("action_api_name") or "").strip()
        if not api_name or api_name not in skeleton_by_api:
            if api_name and api_name not in dropped_unknown:
                dropped_unknown.append(api_name)
            continue

        top_ev = _filter_ev_ids(frame.get("evidenceIds") or frame.get("evidence_ids"), valid_seg_ids, invalid_ev_ids)

        formal_list: list[FormalPreconditionSpec] = []
        raw_formal = frame.get("formalPreconditions") or frame.get("formal_preconditions") or []
        if isinstance(raw_formal, list):
            for fp in raw_formal:
                if not isinstance(fp, dict):
                    continue
                fp_ev = _filter_ev_ids(fp.get("evidenceIds") or fp.get("evidence_ids"), valid_seg_ids, invalid_ev_ids)
                try:
                    formal_list.append(
                        FormalPreconditionSpec.model_validate(
                            {
                                "summary": fp.get("summary", ""),
                                "referencedPaths": fp.get("referencedPaths") or fp.get("referenced_paths") or [],
                                "evidenceIds": fp_ev,
                            }
                        )
                    )
                except ValidationError:
                    continue

        unformal_list: list[UnformalizedPreconditionSpec] = []
        raw_unformal = frame.get("unformalizedPreconditions") or frame.get("unformalized_preconditions") or []
        if isinstance(raw_unformal, list):
            for up in raw_unformal:
                if not isinstance(up, dict):
                    continue
                up_ev = _filter_ev_ids(up.get("evidenceIds") or up.get("evidence_ids"), valid_seg_ids, invalid_ev_ids)
                try:
                    unformal_list.append(
                        UnformalizedPreconditionSpec.model_validate(
                            {
                                "text": up.get("text", ""),
                                "reason": up.get("reason", ""),
                                "evidenceIds": up_ev,
                            }
                        )
                    )
                except ValidationError:
                    continue

        effects_list: list[StateEffectSpec] = []
        raw_effects = frame.get("stateEffects") or frame.get("state_effects") or []
        if isinstance(raw_effects, list):
            for se in raw_effects:
                if not isinstance(se, dict):
                    continue
                se_ev = _filter_ev_ids(se.get("evidenceIds") or se.get("evidence_ids"), valid_seg_ids, invalid_ev_ids)
                try:
                    effects_list.append(
                        StateEffectSpec.model_validate(
                            {
                                "target": se.get("target", ""),
                                "writes": se.get("writes") or [],
                                "evidenceIds": se_ev,
                            }
                        )
                    )
                except ValidationError:
                    continue

        updates_by_api[api_name] = {
            "formal_preconditions": formal_list,
            "unformalized_preconditions": unformal_list,
            "state_effects": effects_list,
            "evidence_ids": top_ev,
        }

    enriched: list[VerbPlanItem] = []
    for item in skeleton:
        patch = updates_by_api.get(item.action_api_name)
        if patch is not None:
            enriched.append(item.model_copy(update=patch))
        else:
            enriched.append(item)

    return enriched, {
        "ok": True,
        "enrichedCount": len(updates_by_api),
        "totalItems": len(enriched),
        "sopMode": sop_mode,
        "invalidEvidenceIds": invalid_ev_ids,
        "droppedUnknownActions": dropped_unknown,
        "usage": usage,
    }


def _select_induce_segments(
    verb_plan: list[VerbPlanItem],
    tool_signatures: list[dict[str, Any]],
    segments: list[Segment],
    retriever: HybridSegmentRetriever,
) -> tuple[list[Segment], str]:
    """为 Stage 02-induce 选择 SOP 段落（<=24000 字符发全文，否则前置全局段落+按动作与读工具召回）。"""
    total_chars = sum(len(s.content) for s in segments)
    if total_chars <= SOP_FULL_CHAR_LIMIT:
        return segments, "full"

    seg_by_id = {s.segment_id: s for s in segments}
    chosen_ids: set[str] = set(_leading_global_segment_ids(segments, max_count=10))
    queries = [f"{item.action_api_name} {item.tool_name}".strip() for item in verb_plan]
    for raw in tool_signatures:
        if isinstance(raw, dict):
            sig = normalize_stored_signature(raw)
            if sig.get("kind") != "write":
                queries.append(f"{sig['name']} {sig.get('summary') or ''}".strip())
    for q in queries:
        if not q:
            continue
        res = retriever.retrieve(q, top_k=6)
        for hit in res.get("results") or []:
            sid = str(hit.get("segmentId") or "")
            if sid in seg_by_id:
                chosen_ids.add(sid)
    selected = [s for s in segments if s.segment_id in chosen_ids]
    if not selected:
        selected = segments[:10]
    return selected, "retrieved"


async def induce_schema_from_verb_plan(
    verb_plan: list[VerbPlanItem],
    tool_signatures: list[dict[str, Any]],
    segments: list[Segment],
    retriever: HybridSegmentRetriever,
    llm_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Awaitable[dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 02-induce：基于已补全动作清单与全部工具签名，用单次 LLM 调用反向诱导实体、关系、只读锚点与全局治理策略。"""
    if not verb_plan and not tool_signatures:
        return {}, {
            "ok": True,
            "sopMode": "none",
            "usage": {},
            "warnings": ["动作清单与工具签名均为空，跳过反向模式诱导。"],
        }

    selected_segs, sop_mode = _select_induce_segments(verb_plan, tool_signatures, segments, retriever)
    verb_frames_payload = [
        item.model_dump(mode="json", by_alias=True, exclude_none=True)
        for item in verb_plan
    ]
    write_summaries = _format_tool_summaries(tool_signatures, {"write"})
    read_summaries = _format_tool_summaries(tool_signatures, {"read", "unknown"})
    sop_block = "\n\n".join(f"[{s.segment_id}] ({s.source})\n{s.content}" for s in selected_segs)

    user_prompt = (
        "【已补全动作清单 verbFrames】\n"
        f"{json.dumps(verb_frames_payload, ensure_ascii=False, indent=2)}\n\n"
        "【写工具签名 writeTools】\n"
        f"{json.dumps(write_summaries, ensure_ascii=False, indent=2)}\n\n"
        "【只读/未分类工具签名 readTools / unknownTools】\n"
        f"{json.dumps(read_summaries, ensure_ascii=False, indent=2)}\n\n"
        "【SOP 原文段落】\n"
        f"{sop_block}"
    )

    resp = await llm_fn(
        [
            {"role": "system", "content": _SCHEMA_INDUCE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        None,
    )
    usage = dict(resp.get("usage") or {})

    try:
        parsed = _extract_json_payload(str(resp.get("content") or ""))
    except Exception as exc:
        return {}, {
            "ok": False,
            "error": f"反向模式诱导 JSON 解析失败：{exc}",
            "sopMode": sop_mode,
            "usage": usage,
            "warnings": [],
        }

    if not isinstance(parsed, dict):
        return {}, {
            "ok": False,
            "error": "反向模式诱导返回结构无效（根节点必须是 JSON 对象）",
            "sopMode": sop_mode,
            "usage": usage,
            "warnings": [],
        }

    return parsed, {
        "ok": True,
        "sopMode": sop_mode,
        "usage": usage,
        "warnings": [],
    }


_ALLOWED_PROPERTY_KEYS = {
    "displayName",
    "display_name",
    "dataType",
    "data_type",
    "required",
    "enum",
    "description",
    "evidenceItems",
    "evidence_items",
}


def _clean_property_spec(prop_name: str, raw_spec: Any) -> dict[str, Any]:
    """清洗单个属性字典，仅保留 PropertyDef 允许字段，避免 extra='forbid' 报错。"""
    if not isinstance(raw_spec, dict):
        return {"displayName": prop_name, "dataType": "string", "required": False}
    cleaned = {k: v for k, v in raw_spec.items() if k in _ALLOWED_PROPERTY_KEYS}
    if "displayName" not in cleaned and "display_name" not in cleaned:
        cleaned["displayName"] = prop_name
    if "dataType" not in cleaned and "data_type" not in cleaned:
        cleaned["dataType"] = "string"
    if "enum" in cleaned:
        enum_vals = cleaned["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            cleaned.pop("enum", None)
    return cleaned


def apply_induced_schema(suite: Any, induced_payload: dict[str, Any]) -> dict[str, Any]:
    """将 02-induce 诱导出的实体、关系、只读锚点与治理策略确定性容错落盘到 OntologyToolSuite。"""
    if not isinstance(induced_payload, dict) or not induced_payload:
        return {
            "ok": True,
            "objectTypesCount": 0,
            "linkTypesCount": 0,
            "readOnlyAnchorsCount": 0,
            "principalObjectType": suite.ws.principal_object_type,
            "requireWriteConfirmation": suite.ws.require_write_confirmation,
            "warnings": [],
            "skipped": [],
        }

    valid_seg_ids = {s.segment_id for s in suite.ws.segments}
    warnings: list[str] = []
    skipped: list[dict[str, Any]] = []
    object_count = 0
    link_count = 0
    anchor_count = 0

    def _safe_ev(raw_ev: Any) -> list[str]:
        bad: list[str] = []
        filtered = _filter_ev_ids(raw_ev, valid_seg_ids, bad)
        if bad:
            warnings.append(f"已忽略不存在的证据编号：{', '.join(bad)}")
        return filtered

    # 1. 落盘 ObjectTypes（保证主键存在且剥离 extra 属性键）
    raw_objects = induced_payload.get("objectTypes") or induced_payload.get("object_types") or []
    if isinstance(raw_objects, list):
        for raw_ot in raw_objects:
            if not isinstance(raw_ot, dict):
                continue
            api_name = str(raw_ot.get("apiName") or raw_ot.get("api_name") or "").strip()
            if not api_name:
                continue
            display_name = str(raw_ot.get("displayName") or raw_ot.get("display_name") or api_name).strip() or api_name
            primary_key = str(raw_ot.get("primaryKey") or raw_ot.get("primary_key") or "id").strip() or "id"
            raw_props = raw_ot.get("properties")
            cleaned_props: dict[str, dict[str, Any]] = {}
            if isinstance(raw_props, dict):
                for pname, pspec in raw_props.items():
                    key = str(pname).strip()
                    if key:
                        cleaned_props[key] = _clean_property_spec(key, pspec)
            if primary_key not in cleaned_props:
                cleaned_props[primary_key] = {
                    "displayName": primary_key,
                    "dataType": "string",
                    "required": True,
                }
            ev_ids = _safe_ev(raw_ot.get("evidenceIds") or raw_ot.get("evidence_ids"))
            try:
                suite.upsert_object_type(
                    api_name=api_name,
                    display_name=display_name,
                    primary_key=primary_key,
                    properties=cleaned_props,
                    description=str(raw_ot.get("description") or ""),
                    evidence_ids=ev_ids,
                )
                object_count += 1
            except Exception as exc:
                msg = f"跳过 ObjectType {api_name}：{exc}"
                warnings.append(msg)
                skipped.append({"kind": "objectType", "name": api_name, "error": str(exc)})

    # 2. 落盘 LinkTypes（若目标实体缺外键先安全补齐）
    raw_links = induced_payload.get("linkTypes") or induced_payload.get("link_types") or []
    if isinstance(raw_links, list):
        for raw_lt in raw_links:
            if not isinstance(raw_lt, dict):
                continue
            api_name = str(raw_lt.get("apiName") or raw_lt.get("api_name") or "").strip()
            src_name = str(raw_lt.get("sourceObjectType") or raw_lt.get("source_object_type") or "").strip()
            tgt_name = str(raw_lt.get("targetObjectType") or raw_lt.get("target_object_type") or "").strip()
            if not (api_name and src_name and tgt_name):
                continue
            fk_prop = raw_lt.get("foreignKeyProperty") or raw_lt.get("foreign_key_property")
            fk_prop_str = str(fk_prop).strip() if fk_prop is not None and str(fk_prop).strip() else None
            src_ot = suite.ws.ontology.object_type(src_name)
            tgt_ot = suite.ws.ontology.object_type(tgt_name)
            if src_ot is None or tgt_ot is None:
                msg = f"跳过 LinkType {api_name}：源实体 {src_name} 或目标实体 {tgt_name} 不存在"
                warnings.append(msg)
                skipped.append({"kind": "linkType", "name": api_name, "error": msg})
                continue
            if fk_prop_str and fk_prop_str not in tgt_ot.properties:
                existing_props = {
                    pname: pdef.model_dump(mode="json", by_alias=True, exclude_none=True)
                    for pname, pdef in tgt_ot.properties.items()
                }
                existing_props[fk_prop_str] = {
                    "displayName": fk_prop_str,
                    "dataType": "string",
                    "required": False,
                }
                try:
                    suite.upsert_object_type(
                        api_name=tgt_ot.api_name,
                        display_name=tgt_ot.display_name,
                        primary_key=tgt_ot.primary_key,
                        properties=existing_props,
                        description=tgt_ot.description,
                    )
                except Exception as exc:
                    warnings.append(f"为 LinkType {api_name} 自动补外键 {tgt_name}.{fk_prop_str} 失败：{exc}")
            ev_ids = _safe_ev(raw_lt.get("evidenceIds") or raw_lt.get("evidence_ids"))
            try:
                suite.upsert_link_type(
                    api_name=api_name,
                    display_name=str(raw_lt.get("displayName") or raw_lt.get("display_name") or api_name),
                    source_object_type=src_name,
                    target_object_type=tgt_name,
                    cardinality=str(raw_lt.get("cardinality") or "ONE_TO_MANY"),
                    forward_name=str(raw_lt.get("forwardName") or raw_lt.get("forward_name") or "items"),
                    reverse_name=str(raw_lt.get("reverseName") or raw_lt.get("reverse_name") or "owner"),
                    foreign_key_property=fk_prop_str,
                    evidence_ids=ev_ids,
                )
                link_count += 1
            except Exception as exc:
                msg = f"跳过 LinkType {api_name}：{exc}"
                warnings.append(msg)
                skipped.append({"kind": "linkType", "name": api_name, "error": str(exc)})

    # 3. 落盘 ReadOnlyAnchors（过滤实体未声明的属性与非法证据编号）
    raw_anchors = induced_payload.get("readOnlyAnchors") or induced_payload.get("read_only_anchors") or []
    if isinstance(raw_anchors, list):
        for raw_anchor in raw_anchors:
            if not isinstance(raw_anchor, dict):
                continue
            tool_name = str(raw_anchor.get("toolName") or raw_anchor.get("tool_name") or "").strip()
            obj_name = str(raw_anchor.get("objectType") or raw_anchor.get("object_type") or "").strip()
            if not (tool_name and obj_name):
                continue
            ot = suite.ws.ontology.object_type(obj_name)
            if ot is None:
                msg = f"跳过 ReadOnlyAnchor ({tool_name}, {obj_name})：实体 {obj_name} 不存在"
                warnings.append(msg)
                skipped.append({"kind": "readOnlyAnchor", "name": f"{tool_name}->{obj_name}", "error": msg})
                continue
            raw_lookup = raw_anchor.get("lookupProperties") or raw_anchor.get("lookup_properties") or []
            raw_returned = raw_anchor.get("returnedProperties") or raw_anchor.get("returned_properties") or []
            lookup_filtered = [str(p).strip() for p in raw_lookup if str(p).strip() in ot.properties] if isinstance(raw_lookup, list) else []
            returned_filtered = [str(p).strip() for p in raw_returned if str(p).strip() in ot.properties] if isinstance(raw_returned, list) else []
            if isinstance(raw_lookup, list) and raw_lookup and not lookup_filtered:
                lookup_filtered = [ot.primary_key]
            if not returned_filtered:
                returned_filtered = [ot.primary_key]
            ev_ids = _safe_ev(raw_anchor.get("evidenceIds") or raw_anchor.get("evidence_ids"))
            try:
                suite.upsert_read_only_anchor(
                    tool_name=tool_name,
                    object_type=obj_name,
                    lookup_properties=lookup_filtered,
                    returned_properties=returned_filtered,
                    evidence_ids=ev_ids,
                )
                anchor_count += 1
            except Exception as exc:
                msg = f"跳过 ReadOnlyAnchor ({tool_name}, {obj_name})：{exc}"
                warnings.append(msg)
                skipped.append({"kind": "readOnlyAnchor", "name": f"{tool_name}->{obj_name}", "error": str(exc)})

    # 4. 写入全局治理元数据并持久化
    if "principalObjectType" in induced_payload or "principal_object_type" in induced_payload:
        raw_principal = induced_payload.get("principalObjectType")
        if raw_principal is None:
            raw_principal = induced_payload.get("principal_object_type")
        if raw_principal is None or str(raw_principal).strip() == "":
            suite.ws.principal_object_type = None
        else:
            p_name = str(raw_principal).strip()
            if suite.ws.ontology.object_type(p_name) is not None:
                suite.ws.principal_object_type = p_name
            else:
                warnings.append(f"principalObjectType {p_name!r} 未出现在已建实体中，已忽略。")
    raw_confirm = induced_payload.get("requireWriteConfirmation")
    if raw_confirm is None:
        raw_confirm = induced_payload.get("require_write_confirmation")
    if isinstance(raw_confirm, bool):
        suite.ws.require_write_confirmation = raw_confirm

    suite.store.save_project(suite.ws)
    return {
        "ok": True,
        "objectTypesCount": object_count,
        "linkTypesCount": link_count,
        "readOnlyAnchorsCount": anchor_count,
        "principalObjectType": suite.ws.principal_object_type,
        "requireWriteConfirmation": suite.ws.require_write_confirmation,
        "warnings": warnings,
        "skipped": skipped,
    }
