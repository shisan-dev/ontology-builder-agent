"""细粒度原子工具集：同时被原生 ReAct Loop 与 FastMCP Server 复用。

设计原则：
1. **原子化、可局部修改**：每个工具只干一件事（检索 SOP、增改/删除单个 Object/Link/Action、跑 Lint、归属校准、沙箱测试），
   这样 Agent 改一条规则不用重写整份大 JSON，大幅降低出错率和 Token 消耗。
2. **容错分发器 (`dispatch`)**：LLM 填错参数类型或违反 Pydantic 命名规范时，不抛未捕获异常把整个对话炸掉，
   而是把具体校验报错包装成 `{"ok": False, "error": "..."}` 喂回给模型，让模型自己修正重调。
"""
from __future__ import annotations

import difflib
from typing import Any

from pydantic import ValidationError

from ontology_builder.core.action_guards import (
    GuardRejected,
    _make_diag,
    _normalize_signatures,
    run_action_commit_guards,
)
from ontology_builder.core.ir import (
    ActionParameterDef,
    ActionTypeDef,
    EvidenceItem,
    LinkTypeDef,
    ObjectTypeDef,
    Ontology,
    PropertyDef,
    ReadOnlyAnchorDef,
    SubmissionCriterion,
    ToolBindingDef,
    UnformalizedCriterion,
)
from ontology_builder.core.ownership import calibrate_ontology_ownership
from ontology_builder.core.sandbox import SandboxEngine
from ontology_builder.core.validator import lint_ontology
from ontology_builder.core.verb_plan import (
    FormalPreconditionSpec,
    StateEffectSpec,
    UnformalizedPreconditionSpec,
    VerbPlanItem,
    VerbPlanStatus,
    build_verb_plan_skeleton,
)
from ontology_builder.memory.store import ProjectMemoryStore, ProjectWorkspace
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever
from ontology_builder.retrieval.ingest import VALID_TOOL_KINDS, normalize_stored_signature

# 标准 OpenAI Function Calling 工具描述清单（直接传给 chat.completions.create(tools=...)）
OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_sop_segments",
            "description": "混合检索（BM25 + Embedding RRF）召回与 query 最相关的 SOP 原文段落。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或业务问题"},
                    "top_k": {"type": "integer", "description": "返回段落数量（1~15）", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_tool_signatures",
            "description": "查看用户上传的 .py（AST解析）或 .json 工具签名清单（按 writeTools / readTools / unknownTools 分组，含参数 itemFields），用于对齐 ActionType.toolBinding。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_tool_kind",
            "description": "纠正已解析工具的读写分类（write / read / unknown），将 kindSource 标记为 user 并持久化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "description": "工具函数名，如 transfer_to_human"},
                    "kind": {
                        "type": "string",
                        "enum": ["write", "read", "unknown"],
                        "description": "目标工具分类：write（写操作）、read（只读查询）、unknown（未分类）",
                    },
                },
                "required": ["tool_name", "kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_actions_from_verbs",
            "description": "从写工具签名确定性生成动作清单骨架，并结合 SOP 批量补全每个动作的形式化/非形式化前置条件与状态变化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {
                        "type": "boolean",
                        "default": False,
                        "description": "是否按当前写工具重新生成骨架（true 时会保留已为 done 的完成状态）",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "induce_schema_from_verbs",
            "description": "基于已补全动作清单、写/读工具签名与 SOP 原文，批量反向诱导最小完备实体、关系与只读锚点并确定性落盘。",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {
                        "type": "boolean",
                        "default": False,
                        "description": "即使当前本体已有实体定义也强制重新诱导（默认 false）",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_verb_plan_item",
            "description": "查看动作清单中单条动作的完整前置条件、参数、状态变化及报错详情。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action_api_name": {"type": "string", "description": "kebab-case 动作名"},
                },
                "required": ["action_api_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_verb_plan_item",
            "description": "手动修订单条动作清单的内容或状态（同时校验所有 evidenceIds 是否为真实 SOP 段落编号）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action_api_name": {"type": "string", "description": "kebab-case 动作名"},
                    "formal_preconditions": {"type": "array", "items": {"type": "object"}},
                    "unformalized_preconditions": {"type": "array", "items": {"type": "object"}},
                    "state_effects": {"type": "array", "items": {"type": "object"}},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "status": {
                        "type": "string",
                        "enum": ["pending", "done", "failed", "orphaned", "needs_review", "skipped"],
                    },
                },
                "required": ["action_api_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_ontology",
            "description": "查看当前项目本体的紧凑摘要（compact=true）或完整 JSON（compact=false）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "compact": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_ontology_metadata",
            "description": "设置本体的 api_name(kebab-case)、display_name 和 description。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "kebab-case 标识，如 retail-order-guard"},
                    "display_name": {"type": "string", "description": "本体中文或显示名称"},
                    "description": {"type": "string", "default": ""},
                },
                "required": ["api_name", "display_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_object_type",
            "description": "新增或更新一个 ObjectType（api_name 为 PascalCase，primary_key 为 camelCase，且必须包含在 properties 字典中）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "PascalCase 对象名，如 Order"},
                    "display_name": {"type": "string"},
                    "primary_key": {"type": "string", "description": "camelCase 主键属性名，如 orderId"},
                    "properties": {
                        "type": "object",
                        "description": "属性字典 {camelCase: {displayName, dataType, required, enum?}}",
                    },
                    "description": {"type": "string", "default": ""},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["api_name", "display_name", "primary_key", "properties"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_link_type",
            "description": "新增或更新一条有向 LinkType（ONE_TO_MANY 时 source 为 1 端、target 为多端，foreign_key_property 位于 target 上）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "camelCase 关系名，如 userOrders"},
                    "display_name": {"type": "string"},
                    "source_object_type": {"type": "string", "description": "PascalCase 源对象名"},
                    "target_object_type": {"type": "string", "description": "PascalCase 目标对象名"},
                    "cardinality": {"type": "string", "enum": ["ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_MANY"], "default": "ONE_TO_MANY"},
                    "forward_name": {"type": "string", "default": "items"},
                    "reverse_name": {"type": "string", "default": "owner"},
                    "foreign_key_property": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["api_name", "display_name", "source_object_type", "target_object_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_action_type",
            "description": "新增或更新一个写操作 ActionType（kebab-case），含参数定义、零 eval 前置护栏 submission_criteria、不可形式化条款 unformalized_criteria 与可选 tool_binding。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "kebab-case 动作名，如 cancel-order"},
                    "display_name": {"type": "string"},
                    "parameters": {
                        "type": "object",
                        "description": "参数字典 {camelCase: {displayName, dataType(标量或 objectReference<PascalCase>), required}}",
                    },
                    "submission_criteria": {
                        "type": "array",
                        "description": "前置条件列表 [{criterionId, condition, failureMessage}]",
                        "items": {"type": "object"},
                    },
                    "tool_binding": {
                        "type": "object",
                        "description": (
                            "可选工具绑定 {toolName, parameterBindings}；parameterBindings 的值可以是工具参数名字符串，"
                            "或结构化绑定对象 {\"toolParam\": \"...\", \"keyFields\"|\"field\"|\"extract\": ...}，"
                            "例如 {\"order\": \"order_id\", \"slots\": {\"toolParam\": \"work_slots\", \"keyFields\": [\"unit_id\", \"slot_date\"]}}"
                        ),
                    },
                    "description": {"type": "string", "default": ""},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "unformalized_criteria": {
                        "type": "array",
                        "description": "无法用条件 DSL 表达的条款列表 [{text, reason, evidence_ids?}]",
                        "items": {"type": "object"},
                    },
                },
                "required": ["api_name", "display_name", "parameters", "submission_criteria"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_object_type",
            "description": "按 api_name 删除指定的 ObjectType（用于清理冗余/误建实体或响应用户删除指令）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "PascalCase 对象名"},
                },
                "required": ["api_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_link_type",
            "description": "按 api_name 删除指定的 LinkType。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "camelCase 关系名"},
                },
                "required": ["api_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_action_type",
            "description": "按 api_name 删除指定的 ActionType。",
            "parameters": {
                "type": "object",
                "properties": {
                    "api_name": {"type": "string", "description": "kebab-case 动作名"},
                },
                "required": ["api_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_read_only_anchor",
            "description": "为只读或未分类工具建立/更新 ReadOnlyAnchorDef 只读锚点（将查询过滤属性与返回属性锚定到 ObjectType，写工具禁止建锚点）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "description": "已解析的 read 或 unknown 工具名"},
                    "object_type": {"type": "string", "description": "PascalCase 目标实体名"},
                    "lookup_properties": {"type": "array", "items": {"type": "string"}, "description": "查询过滤用到的 camelCase 属性名列表"},
                    "returned_properties": {"type": "array", "items": {"type": "string"}, "description": "查询返回用到的 camelCase 属性名列表"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["tool_name", "object_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_read_only_anchor",
            "description": "按 (tool_name, object_type) 删除指定的只读锚点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "description": "工具名"},
                    "object_type": {"type": "string", "description": "PascalCase 对象名"},
                },
                "required": ["tool_name", "object_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ontology_lint",
            "description": "运行确定性静态 IR 路径校验与实体权威绑定 Lint，返回 errors 和 warnings。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calibrate_ownership",
            "description": "运行零 LLM 多对一归属图推导，自动为受保护实体参数注入跨主体归属隔离与写前确认规则。",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal_object_type": {"type": "string", "description": "主体对象名，如 User / Customer / Patient"},
                    "require_write_confirmation": {"type": "boolean", "default": True},
                },
                "required": ["principal_object_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "test_in_sandbox",
            "description": "将当前本体与种子对象加载进内存 SQLite 沙箱，测试单次动作调用是否放行或按预期拦截。",
            "parameters": {
                "type": "object",
                "properties": {
                    "seed_objects": {"type": "object", "description": "{ObjectType: [{pk: ...}, ...]}"},
                    "action_api_name": {"type": "string"},
                    "parameters": {"type": "object"},
                    "session": {"type": "object", "description": "{authenticatedUserId, userConfirmed}"},
                },
                "required": ["seed_objects", "action_api_name", "parameters", "session"],
            },
        },
    },
]


class OntologyToolSuite:
    """绑定单个项目工作区的工具外观类（Facade）：把所有写操作统一走 Pydantic 校验并自动递增版本号落盘。"""

    def __init__(
        self,
        ws: ProjectWorkspace,
        store: ProjectMemoryStore,
        retriever: HybridSegmentRetriever,
    ) -> None:
        self.ws = ws
        self.store = store
        self.retriever = retriever

    def _evidence_items(self, evidence_ids: list[str] | None) -> list[EvidenceItem]:
        """根据段落 ID 自动从已上传 SOP 段落中截取引文片段（最多 240 字），构造溯源对象。"""
        if not evidence_ids:
            return []
        seg_map = {s.segment_id: s.content for s in self.ws.segments}
        return [EvidenceItem(evidence_ids=[sid], quote=(seg_map.get(sid) or "")[:240]) for sid in evidence_ids]

    def _persist(self) -> None:
        """每次成功变更本体后版本号 +1 并立即落盘 SQLite，确保多轮状态与前端审阅视图实时同步。"""
        self.ws.ontology.version += 1
        self.store.save_project(self.ws)

    # ------------------------------------------------------------------
    # 1. 资料检索与只读查看工具
    # ------------------------------------------------------------------
    def search_sop_segments(self, query: str, top_k: int = 6) -> dict[str, Any]:
        # 将 top_k 钳位在 [1, 15] 之间，防止 LLM 传过大数字把上下文撑爆
        return self.retriever.retrieve(query, top_k=max(1, min(int(top_k), 15)))

    def get_tool_signatures(self) -> dict[str, Any]:
        write_tools: list[dict[str, Any]] = []
        read_tools: list[dict[str, Any]] = []
        unknown_tools: list[dict[str, Any]] = []
        for raw_sig in self.ws.tool_signatures:
            if not isinstance(raw_sig, dict):
                continue
            sig = normalize_stored_signature(raw_sig)
            if sig["kind"] == "write":
                write_tools.append(sig)
            elif sig["kind"] == "read":
                read_tools.append(sig)
            else:
                unknown_tools.append(sig)
        return {
            "count": len(write_tools) + len(read_tools) + len(unknown_tools),
            "writeTools": write_tools,
            "readTools": read_tools,
            "unknownTools": unknown_tools,
        }

    def set_tool_kind(self, tool_name: str, kind: str) -> dict[str, Any]:
        """人工或 Agent 纠正工具读写分类，并将 kindSource 置为 'user' 后持久化。"""
        target_name = str(tool_name or "").strip()
        target_kind = str(kind or "").strip()
        if target_kind not in VALID_TOOL_KINDS:
            raise ValueError(f"非法工具分类 {kind!r}，仅支持 {sorted(VALID_TOOL_KINDS)}")
        for idx, raw_sig in enumerate(self.ws.tool_signatures):
            if isinstance(raw_sig, dict) and str(raw_sig.get("name") or "").strip() == target_name:
                sig = normalize_stored_signature(raw_sig)
                previous_kind = sig["kind"]
                sig["kind"] = target_kind
                sig["kindSource"] = "user"
                self.ws.tool_signatures[idx] = sig
                # 仅持久化工具签名分类，不递增本体 IR 版本号
                self.store.save_project(self.ws)
                return {
                    "ok": True,
                    "toolName": target_name,
                    "previousKind": previous_kind,
                    "kind": target_kind,
                    "kindSource": "user",
                }
        raise ValueError(f"未找到名为 {tool_name!r} 的工具签名")

    def get_current_ontology(self, compact: bool = True) -> dict[str, Any]:
        if compact:
            return self.ws.ontology.compact_summary()
        return self.ws.ontology.model_dump(mode="json", by_alias=True)

    # ------------------------------------------------------------------
    # 1.5 动词优先动作清单工具与状态流转辅助
    # ------------------------------------------------------------------
    def _set_verb_plan_status(
        self,
        action_api_name: str,
        status: VerbPlanStatus | None = None,
        *,
        last_error: str | None = None,
    ) -> bool:
        """同步更新动作清单中匹配条目的状态或错误信息；有变更返回 True。"""
        changed = False
        for idx, item in enumerate(self.ws.verb_plan):
            if item.action_api_name == action_api_name:
                patch: dict[str, Any] = {}
                if status is not None and item.status != status:
                    patch["status"] = status
                if last_error is not None and item.last_error != last_error:
                    patch["last_error"] = last_error
                if patch:
                    self.ws.verb_plan[idx] = item.model_copy(update=patch)
                    changed = True
                break
        return changed

    def plan_actions_from_verbs(self, refresh: bool = False) -> dict[str, Any]:
        """确定性生成写工具动作清单骨架并持久化（同步入口；批量模型补全由 ReAct 服务层执行）。"""
        items = build_verb_plan_skeleton(self.ws.tool_signatures, self.ws.verb_plan, refresh=refresh)
        self.ws.verb_plan = items
        self.store.save_project(self.ws)
        return {
            "ok": True,
            "count": len(items),
            "pendingCount": sum(1 for it in items if it.status == "pending"),
            "items": [
                {
                    "actionApiName": it.action_api_name,
                    "toolName": it.tool_name,
                    "status": it.status,
                    "parameterCount": len(it.parameters),
                }
                for it in items
            ],
            "note": "未补全前置条件，可用 update_verb_plan_item 手动补充",
        }

    def induce_schema_from_verbs(self, refresh: bool = False) -> dict[str, Any]:
        """反向模式诱导同步占位入口（需通过异步 LLM 服务层执行，MCP/无模型模式下提示手动调用细粒度工具）。"""
        return {
            "ok": False,
            "refresh": bool(refresh),
            "objectTypesCount": len(self.ws.ontology.object_types),
            "linkTypesCount": len(self.ws.ontology.link_types),
            "readOnlyAnchorsCount": len(self.ws.ontology.read_only_anchors),
            "note": (
                "induce_schema_from_verbs 需要异步大模型调用（仅在 Agent 对话或 run_verb_plan 中自动执行）；"
                "无模型环境下请直接调用 upsert_object_type / upsert_link_type / upsert_read_only_anchor。"
            ),
        }

    def get_verb_plan_item(self, action_api_name: str) -> dict[str, Any]:
        """返回动作清单中指定 action_api_name 的完整条目内容。"""
        target = str(action_api_name or "").strip()
        for item in self.ws.verb_plan:
            if item.action_api_name == target:
                return item.model_dump(mode="json", by_alias=True, exclude_none=True)
        raise ValueError(f"动作清单中不存在 {action_api_name!r}")

    def update_verb_plan_item(
        self,
        action_api_name: str,
        formal_preconditions: list[dict[str, Any]] | None = None,
        unformalized_preconditions: list[dict[str, Any]] | None = None,
        state_effects: list[dict[str, Any]] | None = None,
        evidence_ids: list[str] | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """手动修订单条动作清单（校验所有证据段落编号并持久化）。"""
        target = str(action_api_name or "").strip()
        idx = next((i for i, it in enumerate(self.ws.verb_plan) if it.action_api_name == target), None)
        if idx is None:
            raise ValueError(f"动作清单中不存在 {action_api_name!r}")

        valid_seg_ids = {s.segment_id for s in self.ws.segments}

        def _validate_ev_list(raw_ids: Any) -> list[str]:
            if raw_ids is None:
                return []
            if not isinstance(raw_ids, list):
                raise ValueError("evidence_ids 必须是列表")
            cleaned = [str(sid).strip() for sid in raw_ids if str(sid).strip()]
            if valid_seg_ids:
                invalid = [sid for sid in cleaned if sid not in valid_seg_ids]
                if invalid:
                    raise ValueError(f"引用了不存在的 SOP 段落 ID: {invalid}")
            return cleaned

        patch: dict[str, Any] = {}
        if formal_preconditions is not None:
            parsed_formal: list[FormalPreconditionSpec] = []
            for fp in formal_preconditions:
                if not isinstance(fp, dict):
                    raise ValueError("formal_preconditions 的每一项必须是对象")
                fp_ev = _validate_ev_list(fp.get("evidenceIds") if "evidenceIds" in fp else fp.get("evidence_ids"))
                parsed_formal.append(
                    FormalPreconditionSpec.model_validate(
                        {
                            "summary": fp.get("summary", ""),
                            "referencedPaths": fp.get("referencedPaths") or fp.get("referenced_paths") or [],
                            "evidenceIds": fp_ev,
                        }
                    )
                )
            patch["formal_preconditions"] = parsed_formal

        if unformalized_preconditions is not None:
            parsed_unformal: list[UnformalizedPreconditionSpec] = []
            for up in unformalized_preconditions:
                if not isinstance(up, dict):
                    raise ValueError("unformalized_preconditions 的每一项必须是对象")
                up_ev = _validate_ev_list(up.get("evidenceIds") if "evidenceIds" in up else up.get("evidence_ids"))
                parsed_unformal.append(
                    UnformalizedPreconditionSpec.model_validate(
                        {
                            "text": up.get("text", ""),
                            "reason": up.get("reason", ""),
                            "evidenceIds": up_ev,
                        }
                    )
                )
            patch["unformalized_preconditions"] = parsed_unformal

        if state_effects is not None:
            parsed_effects: list[StateEffectSpec] = []
            for se in state_effects:
                if not isinstance(se, dict):
                    raise ValueError("state_effects 的每一项必须是对象")
                se_ev = _validate_ev_list(se.get("evidenceIds") if "evidenceIds" in se else se.get("evidence_ids"))
                parsed_effects.append(
                    StateEffectSpec.model_validate(
                        {
                            "target": se.get("target", ""),
                            "writes": se.get("writes") or [],
                            "evidenceIds": se_ev,
                        }
                    )
                )
            patch["state_effects"] = parsed_effects

        if evidence_ids is not None:
            patch["evidence_ids"] = _validate_ev_list(evidence_ids)

        if status is not None:
            valid_statuses = ("pending", "done", "failed", "orphaned", "needs_review", "skipped")
            if status not in valid_statuses:
                raise ValueError(f"非法状态 {status!r}，仅支持 {valid_statuses}")
            patch["status"] = status

        updated: VerbPlanItem = self.ws.verb_plan[idx].model_copy(update=patch)
        self.ws.verb_plan[idx] = updated
        self.store.save_project(self.ws)
        return {"ok": True, "item": updated.model_dump(mode="json", by_alias=True, exclude_none=True)}

    # ------------------------------------------------------------------
    # 2. 细粒度建模工具（Upsert = 存在则替换，不存在则新增；另配 Delete）
    # ------------------------------------------------------------------
    def set_ontology_metadata(self, api_name: str, display_name: str, description: str = "") -> dict[str, Any]:
        data = self.ws.ontology.model_dump(mode="json", by_alias=True)
        data["apiName"] = api_name
        data["displayName"] = display_name
        data["description"] = description
        self.ws.ontology = Ontology.model_validate(data)
        self.ws.title = display_name
        self._persist()
        return {"ok": True, "apiName": api_name, "displayName": display_name, "version": self.ws.ontology.version}

    def upsert_object_type(
        self,
        api_name: str,
        display_name: str,
        primary_key: str,
        properties: dict[str, dict[str, Any]],
        description: str = "",
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        # 字典推导式：逐个把 LLM 传来的原始属性 dict 校验转换为强类型 PropertyDef
        parsed_props = {k: PropertyDef.model_validate(v) for k, v in properties.items()}
        ot = ObjectTypeDef(
            api_name=api_name,
            display_name=display_name,
            primary_key=primary_key,
            description=description,
            properties=parsed_props,
            evidence_items=self._evidence_items(evidence_ids),
        )
        # 幂等 Upsert：先过滤掉同名旧实体，再追加新实体
        existing = [o for o in self.ws.ontology.object_types if o.api_name != api_name]
        existing.append(ot)
        self.ws.ontology.object_types = existing
        self._persist()
        return {"ok": True, "objectType": api_name, "propertyCount": len(parsed_props), "version": self.ws.ontology.version}

    def upsert_link_type(
        self,
        api_name: str,
        display_name: str,
        source_object_type: str,
        target_object_type: str,
        cardinality: str = "ONE_TO_MANY",
        forward_name: str = "items",
        reverse_name: str = "owner",
        foreign_key_property: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        lt = LinkTypeDef(
            api_name=api_name,
            display_name=display_name,
            source_object_type=source_object_type,
            target_object_type=target_object_type,
            cardinality=cardinality,  # type: ignore[arg-type]
            forward_name=forward_name,
            reverse_name=reverse_name,
            foreign_key_property=foreign_key_property,
            evidence_items=self._evidence_items(evidence_ids),
        )
        existing = [l for l in self.ws.ontology.link_types if l.api_name != api_name]
        existing.append(lt)
        self.ws.ontology.link_types = existing
        self._persist()
        return {"ok": True, "linkType": api_name, "version": self.ws.ontology.version}

    def upsert_action_type(
        self,
        api_name: str,
        display_name: str,
        parameters: dict[str, dict[str, Any]],
        submission_criteria: list[dict[str, Any]],
        tool_binding: dict[str, Any] | None = None,
        description: str = "",
        evidence_ids: list[str] | None = None,
        unformalized_criteria: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        parsed_params = {k: ActionParameterDef.model_validate(v) for k, v in parameters.items()}
        parsed_criteria = [SubmissionCriterion.model_validate(sc) for sc in submission_criteria]
        parsed_unformalized: list[UnformalizedCriterion] = []
        for uc in unformalized_criteria or []:
            if not isinstance(uc, dict):
                raise ValueError("unformalized_criteria 的每一项必须是对象")
            uc_data = dict(uc)
            ev_ids = uc_data.pop("evidence_ids", None)
            if ev_ids is None:
                ev_ids = uc_data.pop("evidenceIds", None)
            else:
                uc_data.pop("evidenceIds", None)
            if "evidence_items" not in uc_data and "evidenceItems" not in uc_data and ev_ids:
                uc_data["evidence_items"] = [
                    ei.model_dump(mode="json", by_alias=True) for ei in self._evidence_items(ev_ids)
                ]
            parsed_unformalized.append(UnformalizedCriterion.model_validate(uc_data))
        tb = ToolBindingDef.model_validate(tool_binding) if tool_binding else None
        at = ActionTypeDef(
            api_name=api_name,
            display_name=display_name,
            description=description,
            parameters=parsed_params,
            submission_criteria=parsed_criteria,
            unformalized_criteria=parsed_unformalized,
            tool_binding=tb,
            evidence_items=self._evidence_items(evidence_ids),
        )
        # 在落盘前执行确定性动作提交护栏（护栏 A/B/C），有 error 级诊断立即拒绝并记录到动作清单
        try:
            guard_errors, guard_warnings = run_action_commit_guards(at, self.ws.ontology, self.ws.tool_signatures)
            if guard_errors:
                raise GuardRejected(guard_errors, guard_warnings)
        except GuardRejected as exc:
            if self._set_verb_plan_status(api_name, last_error=str(exc)):
                self.store.save_project(self.ws)
            raise
        existing = [a for a in self.ws.ontology.action_types if a.api_name != api_name]
        existing.append(at)
        self.ws.ontology.action_types = existing
        self._set_verb_plan_status(api_name, "done", last_error="")
        self._persist()
        return {
            "ok": True,
            "actionType": api_name,
            "criteriaCount": len(parsed_criteria),
            "unformalizedCount": len(parsed_unformalized),
            "version": self.ws.ontology.version,
            "warnings": guard_warnings,
        }

    def delete_object_type(self, api_name: str) -> dict[str, Any]:
        before = len(self.ws.ontology.object_types)
        self.ws.ontology.object_types = [o for o in self.ws.ontology.object_types if o.api_name != api_name]
        if len(self.ws.ontology.object_types) == before:
            raise ValueError(f"ObjectType {api_name!r} 不存在")
        # 提示可能残留的悬空关系，方便 Agent 顺手清理
        dangling_links = [
            l.api_name
            for l in self.ws.ontology.link_types
            if api_name in (l.source_object_type, l.target_object_type)
        ]
        self._persist()
        return {
            "ok": True,
            "deletedObjectType": api_name,
            "danglingLinks": dangling_links,
            "version": self.ws.ontology.version,
        }

    def delete_link_type(self, api_name: str) -> dict[str, Any]:
        before = len(self.ws.ontology.link_types)
        self.ws.ontology.link_types = [l for l in self.ws.ontology.link_types if l.api_name != api_name]
        if len(self.ws.ontology.link_types) == before:
            raise ValueError(f"LinkType {api_name!r} 不存在")
        self._persist()
        return {"ok": True, "deletedLinkType": api_name, "version": self.ws.ontology.version}

    def delete_action_type(self, api_name: str) -> dict[str, Any]:
        before = len(self.ws.ontology.action_types)
        self.ws.ontology.action_types = [a for a in self.ws.ontology.action_types if a.api_name != api_name]
        if len(self.ws.ontology.action_types) == before:
            raise ValueError(f"ActionType {api_name!r} 不存在")
        self._set_verb_plan_status(api_name, "pending")
        self._persist()
        return {"ok": True, "deletedActionType": api_name, "version": self.ws.ontology.version}

    def upsert_read_only_anchor(
        self,
        tool_name: str,
        object_type: str,
        lookup_properties: list[str] | None = None,
        returned_properties: list[str] | None = None,
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """新增或更新一条只读查询锚点（按 tool_name + object_type 幂等更新，缺失属性不自动建字段）。"""
        anchor = ReadOnlyAnchorDef(
            tool_name=tool_name,
            object_type=object_type,
            lookup_properties=list(lookup_properties or []),
            returned_properties=list(returned_properties or []),
            evidence_items=self._evidence_items(evidence_ids),
        )
        sigs = {s["name"]: s for s in _normalize_signatures(self.ws.tool_signatures)}
        sig = sigs.get(anchor.tool_name)
        if sig is None:
            raise GuardRejected(
                [
                    _make_diag(
                        code="TOOL_NOT_FOUND",
                        severity="error",
                        action=anchor.tool_name,
                        message=f"只读锚点引用的工具 {anchor.tool_name!r} 不在已解析工具签名清单中",
                        hint="请先调用 get_tool_signatures 确认存在的只读工具名。",
                        details={"toolName": anchor.tool_name},
                    )
                ]
            )
        if sig.get("kind") == "write":
            raise GuardRejected(
                [
                    _make_diag(
                        code="TOOL_IS_WRITE_ONLY",
                        severity="error",
                        action=anchor.tool_name,
                        message=f"工具 {anchor.tool_name} 为写操作工具（kind=write），不能建立只读锚点",
                        hint="写工具应通过 upsert_action_type 绑定动作，仅 read / unknown 工具可建立只读锚点。",
                        details={"toolName": anchor.tool_name, "toolKind": "write"},
                    )
                ]
            )

        ot = self.ws.ontology.object_type(anchor.object_type)
        if ot is None:
            raise GuardRejected(
                [
                    _make_diag(
                        code="OBJECT_TYPE_NOT_FOUND",
                        severity="error",
                        action=anchor.tool_name,
                        message=f"只读锚点引用的对象类型 {anchor.object_type!r} 不存在",
                        hint=f"请先调用 upsert_object_type 创建 {anchor.object_type}，再重新提交只读锚点。",
                        details={"objectType": anchor.object_type, "toolName": anchor.tool_name},
                    )
                ]
            )

        missing_diags: list[dict[str, Any]] = []
        seen_missing: set[str] = set()
        existing_props = sorted(ot.properties.keys())
        for prop_name in (*anchor.lookup_properties, *anchor.returned_properties):
            if prop_name in ot.properties or prop_name in seen_missing:
                continue
            seen_missing.add(prop_name)
            near_matches = difflib.get_close_matches(prop_name, existing_props, n=3)
            hint = (
                f"只读锚点 {anchor.tool_name} 引用了 {anchor.object_type}.{prop_name}，"
                f"{anchor.object_type} 目前没有这个属性。请先用 search_sop_segments 确认 SOP 依据，"
                f"再调用 upsert_object_type 为 {anchor.object_type} 补上该属性（附 evidence_ids），然后重新提交此锚点。"
            )
            if near_matches:
                hint += f"已有相近属性 {near_matches}，这只是拼写相近，不代表语义相同；请根据 SOP 判断复用还是新建。"
            missing_diags.append(
                _make_diag(
                    code="MISSING_PROPERTY",
                    severity="error",
                    action=anchor.tool_name,
                    message=f"只读锚点 {anchor.tool_name} 引用了不存在的属性 {anchor.object_type}.{prop_name}",
                    hint=hint,
                    details={
                        "objectType": anchor.object_type,
                        "property": prop_name,
                        "inferredType": None,
                        "nearMatches": near_matches,
                        "toolName": anchor.tool_name,
                    },
                )
            )
        if missing_diags:
            raise GuardRejected(missing_diags)

        existing = [
            a
            for a in self.ws.ontology.read_only_anchors
            if not (a.tool_name == anchor.tool_name and a.object_type == anchor.object_type)
        ]
        existing.append(anchor)
        self.ws.ontology.read_only_anchors = existing
        self._persist()
        return {
            "ok": True,
            "toolName": anchor.tool_name,
            "objectType": anchor.object_type,
            "lookupCount": len(anchor.lookup_properties),
            "returnedCount": len(anchor.returned_properties),
            "version": self.ws.ontology.version,
        }

    def delete_read_only_anchor(self, tool_name: str, object_type: str) -> dict[str, Any]:
        """按 (tool_name, object_type) 删除只读查询锚点。"""
        before = len(self.ws.ontology.read_only_anchors)
        self.ws.ontology.read_only_anchors = [
            a
            for a in self.ws.ontology.read_only_anchors
            if not (a.tool_name == tool_name and a.object_type == object_type)
        ]
        if len(self.ws.ontology.read_only_anchors) == before:
            raise ValueError(f"只读锚点 ({tool_name!r}, {object_type!r}) 不存在")
        self._persist()
        return {
            "ok": True,
            "deletedReadOnlyAnchor": {"toolName": tool_name, "objectType": object_type},
            "version": self.ws.ontology.version,
        }

    # ------------------------------------------------------------------
    # 3. 确定性校验、归属校准与沙箱验证工具
    # ------------------------------------------------------------------
    def run_ontology_lint(self) -> dict[str, Any]:
        report = lint_ontology(self.ws.ontology, tool_signatures=self.ws.tool_signatures)
        if report["errors"]:
            # 将高频结构报错沉淀进跨项目长期记忆，供后续建模前预警
            self.store.add_modeling_memory("Lint诊断", f"发现 {len(report['errors'])} 项错误：{report['errors'][0][:100]}")
        return report

    def calibrate_ownership(
        self,
        principal_object_type: str,
        require_write_confirmation: bool = True,
    ) -> dict[str, Any]:
        calibrated, report = calibrate_ontology_ownership(
            self.ws.ontology,
            principal_object_type,
            require_write_confirmation=require_write_confirmation,
        )
        self.ws.ontology = calibrated
        self.store.save_project(self.ws)
        if report["injectedCount"] > 0:
            self.store.add_modeling_memory(
                "归属校准",
                f"主体 {principal_object_type} 自动注入 {report['injectedCount']} 条跨实体归属/写确认规则",
            )
        return report

    def test_in_sandbox(
        self,
        seed_objects: dict[str, list[dict[str, Any]]],
        action_api_name: str,
        parameters: dict[str, Any],
        session: dict[str, Any],
    ) -> dict[str, Any]:
        sb = SandboxEngine(self.ws.ontology)
        try:
            loaded = sb.load_seed(seed_objects)
            res = sb.validate_action(action_api_name, parameters, session)
            return {"loadedObjects": loaded, **res}
        finally:
            sb.close()

    # ------------------------------------------------------------------
    # 4. 统一容错分发器（原生 ReAct Loop 的唯一工具调用入口）
    # ------------------------------------------------------------------
    @staticmethod
    def _format_validation_hint(exc: Exception) -> str:
        """为常见 Pydantic Discriminator / 正则报错补充直白纠错提示，避免模型被内部标签误导。"""
        err_str = str(exc)
        hints: list[str] = []
        if "condition.cmp" in err_str or ("SubmissionCriterion" in err_str and "condition" in err_str):
            hints.append(
                "\n[格式纠错提示] condition 必须直接写扁平 JSON 对象，严禁外层套 {\"cmp\": ...} 或写 {\"eq\": [...]}！"
                "正确示例：{\"left\": \"param.workOrder.status\", \"op\": \"eq\", \"right\": {\"const\": \"OPEN\"}}；"
                "in/not_in 写 {\"left\": \"param.reason\", \"op\": \"in\", \"right\": {\"const\": [\"a\", \"b\"]}}；"
                "non_empty 不写 right：{\"left\": \"param.location\", \"op\": \"non_empty\"}；"
                "逻辑组合写 {\"any\": [...]} 或 {\"all\": [...]}。"
            )
        if "criterionId" in err_str:
            hints.append(
                "\n[格式纠错提示] criterionId 必须为 camelCase（小写开头、仅含字母数字，如 statusIsOpen，禁止连字符或下划线）。"
            )
        return "".join(hints)

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """安全分发工具调用：把 Pydantic / 参数类型异常转换成结构化中文报错，供 LLM 自修。"""
        handlers = {
            "search_sop_segments": self.search_sop_segments,
            "get_tool_signatures": self.get_tool_signatures,
            "set_tool_kind": self.set_tool_kind,
            "plan_actions_from_verbs": self.plan_actions_from_verbs,
            "induce_schema_from_verbs": self.induce_schema_from_verbs,
            "get_verb_plan_item": self.get_verb_plan_item,
            "update_verb_plan_item": self.update_verb_plan_item,
            "get_current_ontology": self.get_current_ontology,
            "set_ontology_metadata": self.set_ontology_metadata,
            "upsert_object_type": self.upsert_object_type,
            "upsert_link_type": self.upsert_link_type,
            "upsert_action_type": self.upsert_action_type,
            "delete_object_type": self.delete_object_type,
            "delete_link_type": self.delete_link_type,
            "delete_action_type": self.delete_action_type,
            "upsert_read_only_anchor": self.upsert_read_only_anchor,
            "delete_read_only_anchor": self.delete_read_only_anchor,
            "run_ontology_lint": self.run_ontology_lint,
            "calibrate_ownership": self.calibrate_ownership,
            "test_in_sandbox": self.test_in_sandbox,
        }
        fn = handlers.get(tool_name)
        if fn is None:
            return False, {"ok": False, "error": f"未知工具 {tool_name!r}，请仅调用已声明的工具。"}
        try:
            # **arguments 字典解包：把 JSON 对象键直接映射为对应 Python 方法的形参
            res = fn(**arguments)
            return True, res
        except GuardRejected as exc:
            return False, {
                "ok": False,
                "error": str(exc),
                "guardErrors": exc.diagnostics,
                "warnings": exc.warnings,
            }
        except (ValidationError, TypeError, ValueError) as exc:
            hint_suffix = self._format_validation_hint(exc)
            return False, {
                "ok": False,
                "error": f"参数或 IR 格式校验未通过（请根据报错修正后重新调用 {tool_name}）：{exc}{hint_suffix}",
            }
        except Exception as exc:
            return False, {"ok": False, "error": f"执行 {tool_name} 异常：{type(exc).__name__}: {exc}"}
