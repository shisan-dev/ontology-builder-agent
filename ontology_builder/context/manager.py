"""三区上下文工程（Context Engineering）模块。

【零基础总览：这个文件是干嘛的？】
大模型就像一个记忆力有限的顾问：每次你找它聊，你都得把“背景资料”递给它看。
如果把整本 50 页的 SOP 和 500 行的完整本体 JSON 每次全塞给它，又贵又容易走神。
所以本文件专门负责“整理一份精简背景简报”，分成 3 个区：
1. 常驻状态区：只给本体的精简目录（实体名、主键、关系、动作名），不给冗长细节；
2. 按需检索区：只告诉它“你手头有 20 段 SOP”，需要看具体哪条让它自己调检索工具翻；
3. 记忆区：附上最近 6 条历史踩坑经验和最近 12 条聊天记录。
"""
from __future__ import annotations

import json
from typing import Any

from ontology_builder.memory.store import ProjectMemoryStore, ProjectWorkspace
from ontology_builder.retrieval.ingest import normalize_stored_signature


class BuilderContextManager:
    """上下文管家：负责从数据库读取项目状态和聊天记录，拼成大模型爱看的清爽文本。"""

    def __init__(self, store: ProjectMemoryStore, *, max_history_messages: int = 12) -> None:
        # `self.xxx = xxx` 把传入的参数保存成这个对象的“成员变量”，后面其他方法就能用 `self.store` 访问它
        self.store = store
        self.max_history_messages = max_history_messages  # 滑动窗口：最多只带最近 12 条历史消息（约 6 轮问答）

    def build_system_context(self, ws: ProjectWorkspace, *, retrieval_mode: str = "hybrid") -> str:
        """把当前项目的工作区状态拼成一段多行中文文本，贴在 System Prompt 后面。"""
        # 拿到紧凑摘要字典，例如 {"apiName": "retail-ops", "objectTypes": [...]}
        summary = ws.ontology.compact_summary()
        # 从数据库取最近 6 条跨项目建模经验
        memories = self.store.list_modeling_memory(limit=6)

        # 统计工具签名的读写分类数量与只读锚点覆盖情况（对旧签名自动补齐默认值）
        write_cnt = 0
        read_cnt = 0
        unknown_cnt = 0
        read_tool_names: list[str] = []
        for raw_sig in ws.tool_signatures:
            if not isinstance(raw_sig, dict):
                continue
            sig = normalize_stored_signature(raw_sig)
            kind = sig["kind"]
            if kind == "write":
                write_cnt += 1
            elif kind == "read":
                read_cnt += 1
                if sig.get("name"):
                    read_tool_names.append(sig["name"])
            else:
                unknown_cnt += 1
        total_tools = write_cnt + read_cnt + unknown_cnt
        anchored_names = {a.tool_name for a in ws.ontology.read_only_anchors}
        anchored_read_cnt = sum(1 for n in read_tool_names if n in anchored_names)
        unanchored_reads = [n for n in read_tool_names if n not in anchored_names]
        read_anchor_detail = f"（未锚定: {unanchored_reads}）" if unanchored_reads else "（已全部锚定）"

        # 【语法小课堂：f-string 格式化字符串 `f"..."`】
        # 在引号前面加一个 `f`，花括号 `{...}` 里就可以直接写 Python 变量或表达式！
        # 举个例子：如果 `ws.project_id` 是 "proj-123"，
        # 那么 `f"- 项目 ID: {ws.project_id}"` 就会变成 `"- 项目 ID: proj-123"`。
        lines = [
            "【当前项目工作区状态（紧凑摘要）】",
            f"- 项目 ID: {ws.project_id}",
            # `A or B` 技巧：如果 uploaded_files 是空列表 []（在 Python 里空列表相当于 False），就显示右边的默认提示
            f"- 已上传文件: {ws.uploaded_files or ['(尚未上传)']}",
            f"- SOP 切分段数: {len(ws.segments)}（检索引擎：{retrieval_mode}；请用 search_sop_segments 按需翻阅原文，勿凭空编造条款）",
            f"- 已解析工具签名数: 共 {total_tools} 个（写工具 {write_cnt}、读工具 {read_cnt}、未分类 {unknown_cnt}；可用 get_tool_signatures 查看详情，如需调整分类可用 set_tool_kind）",
            f"- 只读查询锚点: 读工具 {read_cnt} 个 / 已锚定 {anchored_read_cnt} 个{read_anchor_detail}",
            # json.dumps(..., indent=2)：把字典格式化成带 2 空格缩进的漂亮 JSON 字符串
            f"- 当前本体摘要:\n```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```",
        ]

        # 动作清单摘要区：让模型始终看见工作进度，详情按需调 get_verb_plan_item 查看
        if ws.verb_plan:
            lines.append("\n【动作清单】")
            for item in ws.verb_plan:
                line = (
                    f"- {item.action_api_name} [{item.status}] "
                    f"形式化 {len(item.formal_preconditions)} / 非形式化 {len(item.unformalized_preconditions)}"
                )
                if item.status in ("orphaned", "needs_review") and item.last_error:
                    line += f"（{item.last_error}）"
                lines.append(line)
            lines.append("（详情请用 get_verb_plan_item 查看）")
        elif write_cnt > 0:
            lines.append("\n【动作清单】")
            lines.append("- 尚未生成动作清单，请先调用 plan_actions_from_verbs")

        # 如果数据库里有历史经验，就一条条追加到 lines 列表末尾
        if memories:
            lines.append("\n【跨项目长期建模经验】")
            for m in memories:
                lines.append(f"- [{m['category']}] {m['content']}")

        # `"\n".join(列表)`：用换行符 `\n` 把列表里的每一行文字拼成一整段长字符串
        # 例如 "\n".join(["第一行", "第二行"]) -> "第一行\n第二行"
        return "\n".join(lines)

    def get_recent_messages(self, project_id: str) -> list[dict[str, Any]]:
        """取出当前项目最近 `max_history_messages` 条短期聊天记录（按时间从旧到新排好）。"""
        return self.store.list_chat(project_id, limit=self.max_history_messages)
