"""轻量线程安全 SQLite 记忆与项目持久化层。

【零基础总览：这个文件是干嘛的？】
Python 程序关掉后，内存里的变量就全没了。为了让你建好的本体、上传的文档、聊天记录能永久存下来，
我们用 Python 内置的轻量级数据库 `sqlite3`（不需要安装 MySQL，就是一个本地 `.sqlite` 文件），只建 3 张表：
1. `projects`        ：存每个项目的工作区（本体 JSON、SOP 段落、工具签名、上传文件名）
2. `chat_messages`   ：存每一句聊天记录和对应的工具调用芯片
3. `modeling_memory` ：存跨项目沉淀下来的建模经验（相当于 Agent 的长期记忆笔记本）
"""
from __future__ import annotations

import json
import sqlite3
import threading  # 线程锁工具：防止多个请求同时往同一条数据库连接里写数据时打架
import uuid       # 唯一 ID 生成器：用来给每个新建项目生成不重复的编号（如 proj-a1b2c3d4）
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path  # 现代路径处理类，比老式字符串拼路径安全得多
from typing import Any

from ontology_builder.core.ir import Ontology
from ontology_builder.core.verb_plan import VerbPlanItem
from ontology_builder.retrieval.hybrid import Segment
from ontology_builder.retrieval.ingest import normalize_stored_signature


def _now_iso() -> str:
    """获取当前标准 UTC 时间字符串（去掉微秒），例如 '2026-12-08T16:00:00+00:00'。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class ProjectWorkspace:
    """在内存里表示一个“建模项目工作区”的数据结构。"""

    project_id: str
    title: str
    ontology: Ontology
    # 用 default_factory=list 确保每个新建项目都有自己独立的空列表，不互相串数据
    segments: list[Segment] = field(default_factory=list)
    tool_signatures: list[dict[str, Any]] = field(default_factory=list)
    uploaded_files: list[str] = field(default_factory=list)
    verb_plan: list[VerbPlanItem] = field(default_factory=list)
    principal_object_type: str | None = None
    require_write_confirmation: bool = True


class ProjectMemoryStore:
    """SQLite 数据库操作管家：既支持存硬盘文件（生产用），也支持 `:memory:` 纯内存库（单元测试用，跑完自动消失）。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            # Path("a/b/c.sqlite").parent 是 "a/b"；mkdir(parents=True, exist_ok=True) 自动把缺少的目录全建好
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        # 【语法小课堂 1：`threading.RLock()` 可重入锁】
        # 你可以把锁想象成“厕所门锁”：同一时刻只允许一个线程进去操作数据库。
        # 为什么用 RLock（可重入）而不是普通 Lock？
        # 因为 `create_project` 里调用了 `save_project`，如果同一个线程进门后又调自己家另一个加锁的方法，
        # 普通 Lock 会把自己反锁死（死锁），而 RLock 认识“是自己人”，允许重入！
        self._lock = threading.RLock()

        # isolation_level=None：开启自动提交（每执行一句 SQL 立刻生效，不用手动写 commit）
        # check_same_thread=False：允许 FastAPI 的后台线程池共享这条连接（因为有 self._lock 保护，所以安全）
        self.conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)

        # 【语法小课堂 2：`row_factory = sqlite3.Row`】
        # 默认 SQLite 查出来的一行数据是元组，比如 `("proj-1", "订单项目")`，你得靠猜下标 `row[1]` 取标题；
        # 设成 `sqlite3.Row` 后，就能像字典一样直接写 `row["title"]`，清晰又不容易写错！
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """初始化 3 张表（`IF NOT EXISTS` 表示表已经存在就不覆盖，安全可重复运行）。"""
        # 【语法小课堂 3：`with self._lock:` 上下文管理器】
        # 进入 `with` 代码块时自动“上锁”，离开代码块时（就算中间报错了）自动“解锁”，绝不会忘了解锁！
        with self._lock:
            if self.db_path != ":memory:":
                # WAL（Write-Ahead Logging）模式：SQLite 的高并发优化开关，允许边读边写不卡顿
                self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    ontology_json TEXT NOT NULL,
                    segments_json TEXT NOT NULL,
                    tools_json TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    verb_plan_json TEXT NOT NULL DEFAULT '[]',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    traces_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS modeling_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # 兼容旧版 SQLite 数据库：检测缺失 verb_plan_json / meta_json 列时自动迁移
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "verb_plan_json" not in cols:
                self.conn.execute("ALTER TABLE projects ADD COLUMN verb_plan_json TEXT NOT NULL DEFAULT '[]'")
            if "meta_json" not in cols:
                self.conn.execute("ALTER TABLE projects ADD COLUMN meta_json TEXT NOT NULL DEFAULT '{}'")

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def create_project(self, title: str = "未命名本体项目", api_name: str = "untitled-ontology") -> ProjectWorkspace:
        """新建一个空白建模项目（零内置假模板）并立即写入数据库。"""
        # uuid.uuid4().hex 生成 32 位随机十六进制串，`[:8]` 取前 8 位，如 "proj-3f9a1c0b"
        pid = f"proj-{uuid.uuid4().hex[:8]}"
        ont = Ontology(api_name=api_name, display_name=title)
        ws = ProjectWorkspace(project_id=pid, title=title, ontology=ont)
        self.save_project(ws)
        return ws

    def save_project(self, ws: ProjectWorkspace) -> None:
        """保存或更新整个项目工作区（`INSERT OR REPLACE`：主键不存在就插入，存在就覆盖更新）。"""
        with self._lock:
            # 安全铁律：SQL 里永远用 `?` 占位符再把值作为第二个参数元组传进去，绝不用 f-string 拼 SQL（防 SQL 注入）！
            self.conn.execute(
                """
                INSERT OR REPLACE INTO projects(project_id, title, ontology_json, segments_json, tools_json, files_json, verb_plan_json, meta_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ws.project_id,
                    ws.title,
                    # model_dump(mode="json", by_alias=True)：把 Pydantic 对象转成标准小驼峰 dict，再用 json.dumps 变字符串存库
                    json.dumps(ws.ontology.model_dump(mode="json", by_alias=True), ensure_ascii=False),
                    json.dumps([s.to_dict() for s in ws.segments], ensure_ascii=False),
                    json.dumps(ws.tool_signatures, ensure_ascii=False),
                    json.dumps(ws.uploaded_files, ensure_ascii=False),
                    json.dumps(
                        [item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in ws.verb_plan],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "principalObjectType": ws.principal_object_type,
                            "requireWriteConfirmation": ws.require_write_confirmation,
                        },
                        ensure_ascii=False,
                    ),
                    _now_iso(),
                ),
            )

    def get_project(self, project_id: str) -> ProjectWorkspace | None:
        """按 project_id 查出项目；注意 `(project_id,)` 末尾的逗号不能少——Python 里单元素元组必须加逗号！"""
        with self._lock:
            row = self.conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        if row is None:
            return None
        # 读出字符串 -> json.loads 变字典 -> Ontology.model_validate 还原并校验成强类型对象
        ont = Ontology.model_validate(json.loads(row["ontology_json"]))
        segs = [
            Segment(segment_id=s["segmentId"], content=s["content"], source=s.get("source", "sop"))
            for s in json.loads(row["segments_json"])
        ]
        raw_verb_plan = row["verb_plan_json"] if "verb_plan_json" in row.keys() and row["verb_plan_json"] else "[]"
        verb_plan = [
            VerbPlanItem.model_validate(item)
            for item in json.loads(raw_verb_plan)
            if isinstance(item, dict)
        ]
        raw_meta = row["meta_json"] if "meta_json" in row.keys() and row["meta_json"] else "{}"
        meta = json.loads(raw_meta) if isinstance(raw_meta, str) else {}
        if not isinstance(meta, dict):
            meta = {}
        return ProjectWorkspace(
            project_id=row["project_id"],
            title=row["title"],
            ontology=ont,
            segments=segs,
            tool_signatures=[
                normalize_stored_signature(s)
                for s in json.loads(row["tools_json"])
                if isinstance(s, dict)
            ],
            uploaded_files=json.loads(row["files_json"]),
            verb_plan=verb_plan,
            principal_object_type=meta.get("principalObjectType"),
            require_write_confirmation=bool(meta.get("requireWriteConfirmation", True)),
        )

    def list_projects(self) -> list[dict[str, Any]]:
        """按最近更新时间倒序（DESC）列出所有项目。"""
        with self._lock:
            rows = self.conn.execute("SELECT project_id, title, updated_at FROM projects ORDER BY updated_at DESC").fetchall()
        return [{"projectId": r["project_id"], "title": r["title"], "updatedAt": r["updated_at"]} for r in rows]

    def append_chat(
        self,
        project_id: str,
        role: str,
        content: str,
        traces: list[dict[str, Any]] | None = None,
    ) -> None:
        """往聊天记录表追加一条消息（role 为 'user' 或 'assistant'）。"""
        with self._lock:
            self.conn.execute(
                "INSERT INTO chat_messages(project_id, role, content, traces_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (project_id, role, content, json.dumps(traces or [], ensure_ascii=False), _now_iso()),
            )

    def list_chat(self, project_id: str, limit: int = 40) -> list[dict[str, Any]]:
        """取出最近 `limit` 条对话，并按时间从旧到新排好返回。

        【经典避坑示例】：
        假设数据库里有第 1~100 条聊天，你想拿“最新的 12 条（第 89~100 条）”：
        1) SQL 先写 `ORDER BY id DESC LIMIT 12` -> 拿到 [100, 99, ..., 89]（倒着的）；
        2) 再用 `list(reversed(rows))` 翻回来 -> 变成 [89, 90, ..., 100]（正序阅读）！
        """
        with self._lock:
            rows = self.conn.execute(
                "SELECT role, content, traces_json, created_at FROM chat_messages WHERE project_id = ? ORDER BY id DESC LIMIT ?",
                (project_id, limit),
            ).fetchall()
        rows = list(reversed(rows))
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "traces": json.loads(r["traces_json"]),
                "createdAt": r["created_at"],
            }
            for r in rows
        ]

    def add_modeling_memory(self, category: str, content: str) -> None:
        """往跨项目长期经验表记一条笔记。"""
        with self._lock:
            self.conn.execute(
                "INSERT INTO modeling_memory(category, content, created_at) VALUES (?, ?, ?)",
                (category, content, _now_iso()),
            )

    def list_modeling_memory(self, limit: int = 8) -> list[dict[str, Any]]:
        """取出最近 `limit` 条建模经验。"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT category, content, created_at FROM modeling_memory ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"category": r["category"], "content": r["content"], "createdAt": r["created_at"]} for r in rows]
