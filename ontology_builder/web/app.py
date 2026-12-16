"""极简 FastAPI Web 服务入口（零内置假模板，纯用户上传资料驱动）。

仅暴露 6 个轻量 REST 接口：
- `GET  /`                           : 返回极简悬浮胶囊前端首页
- `POST /api/projects`               : 新建空白建模项目
- `GET  /api/projects`               : 列出全部项目
- `GET  /api/projects/{id}`          : 获取项目详情（当前本体、质量指标、对话历史、密钥就绪状态）
- `POST /api/projects/{id}/upload`   : 多文件分块上传（.pdf/.md/.txt/.json/.py，上限 20MB，同名工具自动去重）
- `POST /api/projects/{id}/chat`     : 驱动原生 ReAct Agent 执行一轮建模对话
- `GET  /api/projects/{id}/export`   : 下载编译后的 `.ontology.json` 文件
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ontology_builder.agent.builder_agent import OntologyBuilderAgentService
from ontology_builder.agent.credentials import get_any_api_key
from ontology_builder.core.signature_diff import apply_signature_diff_to_verb_plan, diff_tool_signatures
from ontology_builder.harness.evaluator import evaluate_ontology_quality
from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.ingest import (
    VALID_TOOL_KINDS,
    ingest_uploaded_file,
    normalize_stored_signature,
)

# Path(__file__).resolve() 获取当前文件的绝对路径；parents[2] 向上跳三级回到项目根目录
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 单文件上传大小硬上限 20MB


class ChatPayload(BaseModel):
    """前端发对话请求的 JSON 请求体校验模型。"""

    message: str
    provider: str | None = None
    model: str | None = None


class RunVerbPlanPayload(BaseModel):
    """按动作清单批量执行的请求体模型（字段均可选）。"""

    provider: str | None = None
    model: str | None = None
    actionNames: list[str] | None = None


async def _read_upload_bounded(upload: UploadFile, limit_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """按 1MB 分块异步读取上传文件，一旦累计超过上限立刻中止，避免超大文件把内存打爆（OOM）。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit_bytes:
            raise HTTPException(400, f"{upload.filename or '文件'} 超过 20MB 上限")
        chunks.append(chunk)
    return b"".join(chunks)


def _merge_tool_signatures(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> int:
    """按工具 `name` 幂等合并签名：重复上传修改过的 `.py`/`.json` 时原地覆盖更新，且保留用户手工设定的 kind。"""
    by_name: dict[str, int] = {
        str(item["name"]): idx
        for idx, item in enumerate(existing)
        if isinstance(item, dict) and item.get("name")
    }
    count = 0
    for tool in incoming:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        merged = normalize_stored_signature(tool)
        tname = merged["name"]
        if tname in by_name:
            prev = existing[by_name[tname]]
            if (
                isinstance(prev, dict)
                and prev.get("kindSource") == "user"
                and prev.get("kind") in VALID_TOOL_KINDS
            ):
                merged["kind"] = prev["kind"]
                merged["kindSource"] = "user"
            existing[by_name[tname]] = merged
        else:
            by_name[tname] = len(existing)
            existing.append(merged)
        count += 1
    return count


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """应用工厂函数（App Factory 模式）：单元测试可传入 `:memory:` 完全隔离磁盘数据库。"""
    if db_path is None:
        env_db = os.environ.get("ONTOLOGY_BUILDER_DB")
        db_path = Path(env_db) if env_db else (DEFAULT_DATA_DIR / "workspace.sqlite")
    store = ProjectMemoryStore(db_path=db_path)
    agent_service = OntologyBuilderAgentService(store)

    api = FastAPI(title="OntologyBuilder Agent")
    # 挂载前端静态资源目录（style.css / app.js）到 /static
    api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    # 把 store 和 service 挂在 api.state 上，方便测试或扩展中间件访问
    api.state.store = store
    api.state.agent_service = agent_service

    @api.get("/", response_class=HTMLResponse)
    def index_page():
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @api.post("/api/projects")
    def create_project():
        ws = store.create_project()
        return {"projectId": ws.project_id, "title": ws.title}

    @api.get("/api/projects")
    def list_projects():
        return {"projects": store.list_projects()}

    @api.get("/api/projects/{project_id}")
    def get_project(project_id: str):
        ws = store.get_project(project_id)
        if ws is None:
            raise HTTPException(404, "项目不存在")
        quality = evaluate_ontology_quality(ws.ontology)
        key, key_src, _ = get_any_api_key()
        return {
            "projectId": ws.project_id,
            "title": ws.title,
            "uploadedFiles": ws.uploaded_files,
            "segmentCount": len(ws.segments),
            "toolSignatureCount": len(ws.tool_signatures),
            "ontology": ws.ontology.model_dump(mode="json", by_alias=True),
            "quality": quality,
            "chatHistory": store.list_chat(project_id, limit=60),
            "llmReady": bool(key),
            "credentialSource": key_src,
        }

    @api.post("/api/projects/{project_id}/upload")
    async def upload_files(
        project_id: str,
        files: list[UploadFile] = File(...),
        replace_all_q: bool = Query(default=False, alias="replaceAll"),
        replace_all_f: bool = Form(default=False, alias="replaceAll"),
    ):
        ws = store.get_project(project_id)
        if ws is None:
            raise HTTPException(404, "项目不存在")
        replace_all = bool(replace_all_q or replace_all_f)
        added_segments = 0
        added_tools = 0
        names: list[str] = []
        incoming_tools: list[dict[str, Any]] = []
        for f in files:
            raw = await _read_upload_bounded(f)
            fname = f.filename or "upload.txt"
            try:
                parsed = ingest_uploaded_file(fname, raw, start_index=len(ws.segments) + 1)
            except Exception as exc:
                # `from None` 语法：隐藏内部原始堆栈，只向前端返回干净可读的 400 提示
                raise HTTPException(400, f"解析 {fname} 失败：{exc}") from None
            if parsed["kind"] == "sop":
                ws.segments.extend(parsed["segments"])
                added_segments += len(parsed["segments"])
            elif parsed["toolSignatures"]:
                ts = parsed["toolSignatures"]
                incoming_tools.extend(ts if isinstance(ts, list) else [ts])
            if fname not in ws.uploaded_files:
                ws.uploaded_files.append(fname)
            names.append(fname)

        sig_diff: dict[str, Any] = {"addedTools": [], "removedTools": [], "changedTools": []}
        if incoming_tools:
            old_sigs = list(ws.tool_signatures)
            sig_diff = diff_tool_signatures(old_sigs, incoming_tools, replace_all=replace_all)
            if replace_all:
                prev_user = {
                    str(s["name"]): s
                    for s in old_sigs
                    if isinstance(s, dict) and s.get("name") and s.get("kindSource") == "user"
                }
                new_list: list[dict[str, Any]] = []
                added_tools = _merge_tool_signatures(new_list, incoming_tools)
                for idx_t, item in enumerate(new_list):
                    prev = prev_user.get(item["name"])
                    if prev and prev.get("kind") in VALID_TOOL_KINDS:
                        new_list[idx_t]["kind"] = prev["kind"]
                        new_list[idx_t]["kindSource"] = "user"
                ws.tool_signatures = new_list
            else:
                added_tools = _merge_tool_signatures(ws.tool_signatures, incoming_tools)
            ws.verb_plan = apply_signature_diff_to_verb_plan(ws.verb_plan, ws.tool_signatures, sig_diff)

        store.save_project(ws)
        return {
            "ok": True,
            "uploaded": names,
            "addedSegments": added_segments,
            "addedTools": added_tools,
            "totalSegments": len(ws.segments),
            "totalTools": len(ws.tool_signatures),
            "signatureDiff": sig_diff,
        }

    @api.post("/api/projects/{project_id}/chat")
    async def chat_endpoint(project_id: str, req: ChatPayload):
        if not req.message.strip():
            raise HTTPException(400, "消息不能为空")
        try:
            res = await agent_service.chat(project_id, req.message, provider=req.provider, model=req.model)
            return res.to_dict()
        except KeyError:
            raise HTTPException(404, "项目不存在") from None

    @api.post("/api/projects/{project_id}/run-verb-plan")
    async def run_verb_plan_endpoint(project_id: str, req: RunVerbPlanPayload | None = Body(default=None)):
        payload = req or RunVerbPlanPayload()
        try:
            return await agent_service.run_verb_plan(
                project_id,
                provider=payload.provider,
                model=payload.model,
                action_names=payload.actionNames,
            )
        except KeyError:
            raise HTTPException(404, "项目不存在") from None

    @api.get("/api/projects/{project_id}/export")
    def export_ontology(project_id: str):
        ws = store.get_project(project_id)
        if ws is None:
            raise HTTPException(404, "项目不存在")
        data = ws.ontology.model_dump(mode="json", by_alias=True)
        # Content-Disposition: attachment 触发浏览器直接下载为文件而不是纯文本预览
        return JSONResponse(
            content=data,
            headers={"Content-Disposition": f'attachment; filename="{ws.ontology.api_name}.ontology.json"'},
        )

    return api


class _LazyASGIApp:
    """延迟初始化 ASGI 代理对象。

    为什么要写这个代理类？
    - 如果模块顶层直接写 `app = create_app()`，那每次单元测试只做 `from ontology_builder.web.app import create_app`，
      也会产生副作用（在磁盘上自动建 `data/workspace.sqlite`）；
    - 用代理类实现了 ASGI 协议的 `__call__(scope, receive, send)`，只有在真正收到第一个 HTTP 请求时才懒加载实例！
    """

    def __init__(self) -> None:
        self._instance: FastAPI | None = None

    def _get(self) -> FastAPI:
        if self._instance is None:
            self._instance = create_app()
        return self._instance

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        await self._get()(scope, receive, send)


app = _LazyASGIApp()


def main() -> None:
    """命令行启动入口（对应 `make web` 或 `ontology-builder-web`）。"""
    import uvicorn

    # factory=True：告诉 uvicorn 直接调用 create_app() 拿到 FastAPI 实例
    uvicorn.run("ontology_builder.web.app:create_app", factory=True, host="127.0.0.1", port=8782, reload=False)


if __name__ == "__main__":
    main()
