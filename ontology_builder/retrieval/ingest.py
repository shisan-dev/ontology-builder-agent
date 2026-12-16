"""多格式资料接入与解析模块（PDF / Markdown / TXT / JSON 工具签名 / Python 源码 AST 解析）。

核心安全设计：
- 解析用户上传的 `.py` 业务代码时，绝不使用 `import` 或 `exec` 执行代码，而是使用 Python 标准库 `ast` 静态语法树解析；
- 解析 `.json` 工具签名时，兼容原生列表、`{"tools": [...]}`、`{"writeTools": [...], "readTools": [...]}` 以及标准 OpenAI Function Calling Schema。
"""
from __future__ import annotations

import ast  # Python 内置抽象语法树模块，可在不执行代码的前提下静态读取函数名、参数和类型注解
import io
import json
import re
from typing import Any

from .hybrid import Segment

VALID_TOOL_KINDS = frozenset({"write", "read", "unknown"})
VALID_KIND_SOURCES = frozenset({"explicit", "heuristic", "user"})
_READ_TOOL_PREFIXES = ("get_", "find_", "list_", "search_", "query_", "lookup_", "check_", "calculate_")
_UNKNOWN_TOOL_PREFIXES = ("transfer_",)


def infer_tool_kind(name: str) -> str:
    """根据工具函数名前缀启发式推断工具类型（read / unknown / write）。"""
    lower = (name or "").strip().lower()
    if lower.startswith(_READ_TOOL_PREFIXES):
        return "read"
    if lower.startswith(_UNKNOWN_TOOL_PREFIXES):
        return "unknown"
    return "write"


def _strip_optional_type(param_type: str) -> str:
    """剥离外层 Optional[...] 或 `| None` 包装，便于识别列表类型。"""
    t = (param_type or "").strip()
    while True:
        opt_m = re.fullmatch(r"(?:typing\.)?Optional\[(.+)\]", t)
        if opt_m:
            t = opt_m.group(1).strip()
            continue
        # 仅在括号深度为 0 时按 `|` 拆分，避免误拆 `List[A | dict]`
        parts: list[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(t):
            if ch in "[({":
                depth += 1
            elif ch in "])}":
                depth = max(0, depth - 1)
            elif ch == "|" and depth == 0:
                parts.append(t[start:idx].strip())
                start = idx + 1
        parts.append(t[start:].strip())
        if len(parts) > 1:
            non_none = [p for p in parts if p and p != "None"]
            if non_none and len(non_none) < len(parts):
                t = " | ".join(non_none)
                continue
        break
    return t


def _extract_list_element_type(param_type: str) -> str | None:
    """提取列表参数的元素类型名称（非列表类型返回 None）。

    移植自 ontology_agent/ontology_agent/tool_guardrail.py::_list_element_type，已适配 builder 工具签名解析（非列表类型返回 None）。
    """
    t = _strip_optional_type(param_type)
    m = re.fullmatch(r"(?:List|list)\[(.+)\]", t)
    if not m:
        return None
    inner = m.group(1).strip()
    parts = [p.strip() for p in inner.split("|") if p.strip() and p.strip().lower() not in ("dict", "none")]
    return parts[0] if parts else None


def _normalize_item_fields(raw: Any) -> dict[str, str] | None:
    """将结构化元素字段映射统一归一化为 `{fieldName: fieldType}`；空或非字典返回 None。"""
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, str] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, dict):
            out[key] = str(v.get("type") or "Any")
        else:
            out[key] = str(v or "Any")
    return out or None


def _resolve_param_item_fields(
    param_spec: dict[str, Any],
    param_type: str,
    type_schemas: dict[str, Any],
) -> dict[str, str] | None:
    """解析参数的元素字段 itemFields：优先读取参数直写定义，其次从顶层 typeSchemas 展开 List[X]。

    移植自 ontology_agent/ontology_agent/tool_guardrail.py::_resolve_item_fields，已适配 builder 归一化流程。
    """
    direct = _normalize_item_fields(param_spec.get("itemFields"))
    if direct is not None:
        return direct
    elem = _extract_list_element_type(param_type)
    if elem and isinstance(type_schemas.get(elem), dict):
        return _normalize_item_fields(type_schemas[elem])
    return None


def split_sop_segments(text: str, *, source_name: str = "sop.md", start_index: int = 1) -> list[Segment]:
    """将原始 SOP 文本按空行切分为带连续编号（S1, S2, ...）的检索段落；超长段落按行二次切分。"""
    # 统一 Windows(\r\n) 换行符，并按一个或多个空行切块
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text.replace("\r\n", "\n")) if b.strip()]
    segments: list[Segment] = []
    idx = start_index
    for blk in blocks:
        if len(blk) <= 900:
            segments.append(Segment(segment_id=f"S{idx}", content=blk, source=source_name))
            idx += 1
        else:
            # 超过 900 字的大段落按行重新打包成 ~700 字左右的小块，兼顾检索精度和语义完整
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            buf: list[str] = []
            buf_len = 0
            for ln in lines:
                if buf and buf_len + len(ln) > 700:
                    segments.append(Segment(segment_id=f"S{idx}", content="\n".join(buf), source=source_name))
                    idx += 1
                    buf, buf_len = [], 0
                buf.append(ln)
                buf_len += len(ln)
            if buf:
                segments.append(Segment(segment_id=f"S{idx}", content="\n".join(buf), source=source_name))
                idx += 1
    return segments


def _extract_fn_tool(node: ast.FunctionDef | ast.AsyncFunctionDef, filename: str) -> dict[str, Any]:
    """从单个 AST 函数节点提取统一的工具签名（支持位置参数、普通参数与 `*` 后的仅关键字参数）。"""
    params: list[dict[str, str]] = []
    # Python 函数参数在 AST 中分为三组：posonlyargs (/前) + args (普通) + kwonlyargs (*后)
    all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
    for arg in all_args:
        if arg.arg in ("self", "cls"):  # 类方法的 self/cls 不是业务入参，跳过
            continue
        # ast.unparse() 可把任意类型注解 AST 节点（如 `list[str] | None`）还原成可读字符串
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else "Any"
        params.append({"name": arg.arg, "type": ann})
    ret = ast.unparse(node.returns) if node.returns is not None else "Any"
    raw_doc = ast.get_docstring(node) or ""
    doc = raw_doc.splitlines()[0].strip() if raw_doc else ""
    return {
        "name": node.name,
        "actionApiName": node.name.replace("_", "-"),  # 自动建议对应的 kebab-case Action 名称
        "kind": infer_tool_kind(node.name),
        "kindSource": "heuristic",
        "parameters": params,
        "returnType": ret,
        "summary": doc,
        "source": filename,
    }


def parse_python_tool_signatures(source_code: str, *, filename: str = "tools.py") -> dict[str, Any]:
    """静态解析 `.py` 源码中的顶层公开函数和类公开方法（跳过 `_` 开头的私有函数与嵌套闭包）。"""
    tree = ast.parse(source_code)
    tools: list[dict[str, Any]] = []
    # 只遍历模块顶层 `tree.body` 和顶层类的 `node.body`，避免把函数内部的临时嵌套 helper 误当成外部工具
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            tools.append(_extract_fn_tool(node, filename))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("_"):
                    tools.append(_extract_fn_tool(sub, filename))
    return {"source": filename, "tools": tools}


def normalize_json_tool_signatures(parsed: Any, *, filename: str = "tools.json") -> list[dict[str, Any]]:
    """将常见多种 JSON 工具定义格式统一归一化为 `[{name, actionApiName, kind, kindSource, parameters, ...}]`。"""
    type_schemas: dict[str, Any] = {}
    if isinstance(parsed, dict) and isinstance(parsed.get("typeSchemas"), dict):
        type_schemas = parsed["typeSchemas"]

    # (原始工具条目, 来源桶显式分类)
    raw_entries: list[tuple[Any, str | None]] = []
    if isinstance(parsed, list):
        raw_entries = [(item, None) for item in parsed]
    elif isinstance(parsed, dict):
        has_split_buckets = any(
            isinstance(parsed.get(k), list) for k in ("writeTools", "readTools", "unknownTools")
        )
        if has_split_buckets:
            for bucket_key, bucket_kind in (
                ("writeTools", "write"),
                ("readTools", "read"),
                ("unknownTools", "unknown"),
            ):
                bucket_items = parsed.get(bucket_key)
                if isinstance(bucket_items, list):
                    for item in bucket_items:
                        raw_entries.append((item, bucket_kind))
        elif isinstance(parsed.get("tools"), list):
            raw_entries = [(item, None) for item in parsed["tools"]]
        elif parsed.get("name") or parsed.get("function"):
            raw_entries = [(parsed, None)]

    normalized: list[dict[str, Any]] = []
    for item, bucket_kind in raw_entries:
        if not isinstance(item, dict):
            continue
        # 兼容 OpenAI Function Schema：{"type": "function", "function": {"name": ..., "parameters": {"properties": {...}}}}
        fn_obj = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn_obj.get("name") or "").strip()
        if not name:
            continue

        explicit_kind = item.get("kind") or fn_obj.get("kind")
        if explicit_kind in VALID_TOOL_KINDS:
            kind = str(explicit_kind)
            kind_source = "explicit"
        elif bucket_kind in VALID_TOOL_KINDS:
            kind = bucket_kind
            kind_source = "explicit"
        else:
            kind = infer_tool_kind(name)
            kind_source = "heuristic"

        raw_params = fn_obj.get("parameters")
        params_out: list[dict[str, Any]] = []
        if isinstance(raw_params, list):
            for p in raw_params:
                if isinstance(p, dict) and p.get("name"):
                    ptype = str(p.get("type") or "Any")
                    entry: dict[str, Any] = {"name": str(p["name"]), "type": ptype}
                    item_fields = _resolve_param_item_fields(p, ptype, type_schemas)
                    if item_fields is not None:
                        entry["itemFields"] = item_fields
                    params_out.append(entry)
        elif isinstance(raw_params, dict) and isinstance(raw_params.get("properties"), dict):
            for pname, pspec in raw_params["properties"].items():
                spec_dict = pspec if isinstance(pspec, dict) else {}
                ptype = str(spec_dict.get("type") or "Any")
                entry = {"name": str(pname), "type": ptype}
                item_fields: dict[str, str] | None = None
                items_spec = spec_dict.get("items")
                if (
                    ptype == "array"
                    and isinstance(items_spec, dict)
                    and items_spec.get("type") in (None, "object")
                    and isinstance(items_spec.get("properties"), dict)
                ):
                    item_fields = _normalize_item_fields(items_spec["properties"])
                if item_fields is None:
                    item_fields = _resolve_param_item_fields(spec_dict, ptype, type_schemas)
                if item_fields is not None:
                    entry["itemFields"] = item_fields
                params_out.append(entry)
        normalized.append(
            {
                "name": name,
                "actionApiName": str(fn_obj.get("actionApiName") or name.replace("_", "-")),
                "kind": kind,
                "kindSource": kind_source,
                "parameters": params_out,
                "returnType": str(fn_obj.get("returnType") or "Any"),
                "summary": str(fn_obj.get("description") or fn_obj.get("summary") or ""),
                "source": filename,
            }
        )
    return normalized


def normalize_stored_signature(sig: dict[str, Any]) -> dict[str, Any]:
    """为持久化的旧工具签名补齐默认值（缺 kind 时按启发式规则补全，不改传入原字典）。"""
    out = dict(sig)
    name = str(out.get("name") or "").strip()
    out["name"] = name
    out["actionApiName"] = str(out.get("actionApiName") or name.replace("_", "-"))

    raw_kind = out.get("kind")
    if raw_kind in VALID_TOOL_KINDS:
        out["kind"] = str(raw_kind)
        raw_source = out.get("kindSource")
        out["kindSource"] = str(raw_source) if raw_source in VALID_KIND_SOURCES else "explicit"
    else:
        out["kind"] = infer_tool_kind(name)
        out["kindSource"] = "heuristic"

    raw_params = out.get("parameters")
    clean_params: list[dict[str, Any]] = []
    if isinstance(raw_params, list):
        for p in raw_params:
            if not isinstance(p, dict) or not p.get("name"):
                continue
            p_entry: dict[str, Any] = {
                "name": str(p["name"]),
                "type": str(p.get("type") or "Any"),
            }
            item_fields = _normalize_item_fields(p.get("itemFields"))
            if item_fields is not None:
                p_entry["itemFields"] = item_fields
            clean_params.append(p_entry)
    out["parameters"] = clean_params
    out["returnType"] = str(out.get("returnType") or "Any")
    out["summary"] = str(out.get("summary") or "")
    out["source"] = str(out.get("source") or "")
    return out


def extract_pdf_text(raw_bytes: bytes) -> str:
    """用 `pypdf` 从内存字节流中逐页提取 PDF 文本（无需落地临时文件）。"""
    from pypdf import PdfReader  # 延迟导入：没上传 PDF 时不占用启动时间

    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def ingest_uploaded_file(filename: str, raw_bytes: bytes, *, start_index: int = 1) -> dict[str, Any]:
    """统一文件接入路由：按后缀分发到 PDF、Python AST、JSON 工具签名或纯文本 SOP 切分器。"""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        text = extract_pdf_text(raw_bytes)
        segs = split_sop_segments(text, source_name=filename, start_index=start_index)
        return {"kind": "sop", "filename": filename, "segments": segs, "toolSignatures": []}

    # errors="replace"：遇到个别非 UTF-8 乱码字节时替换为占位符，不直接抛 UnicodeDecodeError
    text = raw_bytes.decode("utf-8", errors="replace")
    if lower.endswith(".py"):
        sigs = parse_python_tool_signatures(text, filename=filename)
        return {"kind": "tools", "filename": filename, "segments": [], "toolSignatures": sigs["tools"]}

    if lower.endswith(".json"):
        parsed = json.loads(text)
        norm_tools = normalize_json_tool_signatures(parsed, filename=filename)
        if not norm_tools:
            raise ValueError(f"{filename} 未包含可识别的工具签名（需包含 name 与 parameters）")
        return {"kind": "tools", "filename": filename, "segments": [], "toolSignatures": norm_tools}

    # 默认按 Markdown / TXT 业务 SOP 文本切分
    segs = split_sop_segments(text, source_name=filename, start_index=start_index)
    return {"kind": "sop", "filename": filename, "segments": segs, "toolSignatures": []}
