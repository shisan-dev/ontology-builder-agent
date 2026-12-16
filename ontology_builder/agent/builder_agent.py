"""轻量化原生 ReAct 智能体主循环（零 AgentScope、零重型框架黑盒）。

【零基础总览：这个文件是干嘛的？】
你可以把本文件想象成整个项目的“总指挥官（大脑）”：
- 用户发来一句话（例如“帮我根据 SOP 建订单本体”）；
- 大脑先把“规则说明书 + 当前项目进度 + 聊天记录”打包发给大模型；
- 大模型决定调用哪个工具（比如先搜 SOP、再建实体、再查错）；
- 大脑在循环里替它执行工具、用护栏防呆、把结果再喂回大模型，直到大模型说“建好了”为止！
"""

# ------------------------------------------------------------------------------
# 【语法小课堂 1：import（导入工具箱）】
# Python 自带很多工具箱，用 `import xxx` 或 `from xxx import yyy` 拿进来就能直接用。
# `from __future__ import annotations` 是一句固定写法：让后面的类型标注（如 `list[ToolTrace]`）
# 支持“先写类名、后面再定义这个类”，不会因为先后顺序报错。
# ------------------------------------------------------------------------------
from __future__ import annotations

import asyncio  # 异步并发库：用于 `await` 和把耗时同步任务丢到后台线程 `asyncio.to_thread`
import json     # JSON 工具箱：把 Python 字典转成文本字符串（dumps），或把文本解析回字典（loads）
import time     # 计时工具箱：用 `time.perf_counter()` 精确测量每一步花了多少毫秒
# dataclass：装饰器，自动帮你写好类的初始化方法 `__init__`
# field：给列表/字典字段设置“每次新建对象都生成一份全新空容器”的工厂函数
from dataclasses import dataclass, field
# 类型提示工具：Any=任意类型，Awaitable=可 await 的异步结果，Callable=可调用的函数
from typing import Any, Awaitable, Callable

import openai   # OpenAI 官方 SDK（兼容千问 / DeepSeek / 阿里云等所有 OpenAI 格式接口）

# 下面是从本项目自己写的其他模块里导入类/函数
from ontology_builder.context.manager import BuilderContextManager
from ontology_builder.core.ownership import calibrate_ontology_ownership
from ontology_builder.core.validator import lint_ontology
from ontology_builder.core.verb_plan import build_verb_plan_skeleton
from ontology_builder.harness.guards import EvidenceProvenanceGuard, LoopDetector, MonotonicDriftGuard
from ontology_builder.memory.store import ProjectMemoryStore, ProjectWorkspace
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever, make_openai_embedder
from ontology_builder.tools.registry import OPENAI_TOOL_SCHEMAS, OntologyToolSuite

# 这里的 `.credentials` 前面的小圆点 `.` 表示“当前同一个文件夹（agent/）里的 credentials.py”
from .credentials import get_any_api_key, get_api_key, resolve_provider_config
from .verb_planner import apply_induced_schema, enrich_verb_plan, induce_schema_from_verb_plan

# ------------------------------------------------------------------------------
# 【语法小课堂 2：类型别名（给复杂函数签名起个短名字）】
# `Callable[[参数1类型, 参数2类型], 返回值类型]` 表示“一个函数长什么样”。
# 比如这里表示：任何符合 `LLMCompleteFn` 的函数，都必须：
#   - 接收参数1：对话列表 `list[dict[str, Any]]`（例如 [{"role": "user", "content": "你好"}]）
#   - 接收参数2：工具清单 `list[dict[str, Any]] | None`（竖线 `|` 表示“或者”，即可以是列表，也可以是 None 空值）
#   - 返回值：异步字典 `Awaitable[dict[str, Any]]`（调用时需要加 `await`）
# 好处：写单元测试时可以传一个假函数 `fake_llm` 进来顶替真大模型，不花一分钱就能跑全流程测试！
# ------------------------------------------------------------------------------
LLMCompleteFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Awaitable[dict[str, Any]]]


# ------------------------------------------------------------------------------
# 【语法小课堂 3：`@dataclass` 装饰器是什么？】
# 看到 `@xxx` 写在 class 上面，叫“装饰器”，相当于给下面的类自动加 Buff。
# 如果不写 `@dataclass`，你每次建一个“纯存数据的类”，都得自己手写一大段重复的 `__init__`：
#     class ToolTrace:
#         def __init__(self, tool_name, arguments, ok, latency_ms, summary=""):
#             self.tool_name = tool_name
#             self.arguments = arguments
#             ...
# 写了 `@dataclass` 后，Python 自动帮你生成 `__init__`！
# 举个例子，后面你可以直接这样创建一个对象：
#     trace = ToolTrace("run_ontology_lint", {}, True, 12.3456)
#     print(trace.tool_name)  # 输出 "run_ontology_lint"
#     print(trace.summary)    # 没传就自动用默认值 ""
# ------------------------------------------------------------------------------
@dataclass
class ToolTrace:
    """记录单次工具调用的执行轨迹（前端对话气泡下方的小圆点芯片就是渲染这个列表）。"""

    # 下面每一行都是 `字段名: 类型`（叫类型标注，写给程序员和编辑器看，提示这个字段该放什么数据）
    tool_name: str              # 字符串（text），例如 "upsert_object_type"
    arguments: dict[str, Any]   # 字典（键值对），key 是字符串，value 可以是任意类型 Any，例如 {"api_name": "Order"}
    ok: bool                    # 布尔值，只能是 True（成功）或 False（失败）
    latency_ms: float           # 浮点数（小数），记录耗时毫秒数，例如 15.68
    summary: str = ""           # 带默认值 `= ""` 的字符串：创建对象时不传它，就默认是空字符串

    # 【语法小课堂 4：类的方法、`self` 和 `-> 返回值类型`】
    # - `def to_dict(self) -> dict[str, Any]:`
    #   1) `def` 表示定义一个函数；写在 class 里面的函数叫“方法”。
    #   2) `self` 固定放在第一个参数位，代表“当前这个具体对象自己”（比如上面例子里的 `trace`）。
    #      调用时写 `trace.to_dict()`，Python 会自动把 `trace` 传给 `self`。
    #   3) `-> dict[str, Any]` 表示这个方法执行完后会返回一个字典。
    def to_dict(self) -> dict[str, Any]:
        """转为前端约定的小驼峰（camelCase）JSON 字典。

        为什么要转一下？因为 Python 习惯用下划线命名（`tool_name`），而前端 JS 习惯用小驼峰（`toolName`）。
        """
        return {
            "toolName": self.tool_name,
            "arguments": self.arguments,
            "ok": self.ok,
            # round(数字, 2)：四舍五入保留 2 位小数，例如 round(12.3456, 2) -> 12.35
            "latencyMs": round(self.latency_ms, 2),
            "summary": self.summary,
        }


@dataclass
class LoopOutcome:
    """单个 ReAct 循环（完整对话或单条目子循环）的内部执行结果。"""

    reply: str = ""
    traces: list[ToolTrace] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    steps: int = 0
    error: str | None = None
    hit_max_iters: bool = False


@dataclass
class BuilderTurnResult:
    """单轮用户对话（一次 chat() 调用）打包返回给前端的完整结果。"""

    reply: str
    latency_ms: float
    retrieval_mode: str  # 本轮实际生效的检索模式：hybrid_bm25_embedding_rrf / bm25_only / bm25_fallback
    # 【语法小课堂 5：为什么列表/字典默认值要写 `field(default_factory=list)`，不能直接写 `= []`？】
    # 因为在 Python 里，如果直接写 `tool_traces: list = []`，所有对象会共享同一个列表（A 往里加东西，B 也会多出来）！
    # 写成 `field(default_factory=list)` 的意思是：“每新建一个 BuilderTurnResult，就调用一次 list() 造一个全新的空列表”。
    tool_traces: list[ToolTrace] = field(default_factory=list)
    ontology_version: int = 1
    token_usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "latencyMs": round(self.latency_ms, 2),
            "retrievalMode": self.retrieval_mode,
            # 【语法小课堂 6：列表推导式 `[表达式 for 元素 in 列表]`】
            # `[t.to_dict() for t in self.tool_traces]` 等价于：
            #     res = []
            #     for t in self.tool_traces:
            #         res.append(t.to_dict())
            # 作用：把列表里每一个 ToolTrace 对象都转成字典，组成一个新列表。
            "toolTraces": [t.to_dict() for t in self.tool_traces],
            "ontologyVersion": self.ontology_version,
            "tokenUsage": self.token_usage,
        }


# 三个引号 """...""" 可以写跨越多行的长字符串，这里存放给大模型的“行为准则说明书”
_SYSTEM_POLICY = """你是 OntologyBuilder（可执行本体架构师智能体），基于三层本体范式（Semantic 对象与关系 / Kinetic 动作与前置护栏 / Dynamic 会话与归属隔离）与“动词优先（Verb-First）”原则帮助用户构建与精修可执行本体。

核心建模顺序与原则：
1. **动词优先规划**：若当前存在写工具且【动作清单】为空，必须先调用 `plan_actions_from_verbs` 生成动作骨架并从 SOP 补全前置条件；如纯 SOP 驱动且无工具签名，先用 `search_sop_segments` 检索条款。绝不凭空臆造原文未提及的字段。
2. **逐条处理 pending 动作并由护栏反推属性**：逐条读取 `pending` 条目——先调用 `get_verb_plan_item` 查看完整前置条件与参数签名，再调用 `upsert_action_type` 建动作（参数必须与签名严格对齐）。规则引用了尚不存在的实体属性时，根据护栏 `MISSING_PROPERTY` 提示并核对 SOP 后再用 `upsert_object_type` 补齐属性，不要预先堆砌未被引用的字段。
   - 命名规范：ObjectType 用 PascalCase，属性/LinkType 用 camelCase，ActionType 用 kebab-case。
   - 实体权威绑定：凡涉及状态/资格校验的实体主键入参，声明为 `objectReference<Entity>`，前置条件路径锚定在实体属性（如 `param.order.status`）或 `session.authenticatedUserId` / `session.userConfirmed`。
   - 条件 DSL 格式：`{"left": "param.order.status", "op": "eq", "right": {"const": "pending"}}`（常量包在 `{"const": ...}` 中）。
3. **形式化与非形式化分离**：SOP 条款或清单中的条款能用条件 DSL 表达时写入 `submission_criteria`；无法表达的（跨属性算术、意图完备性、依赖对话口头陈述等）必须写入 `unformalized_criteria` 并给出原因和证据。禁止为了凑规则而编造 SOP 中不存在的布尔标志字段或无意义的比较。
4. **护栏自修原则**：工具返回 `guardErrors` 时，按 `hint` 逐条修复后重新提交，不要绕开护栏。
5. **收尾校验、只读锚点与归属隔离**：动作清单处理完后，为每个读工具调用 `upsert_read_only_anchor` 建立只读锚点；调用 `run_ontology_lint()` 检查路径、伪谓词与写/读工具覆盖，收到 `UNUSED_PROPERTY` 提示时，先确认 SOP 中是否确有用途，不要直接删除（删除属性需要用户明确指令）；遇到动作清单中状态为 `needs_review` 的条目，先重新对齐 `toolBinding`；遇到 `orphaned` 条目，向用户确认是否删除，不要自行删除；最后按主体实体调用 `calibrate_ownership(principal_object_type=...)` 补齐归属隔离与写前确认规则。
"""


# ------------------------------------------------------------------------------
# 【语法小课堂 7：参数列表里的单独星号 `*`】
# `def func(a, *, char_budget=36000)` 中，星号 `*` 后面的参数只能用“名字=值”的方式传：
#   正确：_compact_working_messages(messages, char_budget=20000)
#   报错：_compact_working_messages(messages, 20000)
# 这样别人读调用代码时，一眼就知道 20000 代表字符预算，不会猜半天。
# ------------------------------------------------------------------------------
_PINNED_TOOL_NAMES = {"get_tool_signatures", "get_verb_plan_item"}

_SUBLOOP_ALLOWED_TOOLS = {
    "upsert_action_type",
    "upsert_object_type",
    "upsert_link_type",
    "search_sop_segments",
    "get_current_ontology",
}

_SUBLOOP_ACTION_SYSTEM_PROMPT = """你是单动作提交执行器。你只需编译并提交当前这 1 个写动作，使之通过全部护栏校验。

条件 DSL 速查与完整 JSON 示例：
- Comparison 运算符：eq, neq, lt, lte, gt, gte, in, not_in, contains, is_null, non_empty；逻辑组合：all / any / not。
- `condition` 必须直接写扁平 JSON 对象，**严禁外层套 `{"cmp": ...}`**，也严禁写成 `{"eq": [...]}`！
  * 等值比较：`{"left": "param.workOrder.status", "op": "eq", "right": {"const": "OPEN"}}`
  * 会话确认/归属：`{"left": "session.userConfirmed", "op": "eq", "right": {"const": true}}`、`{"left": "session.authenticatedUserId", "op": "eq", "right": "param.workOrder.requesterId"}`
  * 枚举/列表包含（`in`/`not_in` 右侧列表必须包在 `{"const": [...]}` 中）：`{"left": "param.reason", "op": "in", "right": {"const": ["a", "b"]}}`
  * 一元判空（不写 `right`）：`{"left": "param.locationLine1", "op": "non_empty"}`
  * 组合示例：`{"any": [{"left": "param.voucher.sourceType", "op": "neq", "right": {"const": "voucher"}}, {"left": "param.voucher.balance", "op": "gte", "right": "param.workOrder.totalAmount"}]}`、`{"all": [...]}`
- `criterionId` 必须为 `camelCase`（小写字母开头、仅含字母数字，禁止连字符 `-` 或下划线 `_`）。
- 路径字符串直接写裸字符串，严禁把 `param.` / `session.` / `user.` / `now()` 包进 `{"const": ...}`！字面常量才写 `{"const": ...}`。
- 二元比较中的实体引用必须点取具体属性（如 `param.workOrder.workOrderId`），禁止直接写 2 段裸路径 `param.workOrder`。
- 实体提升约定：凡签名参数匹配已有实体主键（包括 `List[str]` 如 `*_ids`），在动作 `parameters` 中一律声明为单值 `"objectReference<Entity>"` 并使用字符串简写绑定到工具参数（运行时自动逐元素展开）。
- `List[Dict]` 参数（工具签名含 `itemFields`）绑定到实体时用 `{"toolParam": "...", "keyFields": [...]}`，只取标量字段用 `{"toolParam": "...", "field": "..."}`。
- 禁止差价近似：若 SOP 要求凭证余额覆盖的是【新旧差价/差额（`new - old`）】，**严禁近似写成 `balance >= new.price`**，只能写入 `unformalized_criteria`！其它无法用无算术单步 DSL 表达的条款（如对话意图完备性检查）同样放入 `unformalized_criteria` 并附真实 `evidence_ids`。

执行要求：
- 用户消息已完整提供当前实体属性表、动作清单条目、预检索 SOP 段落（含前置全局规范）与工具签名。
- 若无缺失属性，第一步直接调用 upsert_action_type 提交！不要多余调用 get_current_ontology。
- 若返回 guardErrors，严格按 hint 修复并重新调用 upsert_action_type（仅缺属性时补 upsert_object_type）。
- 一旦 upsert_action_type 返回 "ok": true，立刻结束并简要回复，不要再调用其它工具。"""


def _build_entity_schema_summary(ws: ProjectWorkspace) -> dict[str, Any]:
    """构建紧凑的实体字段与关系表，预注入子循环避免反复调用 get_current_ontology。"""
    objects = {}
    for ot in ws.ontology.object_types:
        props_summary: dict[str, Any] = {}
        for pname, pdef in ot.properties.items():
            entry: dict[str, Any] = {"dataType": pdef.data_type}
            if pdef.enum:
                entry["enum"] = pdef.enum
            props_summary[pname] = entry
        objects[ot.api_name] = {
            "primaryKey": ot.primary_key,
            "properties": props_summary,
        }
    links = [
        {
            "apiName": lt.api_name,
            "sourceObjectType": lt.source_object_type,
            "targetObjectType": lt.target_object_type,
            "cardinality": lt.cardinality,
            "foreignKeyProperty": lt.foreign_key_property,
        }
        for lt in ws.ontology.link_types
    ]
    return {"objectTypes": objects, "linkTypes": links}


def _msg_char_len(msg: dict[str, Any]) -> int:
    """估算单条消息的字符数（同时计入 content 与 assistant.tool_calls 参数）。"""
    length = len(str(msg.get("content") or ""))
    tcalls = msg.get("tool_calls")
    if isinstance(tcalls, list):
        for tc in tcalls:
            fn = (tc or {}).get("function") or {}
            length += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return length


def _compact_working_messages(messages: list[dict[str, Any]], *, char_budget: int = 18000) -> None:
    """原地压缩过长的工具调用历史，防止单轮多次调工具把大模型上下文窗口撑爆。

    保护策略：
    - 同时统计 content 与 assistant.tool_calls 参数长度；
    - `get_tool_signatures` 返回值置顶豁免，避免后续写 toolBinding 时忘掉真实参数名；
    - 保留最近 4 条工具输出与最近 2 轮工具调用参数完整，仅压缩更早轮次的超长载荷且保持合法 JSON 与 tool_call_id 配对。
    """
    total = sum(_msg_char_len(m) for m in messages)
    if total <= char_budget:
        return

    # 建立 tool_call_id -> 工具名 映射，用于识别需要豁免截断的工具（如 get_tool_signatures）
    tc_id_to_name: dict[str, str] = {}
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                tc_id = str((tc or {}).get("id") or "")
                fn_name = str(((tc or {}).get("function") or {}).get("name") or "")
                if tc_id and fn_name:
                    tc_id_to_name[tc_id] = fn_name

    # 1. 压缩更早的 tool 返回（保留最近 4 条完整，且豁免 _PINNED_TOOL_NAMES）
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    for idx in tool_indices[:-4]:
        tc_id = str(messages[idx].get("tool_call_id") or "")
        if tc_id_to_name.get(tc_id) in _PINNED_TOOL_NAMES:
            continue
        raw = str(messages[idx].get("content") or "")
        if len(raw) > 320:
            messages[idx]["content"] = raw[:280] + "... [已压缩早期工具输出]"

    # 2. 压缩更早的 assistant.tool_calls 超长参数（保留最近 2 轮完整，且保持合法 JSON）
    assistant_tc_indices = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]
    ]
    for idx in assistant_tc_indices[:-2]:
        new_tcalls: list[dict[str, Any]] = []
        changed = False
        for tc in messages[idx]["tool_calls"]:
            fn = (tc or {}).get("function")
            if not isinstance(fn, dict):
                new_tcalls.append(tc)
                continue
            raw_args = str(fn.get("arguments") or "")
            if len(raw_args) <= 320:
                new_tcalls.append(tc)
                continue
            compact_obj: dict[str, Any] = {"_compacted": True}
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    for key in ("api_name", "display_name", "query", "principal_object_type"):
                        if key in parsed:
                            compact_obj[key] = parsed[key]
            except Exception:
                pass
            new_tcalls.append({**tc, "function": {**fn, "arguments": json.dumps(compact_obj, ensure_ascii=False)}})
            changed = True
        if changed:
            messages[idx]["tool_calls"] = new_tcalls


# ------------------------------------------------------------------------------
# 【语法小课堂 10：函数里面套函数（闭包 Closure） + `async def` 异步函数】
# 1) 为什么 `_make_openai_complete_fn` 里面又定义了一个 `async def _complete` 并把它 return 出去？
#    这就是“闭包”：外层函数把 `api_key / base_url / model_name` 记在内存小口袋里，
#    返回一个干干净净的 `_complete(messages, tools)` 函数。
#    之后主循环调用它时，就不用每次都重新传 api_key 了！
# 2) `async def` 表示异步函数（里面可以写 `await` 等待网络回复，等待期间服务器还能同时处理别的请求，不会卡死）。
# ------------------------------------------------------------------------------
def _make_openai_complete_fn(*, api_key: str, base_url: str, model_name: str, provider: str) -> LLMCompleteFn:
    """构造一个屏蔽系统代理、专属于当前请求的异步大模型调用函数。"""

    async def _complete(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        # trust_env=False：不读取电脑系统代理环境变量，防止 macOS 开梯子时报错
        # timeout=120.0：为慢思考推理模型（如 deepseek-v4-pro）预留充足单步响应窗口
        http_client = openai.DefaultAsyncHttpxClient(trust_env=False, timeout=120.0)
        client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1, http_client=http_client)

        # 【语法小课堂 11：`try ... finally ...`】
        # 不管 try 里面是正常拿到模型回复，还是断网报错，finally 里的 `await http_client.aclose()` 都一定会执行！
        # 就像进房间开灯（创建连接），走的时候无论如何都要关灯（关闭连接），防止资源泄漏。
        try:
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.1,  # 温度越低回答越稳定严谨（0~2 之间，0.1 适合写结构化代码/本体）
            }
            if tools:
                kwargs["tools"] = tools
            # `in ("qianwen", "aliyun")` 判断 provider 是不是这两个字符串之一
            if provider in ("qianwen", "aliyun"):
                kwargs["extra_body"] = {"enable_thinking": False}

            # 【语法小课堂 12：`**kwargs` 字典解包】
            # 如果 kwargs = {"model": "qwen-plus", "temperature": 0.1}，
            # 写 `create(**kwargs)` 就完全等价于 `create(model="qwen-plus", temperature=0.1)`！
            resp = await client.chat.completions.create(**kwargs)
            choice = resp.choices[0].message

            # 把 SDK 返回的工具调用对象列表，转换成纯 Python 字典列表，方便后面直接塞回 messages
            tcalls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in (choice.tool_calls or [])  # `or []` 技巧：如果 tool_calls 是 None，就当成空列表 [] 遍历，不会报错
            ]
            usage = resp.usage
            return {
                "content": choice.content or "",
                "tool_calls": tcalls,
                "usage": {
                    # getattr(对象, "属性名", 默认值)：安全读取属性，哪怕 usage 是 None 也不会崩，直接返回 0
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                },
            }
        finally:
            await http_client.aclose()

    return _complete


class OntologyBuilderAgentService:
    """轻量原生 ReAct 编排器：把上下文、混合检索、细粒度工具和护栏串成一个完整闭环。"""

    # `__init__` 是 Python 类的“构造函数”，在创建对象 `svc = OntologyBuilderAgentService(store)` 时自动运行
    def __init__(
        self,
        store: ProjectMemoryStore,
        *,
        complete_fn: LLMCompleteFn | None = None,
        max_iters: int = 14,
    ) -> None:
        self.store = store
        self.context_mgr = BuilderContextManager(store)
        self.complete_fn = complete_fn  # 测试时传入假函数；正常运行传 None（自动连真实 API）
        self.max_iters = max_iters      # 最多允许模型在一轮里连续思考/调工具 14 次，防止死循环烧钱

    def _build_retriever(
        self,
        ws: ProjectWorkspace,
        *,
        api_key: str | None,
        provider: str,
        base_url: str,
    ) -> HybridSegmentRetriever:
        """构建当前项目的混合检索器（普通同步方法，外层通过 `asyncio.to_thread` 放到后台线程跑）。"""
        embed_fn = None
        # 安全细节：只有 aliyun/qianwen 才用对应 base_url 调向量接口，绝不把 deepseek 的 Key 错发给阿里云
        if api_key and provider in ("aliyun", "qianwen"):
            embed_fn = make_openai_embedder(api_key=api_key, base_url=base_url, timeout=6.0)
        return HybridSegmentRetriever(ws.segments, embed_fn=embed_fn)

    async def _resolve_llm_and_retriever(
        self,
        ws: ProjectWorkspace,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> tuple[HybridSegmentRetriever, LLMCompleteFn | None, str | None]:
        """解析模型配置、API Key 并构建项目混合检索器（供 chat 与 run_verb_plan 复用）。"""
        if self.complete_fn is not None:
            prov, base_url, model_name = resolve_provider_config(provider, model)
            api_key: str | None = "injected"
        elif provider is None:
            api_key, _, auto_prov = get_any_api_key()
            prov, base_url, model_name = resolve_provider_config(auto_prov, model)
        else:
            prov, base_url, model_name = resolve_provider_config(provider, model)
            api_key, _ = get_api_key(prov)

        retriever = await asyncio.to_thread(
            self._build_retriever,
            ws,
            api_key=(api_key if self.complete_fn is None else None),
            provider=prov,
            base_url=base_url,
        )
        if self.complete_fn is None and not api_key:
            return retriever, None, None

        llm_fn = self.complete_fn or _make_openai_complete_fn(
            api_key=api_key or "",
            base_url=base_url,
            model_name=model_name,
            provider=prov,
        )
        return retriever, llm_fn, api_key

    async def _run_react_loop(
        self,
        *,
        ws: ProjectWorkspace,
        suite: OntologyToolSuite,
        messages: list[dict[str, Any]],
        llm_fn: LLMCompleteFn,
        tool_schemas: list[dict[str, Any]],
        max_iters: int,
        start_version: int,
        allow_deletions: bool,
    ) -> LoopOutcome:
        """执行原生 ReAct 工具推理循环（含死循环/幻觉/漂移/出口 Lint 自修护栏）。"""
        traces: list[ToolTrace] = []
        drift_guard = MonotonicDriftGuard(ws.ontology.model_copy(deep=True))
        loop_detector = LoopDetector(max_identical_calls=2)
        provenance_guard = EvidenceProvenanceGuard({s.segment_id for s in ws.segments})
        allowed_tool_names = {
            str((s.get("function") or {}).get("name") or "")
            for s in tool_schemas
            if isinstance(s, dict)
        }

        prompt_tokens = 0
        completion_tokens = 0
        steps = 0
        lint_repaired_once = False
        reply = ""
        hit_max_iters = False
        error: str | None = None

        try:
            for _step in range(max_iters):
                _compact_working_messages(messages)
                steps += 1
                resp = await llm_fn(messages, tool_schemas)

                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

                tcalls = resp.get("tool_calls") or []
                content = (resp.get("content") or "").strip()

                # 【分支 A】大模型没有返回 tool_calls -> 说明本轮推理准备结束
                if not tcalls:
                    if ws.ontology.version > start_version and not lint_repaired_once:
                        lint_errors = list(lint_ontology(ws.ontology, tool_signatures=ws.tool_signatures)["errors"])
                        if not allow_deletions:
                            drift = drift_guard.check(ws.ontology)
                            if drift["droppedObjects"]:
                                lint_errors.append(f"意外删除了已有 ObjectType: {drift['droppedObjects']}")
                            if drift["droppedActions"]:
                                lint_errors.append(f"意外删除了已有 ActionType: {drift['droppedActions']}")
                        if lint_errors:
                            lint_repaired_once = True
                            messages.append({"role": "assistant", "content": content or "准备结束建模。"})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": "静态校验发现以下结构问题，请调用工具修复后再结束：\n- " + "\n- ".join(lint_errors),
                                }
                            )
                            continue

                    reply = content or "已完成当前建模步骤，请切至「本体审阅」查看结果。"
                    break

                # 【分支 B】大模型要调工具 -> 先把它的工具调用请求记录进 messages
                messages.append({"role": "assistant", "content": content, "tool_calls": tcalls})

                for idx_tc, tc in enumerate(tcalls):
                    tc_id = tc.get("id") or f"call_{_step}_{idx_tc}"
                    fn_info = tc.get("function") or {}
                    tname = str(fn_info.get("name") or "")
                    raw_args = fn_info.get("arguments") or "{}"
                    step_t0 = time.perf_counter()

                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        if not isinstance(args, dict):
                            raise ValueError("工具参数必须是 JSON 对象")
                    except Exception as exc:
                        err_payload = {"ok": False, "error": f"JSON 参数解析失败：{exc}"}
                        traces.append(ToolTrace(tname, {}, False, 0.1, err_payload["error"]))
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(err_payload, ensure_ascii=False)})
                        continue

                    if tname not in allowed_tool_names:
                        err_payload = {"ok": False, "error": f"当前模式未开放工具 {tname!r}，请仅使用当前允许的工具。"}
                        traces.append(ToolTrace(tname, args, False, 0.1, err_payload["error"]))
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(err_payload, ensure_ascii=False)})
                        continue

                    # 护栏 1：防死循环
                    if loop_detector.record_and_check(tname, args):
                        err_payload = {"ok": False, "error": f"LoopDetector: 检测到重复调用 {tname}，已阻断死循环，请总结当前结果。"}
                        traces.append(ToolTrace(tname, args, False, 0.1, err_payload["error"]))
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(err_payload, ensure_ascii=False)})
                        continue

                    # 护栏 2：防幻觉引用
                    all_ev_ids: list[str] = []
                    ev_ids = args.get("evidence_ids")
                    if isinstance(ev_ids, list):
                        all_ev_ids.extend(ev_ids)
                    for list_key in (
                        "unformalized_criteria",
                        "formal_preconditions",
                        "unformalized_preconditions",
                        "state_effects",
                    ):
                        raw_items = args.get(list_key)
                        if isinstance(raw_items, list):
                            for item in raw_items:
                                if isinstance(item, dict):
                                    item_ev = item.get("evidence_ids")
                                    if not isinstance(item_ev, list):
                                        item_ev = item.get("evidenceIds")
                                    if isinstance(item_ev, list):
                                        all_ev_ids.extend(item_ev)
                    if all_ev_ids:
                        ok_ev, invalid_ids = provenance_guard.check(all_ev_ids)
                        if not ok_ev:
                            err_payload = {
                                "ok": False,
                                "error": f"EvidenceProvenanceGuard: 拒绝不存在的 SOP 段落引用 {invalid_ids}，请先用 search_sop_segments 查询真实段落 ID。",
                            }
                            traces.append(ToolTrace(tname, args, False, 0.1, err_payload["error"]))
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(err_payload, ensure_ascii=False)})
                            continue

                    # 特殊异步工具：plan_actions_from_verbs 需要复用本轮 llm_fn 进行一次批量 SOP 补全
                    if tname == "plan_actions_from_verbs":
                        refresh_flag = bool(args.get("refresh", False))
                        skeleton = build_verb_plan_skeleton(ws.tool_signatures, ws.verb_plan, refresh=refresh_flag)
                        if refresh_flag:
                            targets = list(skeleton)
                        else:
                            targets = [
                                it
                                for it in skeleton
                                if it.status != "done"
                                and not it.formal_preconditions
                                and not it.unformalized_preconditions
                                and not it.state_effects
                            ]
                        enriched_targets, enrich_report = await enrich_verb_plan(
                            targets,
                            ws.segments,
                            suite.retriever,
                            llm_fn,
                            tool_signatures=ws.tool_signatures,
                        )
                        enrich_usage = enrich_report.get("usage") or {}
                        prompt_tokens += int(enrich_usage.get("prompt_tokens") or 0)
                        completion_tokens += int(enrich_usage.get("completion_tokens") or 0)

                        enriched_map = {it.action_api_name: it for it in enriched_targets}
                        ws.verb_plan = [enriched_map.get(it.action_api_name, it) for it in skeleton]
                        await asyncio.to_thread(self.store.save_project, ws)

                        ok_exec = bool(enrich_report.get("ok", True))
                        result = {
                            "ok": ok_exec,
                            "count": len(ws.verb_plan),
                            "pendingCount": sum(1 for it in ws.verb_plan if it.status == "pending"),
                            "items": [
                                {
                                    "actionApiName": it.action_api_name,
                                    "toolName": it.tool_name,
                                    "status": it.status,
                                    "formalCount": len(it.formal_preconditions),
                                    "unformalizedCount": len(it.unformalized_preconditions),
                                }
                                for it in ws.verb_plan
                            ],
                            "report": enrich_report,
                        }
                        if not ok_exec and enrich_report.get("error"):
                            result["error"] = enrich_report["error"]
                        result_json = json.dumps(result, ensure_ascii=False)
                        traces.append(
                            ToolTrace(
                                tool_name=tname,
                                arguments=args,
                                ok=ok_exec,
                                latency_ms=(time.perf_counter() - step_t0) * 1000.0,
                                summary=result_json[:180],
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_json})
                        continue

                    if tname == "induce_schema_from_verbs":
                        refresh_flag = bool(args.get("refresh", False))
                        if not refresh_flag and ws.ontology.object_types:
                            result = {
                                "ok": True,
                                "skipped": True,
                                "reason": "当前本体已包含 ObjectType，传入 refresh=true 可重新诱导。",
                                "objectTypesCount": len(ws.ontology.object_types),
                            }
                            ok_exec = True
                        else:
                            induced_payload, induce_report = await induce_schema_from_verb_plan(
                                ws.verb_plan,
                                ws.tool_signatures,
                                ws.segments,
                                suite.retriever,
                                llm_fn,
                            )
                            induce_usage = induce_report.get("usage") or {}
                            prompt_tokens += int(induce_usage.get("prompt_tokens") or 0)
                            completion_tokens += int(induce_usage.get("completion_tokens") or 0)
                            ok_exec = bool(induce_report.get("ok", True))
                            if ok_exec and induced_payload:
                                apply_report = await asyncio.to_thread(apply_induced_schema, suite, induced_payload)
                                result = {"ok": True, "induction": induce_report, "applied": apply_report}
                            else:
                                result = {
                                    "ok": False,
                                    "error": induce_report.get("error") or "反向模式诱导未返回有效对象",
                                    "induction": induce_report,
                                }
                        result_json = json.dumps(result, ensure_ascii=False)
                        traces.append(
                            ToolTrace(
                                tool_name=tname,
                                arguments=args,
                                ok=ok_exec,
                                latency_ms=(time.perf_counter() - step_t0) * 1000.0,
                                summary=result_json[:180],
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_json})
                        continue

                    ok_exec, result = await asyncio.to_thread(suite.dispatch, tname, args)
                    result_json = json.dumps(result, ensure_ascii=False)
                    traces.append(
                        ToolTrace(
                            tool_name=tname,
                            arguments=args,
                            ok=ok_exec,
                            latency_ms=(time.perf_counter() - step_t0) * 1000.0,
                            summary=result_json[:180],
                        )
                    )
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_json})

            if not reply:
                hit_max_iters = True
                reply = "已达到单轮最大工具推理步数，请查看「本体审阅」中的阶段性成果或继续指令精修。"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            reply = f"模型调用异常（{type(exc).__name__}）：请确认网络通道或 Keychain 密钥可用后重试。"

        return LoopOutcome(
            reply=reply,
            traces=traces,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            steps=steps,
            error=error,
            hit_max_iters=hit_max_iters,
        )

    async def chat(
        self,
        project_id: str,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> BuilderTurnResult:
        """执行一轮完整的用户建模对话（整个智能体的核心入口）。"""
        t0 = time.perf_counter()  # 记录开始时间（秒），结束时用 `(now - t0) * 1000` 算出耗时毫秒数
        ws = self.store.get_project(project_id)
        if ws is None:
            # raise 主动抛出异常，外层 Web 接口（app.py）会捕获 KeyError 并返回 HTTP 404
            raise KeyError(f"Project {project_id} not found")

        retriever, llm_fn, _ = await self._resolve_llm_and_retriever(ws, provider=provider, model=model)
        suite = OntologyToolSuite(ws, self.store, retriever)

        # 如果本地没配任何 API 密钥，温和提示用户，不崩溃
        if llm_fn is None:
            reply = "未检测到本地 API 密钥（环境变量 `ONTOGPT_API_KEY` / `DASHSCOPE_API_KEY` 或 macOS Keychain），请配置后重试。"
            self.store.append_chat(project_id, "user", message, [])
            self.store.append_chat(project_id, "assistant", reply, [])
            return BuilderTurnResult(
                reply=reply,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode=retriever.mode,
                ontology_version=ws.ontology.version,
            )

        start_version = ws.ontology.version
        allow_deletions = any(k in message.lower() for k in ("删除", "移除", "重建", "清空", "delete", "remove", "reset"))

        ctx_block = self.context_mgr.build_system_context(ws, retrieval_mode=retriever.mode)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_POLICY + "\n\n" + ctx_block},
        ]
        for row in self.context_mgr.get_recent_messages(project_id):
            txt = (row.get("content") or "").strip()
            if txt and row.get("role") in ("user", "assistant"):
                messages.append({"role": row["role"], "content": txt})
        messages.append({"role": "user", "content": message})

        outcome = await self._run_react_loop(
            ws=ws,
            suite=suite,
            messages=messages,
            llm_fn=llm_fn,
            tool_schemas=OPENAI_TOOL_SCHEMAS,
            max_iters=self.max_iters,
            start_version=start_version,
            allow_deletions=allow_deletions,
        )

        token_usage = {
            "promptTokens": outcome.prompt_tokens,
            "completionTokens": outcome.completion_tokens,
            "totalTokens": outcome.prompt_tokens + outcome.completion_tokens,
        }
        self.store.append_chat(project_id, "user", message, [])
        self.store.append_chat(project_id, "assistant", outcome.reply, [t.to_dict() for t in outcome.traces])
        return BuilderTurnResult(
            reply=outcome.reply,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            retrieval_mode=retriever.mode,
            tool_traces=outcome.traces,
            ontology_version=ws.ontology.version,
            token_usage=token_usage,
        )

    async def run_verb_plan(
        self,
        project_id: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        only_pending: bool = True,
        max_iters_per_item: int = 8,
        action_names: list[str] | None = None,
        induce_schema: bool | None = None,
        auto_calibrate: bool | None = None,
    ) -> dict[str, Any]:
        """按动作清单逐条执行独立短上下文子 ReAct 循环，防止长轨迹超时与 token 膨胀。"""
        ws = self.store.get_project(project_id)
        if ws is None:
            raise KeyError(f"Project {project_id} not found")

        retriever, llm_fn, _ = await self._resolve_llm_and_retriever(ws, provider=provider, model=model)
        if llm_fn is None:
            err = "未检测到本地 API 密钥（环境变量 `ONTOGPT_API_KEY` / `DASHSCOPE_API_KEY` 或 macOS Keychain），请配置后重试。"
            return {
                "items": [],
                "lintReport": lint_ontology(ws.ontology, tool_signatures=ws.tool_signatures),
                "tokenUsage": {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0},
                "ontologyVersion": ws.ontology.version,
                "error": err,
            }

        suite = OntologyToolSuite(ws, self.store, retriever)
        plan_prompt_tokens = 0
        plan_completion_tokens = 0

        # 阶段 1：若动作清单为空，先走 P3 的确定性骨架 + 一次批量补全（附带只读工具摘要）
        if not ws.verb_plan:
            skeleton = build_verb_plan_skeleton(ws.tool_signatures, ws.verb_plan, refresh=False)
            enriched, enrich_report = await enrich_verb_plan(
                skeleton,
                ws.segments,
                retriever,
                llm_fn,
                tool_signatures=ws.tool_signatures,
            )
            enrich_usage = enrich_report.get("usage") or {}
            plan_prompt_tokens += int(enrich_usage.get("prompt_tokens") or 0)
            plan_completion_tokens += int(enrich_usage.get("completion_tokens") or 0)
            ws.verb_plan = enriched
            await asyncio.to_thread(self.store.save_project, ws)

        # 阶段 2：若当前工作区无实体定义（或显式指定 induce_schema=True），执行 02-induce 反向模式诱导
        schema_induction_report: dict[str, Any] | None = None
        should_induce = induce_schema if induce_schema is not None else (not ws.ontology.object_types)
        if should_induce:
            induced_payload, induce_report = await induce_schema_from_verb_plan(
                ws.verb_plan,
                ws.tool_signatures,
                ws.segments,
                retriever,
                llm_fn,
            )
            induce_usage = induce_report.get("usage") or {}
            plan_prompt_tokens += int(induce_usage.get("prompt_tokens") or 0)
            plan_completion_tokens += int(induce_usage.get("completion_tokens") or 0)
            apply_report: dict[str, Any] | None = None
            if induce_report.get("ok") and induced_payload:
                apply_report = await asyncio.to_thread(apply_induced_schema, suite, induced_payload)
            schema_induction_report = {
                "induce": induce_report,
                "apply": apply_report,
            }

        if action_names is not None:
            name_set = {str(n).strip() for n in action_names if str(n).strip()}
            selected_items = [it for it in ws.verb_plan if it.action_api_name in name_set]
        elif only_pending:
            selected_items = [it for it in ws.verb_plan if it.status in ("pending", "failed")]
        else:
            selected_items = list(ws.verb_plan)

        # 阶段 3：子循环工具白名单瘦身（仅保留单动作提交直接需要的 5 个工具）
        sub_tool_schemas = [
            s
            for s in OPENAI_TOOL_SCHEMAS
            if str((s.get("function") or {}).get("name") or "") in _SUBLOOP_ALLOWED_TOOLS
        ]

        seg_by_id = {s.segment_id: s for s in ws.segments}
        sig_by_tool = {str(s.get("name") or ""): s for s in ws.tool_signatures if isinstance(s, dict)}
        global_prefix_ids = [s.segment_id for s in ws.segments[:8]]
        item_results: list[dict[str, Any]] = []
        items_prompt_tokens = 0
        items_completion_tokens = 0

        for item in selected_items:
            api_name = item.action_api_name
            # 收集该条目全部关联的 SOP 原文段落，并自动并入前置全局规范段落（segments[:8]）
            ev_ids_ordered: list[str] = []
            for candidate_list in (
                item.evidence_ids,
                *[fp.evidence_ids for fp in item.formal_preconditions],
                *[up.evidence_ids for up in item.unformalized_preconditions],
                *[se.evidence_ids for se in item.state_effects],
                global_prefix_ids,
            ):
                for sid in candidate_list:
                    if sid not in ev_ids_ordered:
                        ev_ids_ordered.append(sid)
            item_segments = [
                {"segmentId": sid, "source": seg_by_id[sid].source, "content": seg_by_id[sid].content}
                for sid in ev_ids_ordered
                if sid in seg_by_id
            ]
            item_sig = sig_by_tool.get(item.tool_name)
            schema_summary = _build_entity_schema_summary(ws)

            ctx_block = self.context_mgr.build_system_context(ws, retrieval_mode=retriever.mode)
            item_user_payload = "\n\n".join(
                [
                    "【当前实体属性与关系表（已诱导，缺失字段才补）】\n```json\n"
                    + json.dumps(schema_summary, ensure_ascii=False, indent=2)
                    + "\n```",
                    "【当前待处理动作清单条目】\n```json\n"
                    + json.dumps(item.model_dump(mode="json", by_alias=True, exclude_none=True), ensure_ascii=False, indent=2)
                    + "\n```",
                    "【关联 SOP 原文段落（已预检索含全局规范）】\n```json\n"
                    + json.dumps(item_segments, ensure_ascii=False, indent=2)
                    + "\n```",
                    "【对应工具签名】\n```json\n"
                    + json.dumps(item_sig, ensure_ascii=False, indent=2)
                    + "\n```",
                    f"请只完成动作 {api_name}：若无缺失属性直接提交；必要时补齐实体属性并确保通过护栏。不要处理其它动作。",
                ]
            )
            item_messages: list[dict[str, Any]] = [
                {"role": "system", "content": _SUBLOOP_ACTION_SYSTEM_PROMPT + "\n\n" + ctx_block},
                {"role": "user", "content": item_user_payload},
            ]

            outcome = await self._run_react_loop(
                ws=ws,
                suite=suite,
                messages=item_messages,
                llm_fn=llm_fn,
                tool_schemas=sub_tool_schemas,
                max_iters=max_iters_per_item,
                start_version=ws.ontology.version,
                allow_deletions=False,
            )

            latest_item = next((it for it in ws.verb_plan if it.action_api_name == api_name), item)
            err_msg = ""
            if outcome.error:
                err_msg = outcome.error
                suite._set_verb_plan_status(api_name, "failed", last_error=err_msg)
                await asyncio.to_thread(self.store.save_project, ws)
            elif latest_item.status != "done":
                err_msg = latest_item.last_error or (
                    f"达到单条目最大步数 {max_iters_per_item} 仍未提交成功"
                    if outcome.hit_max_iters
                    else "动作未完成提交"
                )
                suite._set_verb_plan_status(api_name, "failed", last_error=err_msg)
                await asyncio.to_thread(self.store.save_project, ws)

            final_item = next((it for it in ws.verb_plan if it.action_api_name == api_name), latest_item)
            item_tokens = {
                "promptTokens": outcome.prompt_tokens,
                "completionTokens": outcome.completion_tokens,
                "totalTokens": outcome.prompt_tokens + outcome.completion_tokens,
            }
            items_prompt_tokens += outcome.prompt_tokens
            items_completion_tokens += outcome.completion_tokens

            summary_line = f"[动作执行: {api_name}] 状态={final_item.status} · 步数={outcome.steps}"
            if err_msg:
                summary_line += f" · 错误={err_msg}"
            self.store.append_chat(project_id, "assistant", summary_line, [t.to_dict() for t in outcome.traces])

            item_results.append(
                {
                    "actionApiName": api_name,
                    "status": final_item.status,
                    "steps": outcome.steps,
                    "tokens": item_tokens,
                    "error": err_msg,
                }
            )

        # 阶段 4：确定性零 LLM 收尾（归属隔离与写前确认校准）
        should_calibrate = (
            auto_calibrate
            if auto_calibrate is not None
            else (action_names is None and bool(ws.principal_object_type))
        )
        calibration_report: dict[str, Any] | None = None
        if should_calibrate and ws.principal_object_type and ws.ontology.object_type(ws.principal_object_type) is not None:
            calibrated, calibration_report = calibrate_ontology_ownership(
                ws.ontology,
                ws.principal_object_type,
                require_write_confirmation=ws.require_write_confirmation,
            )
            ws.ontology = calibrated
            await asyncio.to_thread(self.store.save_project, ws)

        lint_report = lint_ontology(ws.ontology, tool_signatures=ws.tool_signatures)
        total_prompt = plan_prompt_tokens + items_prompt_tokens
        total_completion = plan_completion_tokens + items_completion_tokens
        res: dict[str, Any] = {
            "items": item_results,
            "lintReport": lint_report,
            "tokenUsage": {
                "promptTokens": total_prompt,
                "completionTokens": total_completion,
                "totalTokens": total_prompt + total_completion,
            },
            "ontologyVersion": ws.ontology.version,
        }
        if plan_prompt_tokens or plan_completion_tokens:
            res["planningTokenUsage"] = {
                "promptTokens": plan_prompt_tokens,
                "completionTokens": plan_completion_tokens,
                "totalTokens": plan_prompt_tokens + plan_completion_tokens,
            }
        if schema_induction_report is not None:
            res["schemaInductionReport"] = schema_induction_report
        if calibration_report is not None:
            res["calibrationReport"] = calibration_report
        return res
