"""三层可执行本体中间表示（IR）与零 `eval` 声明式条件 DSL（基于 Pydantic v2）。

整套本体的所有数据结构都在这里通过强类型 Schema 约束：
1. Semantic（语义层）：`ObjectTypeDef`（实体与属性） + `LinkTypeDef`（实体间有向关系与外键）
2. Kinetic（动能层） ：`ActionTypeDef`（写操作动作、参数、`SubmissionCriterion` 前置护栏与 `ToolBindingDef`）
3. Dynamic（动态层） ：通过 `Condition` 声明式条件树把 `param.*` / `session.*` / `user.*` / `now()` 组合起来，完全不写可执行字符串代码，零 `eval` 风险。
"""
from __future__ import annotations

import re
import uuid
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator
from pydantic.alias_generators import to_camel

# 命名风格正则约束：让模型生成的本体字段名永远保持工程统一规范
PASCAL = r"^[A-Z][A-Za-z0-9]*$"          # 大驼峰，用于 ObjectType 名，如 Order / UserProfile
CAMEL = r"^[a-z][A-Za-z0-9]*$"           # 小驼峰，用于属性名、参数名、LinkType 名，如 orderId / userOrders
KEBAB = r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$" # 短横线小写，用于 ActionType 和 Ontology 名，如 cancel-order

# 合法的标量类型集合（frozenset 是不可变集合，成员查找 O(1) 且运行期防篡改）
SCALAR_TYPES = frozenset({"string", "integer", "long", "double", "decimal", "boolean", "date", "timestamp"})
_ARRAY_RE = re.compile(r"^array<([a-z]+)>$")
_OBJ_REF_RE = re.compile(r"^objectReference<([A-Z][A-Za-z0-9]*)>$")

# Literal 语法：编译期/校验期限定字段只能取这几个字面量之一
ScalarType = Literal["string", "integer", "long", "double", "decimal", "boolean", "date", "timestamp"]
Cardinality = Literal["ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_MANY"]
DecisionType = Literal["explicit", "derived", "inferred", "unconfirmed"]
UNARY_OPS = frozenset({"is_null", "non_empty"})  # 一元运算符（只需要 left，不需要 right）


def is_valid_property_type(dt: str) -> bool:
    """判断属性类型是否合法：标量类型 或 `array<标量>`。"""
    s = (dt or "").strip()
    if s in SCALAR_TYPES:
        return True
    m = _ARRAY_RE.match(s)
    return bool(m and m.group(1) in SCALAR_TYPES)


def is_valid_parameter_type(dt: str) -> bool:
    """判断动作参数类型是否合法：除了属性支持的类型外，还支持实体引用 `objectReference<PascalCase>`。"""
    s = (dt or "").strip()
    if is_valid_property_type(s):
        return True
    return bool(_OBJ_REF_RE.match(s))


class IRModel(BaseModel):
    """所有本体 IR 模型的公共基类。

    Pydantic v2 配置语法说明：
    - `alias_generator=to_camel`：Python 代码里写蛇形命名（`display_name`），对外 JSON 自动映射为小驼峰（`displayName`）。
    - `populate_by_name=True`：反序列化时既接受 `display_name` 也接受 `displayName`，兼容内部构造与前端/LLM JSON。
    - `extra="forbid"`：禁止出现未定义的“野生字段”，防止 LLM 凭空塞入脏键名。
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="forbid",
    )


class EvidenceItem(IRModel):
    """溯源证据项：把实体/关系/规则锚定回 SOP 原文段落编号（如 S1, S3）。"""

    evidence_ids: list[str] = Field(default_factory=list)
    quote: str = ""


class PropertyDef(IRModel):
    """ObjectType 下的单个属性定义。"""

    display_name: str = Field(min_length=1)
    data_type: str = "string"
    required: bool = False
    enum: list[Any] | None = None
    description: str = ""
    evidence_items: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("data_type")  # Pydantic v2 字段级校验器：赋值/反序列化时自动触发
    @classmethod
    def _validate_dtype(cls, v: str) -> str:
        s = (v or "").strip()
        if not is_valid_property_type(s):
            raise ValueError(f"非法属性类型 {v!r}；仅支持 {sorted(SCALAR_TYPES)} 或 array<标量>")
        return s


class ObjectTypeDef(IRModel):
    """语义层实体类型定义（如 User、Order、Invoice）。"""

    api_name: str = Field(pattern=PASCAL)
    display_name: str = Field(min_length=1)
    primary_key: str = Field(pattern=CAMEL)
    description: str = ""
    properties: dict[str, PropertyDef] = Field(default_factory=dict)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("properties")
    @classmethod
    def _validate_prop_keys(cls, v: dict[str, PropertyDef]) -> dict[str, PropertyDef]:
        for k in v:
            if not re.fullmatch(CAMEL, str(k)):
                raise ValueError(f"属性名 {k!r} 必须为 camelCase")
        return v


class LinkTypeDef(IRModel):
    """语义层实体间有向关系（ONE_TO_MANY 时 source 是 1 端、target 是多端，外键落在 target 上）。"""

    api_name: str = Field(pattern=CAMEL)
    display_name: str = Field(min_length=1)
    source_object_type: str = Field(pattern=PASCAL)
    target_object_type: str = Field(pattern=PASCAL)
    cardinality: Cardinality = "ONE_TO_MANY"
    forward_name: str = Field(pattern=CAMEL)  # 正向导航名（source -> target，如 User.orders）
    reverse_name: str = Field(pattern=CAMEL)  # 反向导航名（target -> source，如 Order.user）
    foreign_key_property: str | None = None   # 存放在 target 上的外键属性名（如 Order.userId）
    evidence_items: list[EvidenceItem] = Field(default_factory=list)


class Const(IRModel):
    """条件表达式里的字面量常量包装器：用 `{"const": "pending"}` 明确区分常量和字段路径 `"param.order.status"`。"""

    const: Any


ComparisonOp = Literal["eq", "neq", "lt", "lte", "gt", "gte", "in", "not_in", "contains", "is_null", "non_empty"]


class Comparison(IRModel):
    """叶子比较节点：如 `{"left": "param.order.status", "op": "eq", "right": {"const": "pending"}}`。"""

    left: Union[str, Const]
    op: ComparisonOp
    right: Union[str, Const, None] = None

    @model_validator(mode="after")  # 模型级校验器：所有字段解析完后，统一检查操作符和右值是否匹配
    def _check_arity(self):
        if self.op in UNARY_OPS and self.right is not None:
            raise ValueError(f"一元运算符 {self.op} 不接受 right 参数")
        if self.op not in UNARY_OPS and self.right is None:
            raise ValueError(f"二元运算符 {self.op} 必须提供 right（常量请写 {{'const': 值}}）")
        if self.op in ("in", "not_in") and isinstance(self.right, Const) and not isinstance(self.right.const, list):
            raise ValueError(f"{self.op} 的常量 right.const 必须是列表")
        return self


class AllCondition(IRModel):
    """逻辑与节点（AND）：所有子条件都为真才放行。"""

    all: list["Condition"] = Field(min_length=1)


class AnyCondition(IRModel):
    """逻辑或节点（OR）：任一子条件为真即放行。"""

    any: list["Condition"] = Field(min_length=1)


class NotCondition(IRModel):
    """逻辑非节点（NOT）：因为 `not` 是 Python 保留关键字，属性名用 `not_`，JSON 别名仍映射为 `"not"`。"""

    not_: "Condition" = Field(alias="not")


def _condition_tag(v: Any) -> str:
    """Pydantic v2 可调用鉴别器（Callable Discriminator）：根据字典里包含的键快速判断是哪种子节点，避免 Union 逐个试错。"""
    if isinstance(v, dict):
        for k in ("all", "any", "not"):
            if k in v:
                return k
        if "not_" in v:
            return "not"
        return "cmp"
    return {AllCondition: "all", AnyCondition: "any", NotCondition: "not"}.get(type(v), "cmp")


# 递归联合类型 Condition：使用 Annotated + Tag + Discriminator 实现高性能、报错精准的嵌套条件树
Condition = Annotated[
    Union[
        Annotated[AllCondition, Tag("all")],
        Annotated[AnyCondition, Tag("any")],
        Annotated[NotCondition, Tag("not")],
        Annotated[Comparison, Tag("cmp")],
    ],
    Discriminator(_condition_tag),
]

# 因为上面 3 个类在定义时前向引用了还未声明的 `Condition`，这里调用 model_rebuild() 完成递归绑定
AllCondition.model_rebuild()
AnyCondition.model_rebuild()
NotCondition.model_rebuild()


class ActionParameterDef(IRModel):
    """写操作 Action 的入参定义（标量 或 `objectReference<Entity>`）。"""

    display_name: str = Field(min_length=1)
    data_type: str
    required: bool = True
    description: str = ""

    @field_validator("data_type")
    @classmethod
    def _validate_param_dtype(cls, v: str) -> str:
        s = (v or "").strip()
        if not is_valid_parameter_type(s):
            raise ValueError(f"非法参数类型 {v!r}；仅支持标量、array<标量> 或 objectReference<PascalCase>")
        return s


class StructuredParamBinding(IRModel):
    """结构化列表/字典参数绑定：将外部工具的 dict 或 List[Dict] 参数显式映射到动作参数。

    移植自 ontology_agent/ontology_agent/schema.py::StructuredParamBinding，已适配 builder IR。
    """

    tool_param: str = Field(min_length=1)
    key_fields: list[str] | None = None
    key_separator: str = ":"
    field: str | None = None
    extract: Literal["length"] | None = None

    @model_validator(mode="after")
    def _exactly_one_selector(self):
        chosen = sum(x is not None for x in (self.key_fields, self.field, self.extract))
        if chosen != 1:
            raise ValueError("StructuredParamBinding 必须在 keyFields / field / extract 中严格指定恰好一项")
        if self.key_fields is not None and (not self.key_fields or any(not str(k).strip() for k in self.key_fields)):
            raise ValueError("StructuredParamBinding.keyFields 必须是非空字段名列表")
        if self.field is not None and not self.field.strip():
            raise ValueError("StructuredParamBinding.field 不能为空白")
        return self


ToolParamBindingValue = Union[str, StructuredParamBinding]


class ToolBindingDef(IRModel):
    """把本体里的 ActionType 映射到外部真实业务工具函数及参数名（如 `order -> order_id` 或结构化绑定）。"""

    tool_name: str = Field(min_length=1)
    parameter_bindings: dict[str, ToolParamBindingValue] = Field(default_factory=dict)


class UnformalizedCriterion(IRModel):
    """无法用条件 DSL 忠实表达的业务条款（需人工确认，禁止编造伪谓词凑规则）。

    移植自 ontology_agent/ontology_agent/schema.py::UnformalizedCriterion，已适配 builder IR。
    """

    text: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)


class ReadOnlyAnchorDef(IRModel):
    """只读查询工具在本体语义层的覆盖锚点，记录查询过滤属性与业务读取属性。"""

    tool_name: str = Field(min_length=1)
    object_type: str = Field(pattern=PASCAL)
    lookup_properties: list[str] = Field(default_factory=list)
    returned_properties: list[str] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("lookup_properties", "returned_properties")
    @classmethod
    def _validate_prop_names(cls, v: list[str]) -> list[str]:
        for p in v:
            if not re.fullmatch(CAMEL, str(p)):
                raise ValueError(f"只读锚点属性名 {p!r} 必须为 camelCase")
        return v


class SubmissionCriterion(IRModel):
    """单条写操作前置护栏规则（必须全部满足，Action 才允许提交执行）。"""

    criterion_id: str = Field(pattern=CAMEL)
    condition: Condition
    failure_message: str = Field(min_length=1)
    decision_type: DecisionType = "explicit"  # explicit=显式SOP条款, inferred=归属图自动推导
    derived_from: dict[str, Any] | None = None
    evidence_items: list[EvidenceItem] = Field(default_factory=list)


class ActionTypeDef(IRModel):
    """动能层写操作动作定义（如 cancel-order、approve-refund）。"""

    api_name: str = Field(pattern=KEBAB)
    display_name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, ActionParameterDef] = Field(default_factory=dict)
    submission_criteria: list[SubmissionCriterion] = Field(default_factory=list)
    unformalized_criteria: list[UnformalizedCriterion] = Field(default_factory=list)
    tool_binding: ToolBindingDef | None = None
    evidence_items: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("parameters")
    @classmethod
    def _validate_param_keys(cls, v: dict[str, ActionParameterDef]) -> dict[str, ActionParameterDef]:
        for k in v:
            if not re.fullmatch(CAMEL, str(k)):
                raise ValueError(f"动作参数名 {k!r} 必须为 camelCase")
        return v


class Ontology(IRModel):
    """顶层可执行本体根对象，包含三层全部定义与确定性 RID 标识。"""

    api_name: str = Field(default="untitled-ontology", pattern=KEBAB)
    display_name: str = Field(default="未命名本体", min_length=1)
    description: str = ""
    version: int = Field(default=1, ge=1)
    rid: str = ""
    object_types: list[ObjectTypeDef] = Field(default_factory=list)
    link_types: list[LinkTypeDef] = Field(default_factory=list)
    action_types: list[ActionTypeDef] = Field(default_factory=list)
    read_only_anchors: list[ReadOnlyAnchorDef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_rid(self):
        """如果未提供 rid，按 api_name 用 UUIDv5 确定性生成 Palantir 风格的资源标识符。"""
        if not self.rid:
            u = uuid.uuid5(uuid.NAMESPACE_URL, f"ontology-builder:{self.api_name}")
            self.rid = f"ri.ontology.main.ontology.{u}"
        return self

    def object_type(self, api_name: str) -> ObjectTypeDef | None:
        # next((生成器表达式), None)：找到第一个匹配项立刻返回，找不到返回 None
        return next((o for o in self.object_types if o.api_name == api_name), None)

    def link_type(self, api_name: str) -> LinkTypeDef | None:
        return next((l for l in self.link_types if l.api_name == api_name), None)

    def action_type(self, api_name: str) -> ActionTypeDef | None:
        return next((a for a in self.action_types if a.api_name == api_name), None)

    def compact_summary(self) -> dict[str, Any]:
        """生成超紧凑的本体骨架摘要，专门用于塞进 Agent 的 System Prompt（大幅节省 Token）。"""
        return {
            "apiName": self.api_name,
            "displayName": self.display_name,
            "version": self.version,
            "objectTypes": [
                {
                    "apiName": o.api_name,
                    "primaryKey": o.primary_key,
                    "properties": list(o.properties.keys()),
                }
                for o in self.object_types
            ],
            "linkTypes": [
                f"{l.source_object_type} --({l.cardinality}:{l.forward_name}/{l.reverse_name}, fk={l.foreign_key_property})--> {l.target_object_type}"
                for l in self.link_types
            ],
            "actionTypes": [
                {
                    "apiName": a.api_name,
                    "toolName": a.tool_binding.tool_name if a.tool_binding else None,
                    "parameters": {k: v.data_type for k, v in a.parameters.items()},
                    "criteriaCount": len(a.submission_criteria),
                    "unformalizedCount": len(a.unformalized_criteria),
                }
                for a in self.action_types
            ],
            "readOnlyAnchors": [f"{r.tool_name} -> {r.object_type}" for r in self.read_only_anchors],
        }
