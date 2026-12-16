"""内存 SQLite 对象存储沙箱：用于零 `eval` 地实测可执行本体的动作放行/拦截逻辑。

工作流程：
1. 在内存（`:memory:`）建一张通用对象表 `objects(object_type, pk, props_json)`；
2. `load_seed()` 灌入测试实体数据（如 2 个 User 和 1 个 Order）；
3. `validate_action()` 先检查必填参数与 `objectReference<Entity>` 引用的实体是否真实存在于表里，
   再递归求值每条 `SubmissionCriterion` 条件树（纯 Python 运算符，零 `eval`/`exec`），返回放行与否及失败清单。
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from .ir import (
    AllCondition,
    AnyCondition,
    Comparison,
    Condition,
    Const,
    NotCondition,
    Ontology,
)
from .validator import _OBJ_REF_RE


class SandboxEngine:
    """基于内存 SQLite 的确定性本体动作验证沙箱。"""

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        # 用一张极简 KV-JSON 表统一承载任意领域的所有 ObjectType，零建表迁移成本
        self.conn.execute(
            """
            CREATE TABLE objects (
                object_type TEXT NOT NULL,
                pk TEXT NOT NULL,
                props_json TEXT NOT NULL,
                PRIMARY KEY (object_type, pk)
            )
            """
        )

    def close(self) -> None:
        self.conn.close()

    def load_seed(self, seed_objects: dict[str, list[dict[str, Any]]]) -> int:
        """批量加载种子实体数据：`{实体名: [{主键: 值, ...}, ...]}`，返回成功加载的对象总数。"""
        count = 0
        for ot_name, rows in seed_objects.items():
            ot = self.ontology.object_type(ot_name)
            if ot is None:
                continue
            for row in rows:
                if ot.primary_key not in row:
                    continue
                pk = str(row[ot.primary_key])
                self.conn.execute(
                    "INSERT OR REPLACE INTO objects(object_type, pk, props_json) VALUES (?, ?, ?)",
                    (ot_name, pk, json.dumps(row, ensure_ascii=False)),
                )
                count += 1
        return count

    def get_object(self, ot_name: str, pk: str) -> dict[str, Any] | None:
        """按 `(实体类型, 主键)` 精确查询单个对象的属性字典。"""
        row = self.conn.execute(
            "SELECT props_json FROM objects WHERE object_type = ? AND pk = ?",
            (ot_name, str(pk)),
        ).fetchone()
        return json.loads(row["props_json"]) if row else None

    def _find_by_fk(self, target_ot: str, fk_prop: str, fk_val: Any) -> dict[str, Any] | None:
        """在目标实体中按外键值反查单个子对象（用于 `ONE_TO_ONE` 的正向导航）。"""
        rows = self.conn.execute(
            "SELECT props_json FROM objects WHERE object_type = ?",
            (target_ot,),
        ).fetchall()
        for r in rows:
            props = json.loads(r["props_json"])
            if str(props.get(fk_prop)) == str(fk_val):
                return props
        return None

    def _navigate(self, ot_name: str, props: dict[str, Any], nav: str) -> tuple[str, dict[str, Any]] | None:
        """执行单跳单值关系导航，与 `validator.py` 的单值路径规则严格对齐。"""
        for lt in self.ontology.link_types:
            if not lt.foreign_key_property:
                continue
            # 1. 反向导航（子 -> 父）：如 Order.user -> 读 Order.userId 主键查 User 表
            if lt.target_object_type == ot_name and lt.reverse_name == nav and lt.cardinality in ("ONE_TO_MANY", "ONE_TO_ONE"):
                fk_val = props.get(lt.foreign_key_property)
                if fk_val is not None:
                    parent = self.get_object(lt.source_object_type, str(fk_val))
                    if parent is not None:
                        return lt.source_object_type, parent
            # 2. 一对一正向导航（父 -> 唯一子）：如 Account.primaryInvoice -> 用 Account.accountId 查 Invoice
            if lt.source_object_type == ot_name and lt.forward_name == nav and lt.cardinality == "ONE_TO_ONE":
                src_ot = self.ontology.object_type(ot_name)
                if src_ot is not None:
                    pk_val = props.get(src_ot.primary_key)
                    if pk_val is not None:
                        child = self._find_by_fk(lt.target_object_type, lt.foreign_key_property, pk_val)
                        if child is not None:
                            return lt.target_object_type, child
        return None

    def _resolve(
        self,
        operand: Any,
        params: dict[str, Any],
        objs: dict[str, tuple[str, dict[str, Any]]],
        session: dict[str, Any],
    ) -> Any:
        """解析比较表达式左/右操作数的实际运行时取值。"""
        if isinstance(operand, Const):
            return operand.const
        if not isinstance(operand, str):
            return operand
        if operand == "now()":
            return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        if operand == "session.authenticatedUserId":
            return session.get("authenticatedUserId")
        if operand == "session.userConfirmed":
            return bool(session.get("userConfirmed", False))
        if operand == "user.id":
            return session.get("userId") or session.get("authenticatedUserId")
        if operand == "user.roles":
            return list(session.get("roles") or [])
        if operand.startswith("param."):
            parts = operand.split(".")
            if len(parts) == 2:
                return params.get(parts[1])  # 标量参数直接取入参值
            pair = objs.get(parts[1])
            if pair is None:
                return None
            cur_ot, cur_props = pair
            # 中间段 parts[2:-1] 全部是关系跳转，最后一段 parts[-1] 是目标属性名
            for seg in parts[2:-1]:
                nxt = self._navigate(cur_ot, cur_props, seg)
                if nxt is None:
                    return None
                cur_ot, cur_props = nxt
            return cur_props.get(parts[-1])
        return None

    def _eval(
        self,
        cond: Condition,
        params: dict[str, Any],
        objs: dict[str, tuple[str, dict[str, Any]]],
        session: dict[str, Any],
    ) -> bool:
        """递归求值声明式条件树（纯安全 Python 运算，零 `eval`）。"""
        if isinstance(cond, AllCondition):
            return all(self._eval(c, params, objs, session) for c in cond.all)
        if isinstance(cond, AnyCondition):
            return any(self._eval(c, params, objs, session) for c in cond.any)
        if isinstance(cond, NotCondition):
            return not self._eval(cond.not_, params, objs, session)
        if not isinstance(cond, Comparison):
            raise ValueError(f"Unsupported condition node: {type(cond).__name__}")

        lv = self._resolve(cond.left, params, objs, session)
        if cond.op == "non_empty":
            return bool(lv)
        if cond.op == "is_null":
            return lv is None

        rv = self._resolve(cond.right, params, objs, session)
        if cond.op == "eq":
            return lv == rv
        if cond.op == "neq":
            return lv != rv
        if cond.op == "in":
            return isinstance(rv, (list, tuple, set)) and lv in rv
        if cond.op == "not_in":
            return isinstance(rv, (list, tuple, set)) and lv not in rv
        if cond.op == "contains":
            if isinstance(lv, (list, tuple, set)):
                return rv in lv
            if isinstance(lv, str) and isinstance(rv, str):
                return rv in lv
            return False

        # 剩余仅支持有序大小比较运算符，未知操作符显式抛 ValueError
        if cond.op not in ("lt", "lte", "gt", "gte"):
            raise ValueError(f"Unsupported comparison operator: {cond.op!r}")
        if lv is None or rv is None:
            return False
        try:
            # 数值统一转 float 比较（注意 Python 里 bool 是 int 的子类，所以要显式排除 bool）
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)) and not isinstance(lv, bool) and not isinstance(rv, bool):
                a, b = float(lv), float(rv)
            elif type(lv) is type(rv):
                a, b = lv, rv
            else:
                a, b = str(lv), str(rv)
            if cond.op == "lt":
                return a < b
            if cond.op == "lte":
                return a <= b
            if cond.op == "gt":
                return a > b
            if cond.op == "gte":
                return a >= b
        except TypeError:
            return False
        return False

    def validate_action(self, action_api_name: str, parameters: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        """校验单次 Action 调用是否满足全部必填参数、对象存在性与前置护栏规则。"""
        t0 = time.perf_counter()
        at = self.ontology.action_type(action_api_name)
        if at is None:
            return {
                "allowed": False,
                "error": f"Unknown action {action_api_name}",
                "failedCriteria": [],
                "unformalizedCriteria": [],
                "requiresHumanReview": False,
                "latencyMs": 0.0,
            }

        objs: dict[str, tuple[str, dict[str, Any]]] = {}
        failed: list[dict[str, str]] = []

        # 第 1 步：检查必填参数 + 解析 objectReference<Entity> 到真实对象记录
        for pname, pdef in at.parameters.items():
            val = parameters.get(pname)
            if pdef.required and val is None:
                failed.append({"criterionId": f"required_{pname}", "message": f"Missing required parameter {pname}"})
                continue
            m = _OBJ_REF_RE.match(pdef.data_type)
            if m and val is not None:
                row = self.get_object(m.group(1), str(val))
                if row is None:
                    failed.append({"criterionId": f"exists_{pname}", "message": f"{m.group(1)}({val}) not found"})
                else:
                    objs[pname] = (m.group(1), row)

        # 第 2 步：逐条求值前置护栏 `submission_criteria`
        if not failed:
            for sc in at.submission_criteria:
                if not self._eval(sc.condition, parameters, objs, session):
                    failed.append({"criterionId": sc.criterion_id, "message": sc.failure_message})

        unformalized_texts = [uc.text for uc in at.unformalized_criteria]
        return {
            "allowed": len(failed) == 0,
            "failedCriteria": failed,
            "unformalizedCriteria": unformalized_texts,
            "requiresHumanReview": bool(unformalized_texts),
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 3),
        }
