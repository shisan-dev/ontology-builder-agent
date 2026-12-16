"""零 LLM 确定性多对一归属图推导（Ownership Graph）与跨主体隔离自动校准。

核心算法思路（面试时非常适合展开讲）：
- 很多业务写操作（如取消订单、改收货地址、申请退款）都隐含一条铁律：“只能操作**自己名下**的对象”，但 LLM 很容易漏写这条跨实体归属护栏。
- 本模块不依赖 LLM 猜，而是把本体的 `ObjectType` 和带外键的 `ONE_TO_MANY`/`ONE_TO_ONE` 关系建成一张有向图，
  从认证主体（如 `User`）出发做 **BFS（广度优先搜索，最大深度 3）**：
  - 只有唯一最短归属路径的实体 -> 判定为 `owned`（私有归属，如 `OrderItem -> Order -> User`）；
  - 存在多条等长歧义路径的实体 -> 判定为 `ambiguous`（宁缺毋滥，不乱注）；
  - 不可达的公共实体（如 `Product`、`Store`） -> 判定为 `shared`（共享对象，不注归属隔离）。
- 然后遍历所有 `ActionType`，凡是入参持有 `owned` 实体引用的，自动补齐 `session.authenticatedUserId == param.<pid>.<归属路径>` 和可选的 `session.userConfirmed == true`！
"""
from __future__ import annotations

import re
from collections import deque  # 双端队列：BFS 标准数据结构，popleft() 是 O(1) 复杂度（比 list.pop(0) 快）
from typing import Any

from .ir import (
    AllCondition,
    AnyCondition,
    Comparison,
    Condition,
    Const,
    NotCondition,
    Ontology,
    SubmissionCriterion,
)
from .validator import _OBJ_REF_RE


def _to_pascal_suffix(name: str) -> str:
    """将任意参数名清洗为合法的大驼峰后缀，确保拼出来的 `criterionId` 永远符合 camelCase 正则。"""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", name or "") if p]
    if not parts:
        return "Target"
    return "".join(p[0].upper() + p[1:] for p in parts)


def build_ownership_graph(
    ont: Ontology,
    principal_object_type: str,
    *,
    max_depth: int = 3,
) -> dict[str, Any]:
    """从主体对象出发沿带外键的多对一/一对一关系做 BFS，将所有实体分类为 `owned` / `shared` / `ambiguous`。"""
    principal_ot = ont.object_type(principal_object_type)
    if principal_ot is None:
        return {
            "principalObjectType": principal_object_type,
            "principalFound": False,
            "classifications": {o.api_name: {"kind": "shared"} for o in ont.object_types},
        }

    # 构建邻接表：reverse_edges[父实体] = [(子实体, 边元数据), ...]
    # 注意图的方向是从“主体(父) -> 附属(子)”展开 BFS，实际生成路径时再反着从子指向父！
    reverse_edges: dict[str, list[tuple[str, dict[str, Any]]]] = {o.api_name: [] for o in ont.object_types}
    covered: set[tuple[str, str, str]] = set()

    for lt in ont.link_types:
        if lt.cardinality in ("ONE_TO_MANY", "ONE_TO_ONE") and lt.foreign_key_property:
            parent, child = lt.source_object_type, lt.target_object_type
            tgt_ot = ont.object_type(child)
            if (
                parent in reverse_edges
                and child in reverse_edges
                and parent != child
                and tgt_ot is not None
                and lt.foreign_key_property in tgt_ot.properties
            ):
                reverse_edges[parent].append(
                    (child, {"nav": lt.reverse_name, "fk": lt.foreign_key_property, "label": f"{child}.{lt.reverse_name}->{parent}"})
                )
                covered.add((child, parent, lt.foreign_key_property))

    # 补充直连外键：即便没显式建 LinkType，只要某实体直接包含主体主键（如 userId），也视为 1 跳直连归属
    for ot in ont.object_types:
        if ot.api_name == principal_object_type:
            continue
        if principal_ot.primary_key in ot.properties and (ot.api_name, principal_object_type, principal_ot.primary_key) not in covered:
            reverse_edges[principal_object_type].append(
                (ot.api_name, {"nav": None, "fk": principal_ot.primary_key, "label": f"{ot.api_name}.{principal_ot.primary_key}->{principal_object_type}"})
            )

    # 标准最短路 BFS：记录每个实体的最短深度 `best_depth` 及所有等长最短路径列表 `shortest`
    best_depth: dict[str, int] = {principal_object_type: 0}
    shortest: dict[str, list[list[dict[str, Any]]]] = {principal_object_type: [[]]}
    q: deque[str] = deque([principal_object_type])

    while q:
        cur = q.popleft()
        d = best_depth[cur]
        if d >= max_depth:
            continue
        for child, step in reverse_edges.get(cur, []):
            if step["nav"] is None and cur != principal_object_type:
                continue
            nd = d + 1
            if child in best_depth and best_depth[child] < nd:
                continue
            # `[step] + p`：把新的一跳拼在最前面，因为运行时是从子实体一路往主体父实体跳
            new_paths = [[step] + p for p in shortest[cur]]
            if child not in best_depth:
                best_depth[child] = nd
                shortest[child] = new_paths
                q.append(child)
            elif best_depth[child] == nd:
                # 发现等长替代路径 -> 收集起来（用于识别 ambiguous 歧义实体）
                existing = {tuple(s["label"] for s in p) for p in shortest[child]}
                for np in new_paths:
                    k = tuple(s["label"] for s in np)
                    if k not in existing:
                        shortest[child].append(np)
                        existing.add(k)

    # 根据 BFS 结果生成每个实体的分类与可直接用于条件 DSL 的相对路径 `dslRelativePath`
    classifications: dict[str, dict[str, Any]] = {}
    for ot in ont.object_types:
        name = ot.api_name
        if name not in shortest:
            classifications[name] = {"kind": "shared", "depth": None, "ownershipPath": []}
            continue
        paths = shortest[name]
        if len(paths) == 1:
            path = paths[0]
            if not path:
                # 主体自身（如 User），直接比对主键 userId
                rel_path = principal_ot.primary_key
            elif path[-1]["fk"] and all(s["nav"] is not None for s in path[:-1]):
                # 路径优化：最后一跳直接读外键（如 Order.userId 或 OrderItem.order.userId），省去一次多余的查表跳转！
                rel_path = ".".join([s["nav"] for s in path[:-1]] + [path[-1]["fk"]])
            else:
                rel_path = ".".join([s["nav"] for s in path] + [principal_ot.primary_key])
            classifications[name] = {
                "kind": "owned",
                "depth": len(path),
                "ownershipPath": [s["label"] for s in path],
                "dslRelativePath": rel_path,
            }
        else:
            classifications[name] = {
                "kind": "ambiguous",
                "depth": best_depth[name],
                "candidatePaths": [[s["label"] for s in p] for p in paths],
            }

    return {
        "principalObjectType": principal_object_type,
        "principalPrimaryKey": principal_ot.primary_key,
        "principalFound": True,
        "classifications": classifications,
    }


def _has_eq(cond: Condition, a: str, b: str | None = None, const_val: Any = None) -> bool:
    """检查条件树中是否已存在等价的 `a == b` 或 `a == const_val`（用于幂等去重，避免重复注入）。"""
    if isinstance(cond, AllCondition):
        return any(_has_eq(c, a, b, const_val) for c in cond.all)
    if isinstance(cond, AnyCondition):
        return any(_has_eq(c, a, b, const_val) for c in cond.any)
    if isinstance(cond, NotCondition):
        # 关键安全边界：取反的归属判断（NOT authUser == owner）绝不能算作已具备归属保护！
        return False
    if isinstance(cond, Comparison) and cond.op == "eq":
        if b is not None:
            return (cond.left == a and cond.right == b) or (cond.right == a and cond.left == b)
        if const_val is not None:
            return (
                (cond.left == a and isinstance(cond.right, Const) and cond.right.const == const_val)
                or (cond.right == a and isinstance(cond.left, Const) and cond.left.const == const_val)
            )
    return False


def calibrate_ontology_ownership(
    ont: Ontology,
    principal_object_type: str,
    *,
    require_write_confirmation: bool = True,
) -> tuple[Ontology, dict[str, Any]]:
    """幂等地为本体所有 ActionType 补齐缺失的跨实体归属隔离规则与写前确认规则。"""
    graph = build_ownership_graph(ont, principal_object_type)
    # 导出为纯 JSON dict 做不可变风格修改，最后重新通过 Ontology.model_validate 校验返回新实例
    data = ont.model_dump(mode="json", by_alias=True)
    injected: list[dict[str, Any]] = []

    if graph.get("principalFound"):
        for at_dict in data.get("actionTypes", []):
            at_obj = ont.action_type(at_dict["apiName"])
            assert at_obj is not None
            existing_ids = {sc.criterion_id for sc in at_obj.submission_criteria}

            # 1. 遍历 Action 的每个 objectReference 参数，若是 owned 实体且未写归属规则，自动注入
            for pid, pdef in at_obj.parameters.items():
                m = _OBJ_REF_RE.match(pdef.data_type)
                if not m:
                    continue
                tgt_ot = m.group(1)
                cls = graph["classifications"].get(tgt_ot, {"kind": "shared"})
                if cls["kind"] != "owned":
                    continue
                rhs = f"param.{pid}.{cls['dslRelativePath']}"
                if any(_has_eq(sc.condition, "session.authenticatedUserId", b=rhs) for sc in at_obj.submission_criteria):
                    continue
                cid = f"inferredOwnership{_to_pascal_suffix(pid)}"
                while cid in existing_ids:
                    cid += "2"
                existing_ids.add(cid)
                sc = SubmissionCriterion(
                    criterion_id=cid,
                    condition=Comparison(left="session.authenticatedUserId", op="eq", right=rhs),
                    failure_message=f"当前认证主体无权操作他人名下的 {tgt_ot}({pid})",
                    decision_type="inferred",
                    derived_from={"kind": "principal_isolation", "ownershipPath": cls["ownershipPath"], "resolvedPath": rhs},
                )
                at_dict.setdefault("submissionCriteria", []).append(sc.model_dump(mode="json", by_alias=True))
                injected.append({"action": at_obj.api_name, "criterionId": cid, "kind": "principal_isolation", "path": rhs})

            # 2. 若开启写前确认且尚未配置 `session.userConfirmed == true`，自动注入
            if require_write_confirmation:
                if not any(_has_eq(sc.condition, "session.userConfirmed", const_val=True) for sc in at_obj.submission_criteria):
                    cid = "inferredWriteConfirmation"
                    while cid in existing_ids:
                        cid += "2"
                    existing_ids.add(cid)
                    sc = SubmissionCriterion(
                        criterion_id=cid,
                        condition=Comparison(left="session.userConfirmed", op="eq", right=Const(const=True)),
                        failure_message="执行敏感写操作前必须先向用户展示详情并获得显式确认",
                        decision_type="inferred",
                        derived_from={"kind": "write_confirmation"},
                    )
                    at_dict.setdefault("submissionCriteria", []).append(sc.model_dump(mode="json", by_alias=True))
                    injected.append({"action": at_obj.api_name, "criterionId": cid, "kind": "write_confirmation"})

    if injected:
        data["version"] = int(data.get("version", 1)) + 1
    calibrated = Ontology.model_validate(data)
    return calibrated, {
        "ownershipGraph": graph,
        "injectedCount": len(injected),
        "injectedCriteria": injected,
    }
