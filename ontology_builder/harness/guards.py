"""轻量运行时护栏（Runtime Harness Guards）。

【零基础总览：这个文件是干嘛的？】
大模型虽然聪明，但偶尔会犯三种低级毛病：
1. 瞎编出处（比如 SOP 只有 S1~S5，它硬写引用了 S99）-> 用 `EvidenceProvenanceGuard` 拦住；
2. 犯倔死循环（同一个工具同样参数反复调停不下来）-> 用 `LoopDetector` 拦住；
3. 改东丢西（让你加一个新字段，它顺手把你昨天建好的整个表给删了）-> 用 `MonotonicDriftGuard` 查出来。

这三个类全是纯 Python 几行逻辑、零额外模型成本、毫秒级执行。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ontology_builder.core.ir import Ontology


class EvidenceProvenanceGuard:
    """护栏 1：证据溯源校验器 —— 检查大模型引用的 SOP 段落号是不是真实存在。"""

    def __init__(self, valid_segment_ids: set[str]) -> None:
        # 【语法小课堂：`set` 集合类型】
        # `set` 类似数学里的集合（元素不重复，例如 {"S1", "S2", "S3"}）。
        # 在 list 里查 `"S99" in 列表` 要从头挨个翻；在 set 里查 `"S99" in 集合` 是一步直达（O(1) 速度）！
        self.valid_segment_ids = set(valid_segment_ids)

    # 返回值 `tuple[bool, list[str]]` 是“元组”，可以理解成一次返回两个打包好的值：(是否通过, 非法ID列表)
    def check(self, evidence_ids: list[str] | None) -> tuple[bool, list[str]]:
        """举个例子：
        合法段落是 {"S1", "S2"}：
        - check(["S1"])       -> 返回 (True, [])
        - check(["S1", "S99"]) -> 返回 (False, ["S99"])
        """
        if not evidence_ids or not self.valid_segment_ids:
            return True, []
        # 带 if 过滤条件的列表推导式：只把“不在合法集合里”的段落号挑出来
        invalid = [sid for sid in evidence_ids if sid not in self.valid_segment_ids]
        return len(invalid) == 0, invalid


@dataclass
class LoopDetector:
    """护栏 2：死循环检测器 —— 统计同一个工具+同样参数被连续调用了几次。"""

    max_identical_calls: int = 2
    # 每个 LoopDetector 实例独享一份空计数字典 `{指纹字符串: 调用次数}`
    _counts: dict[str, int] = field(default_factory=dict)

    def record_and_check(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """记录本次调用；如果超过上限（默认 2 次），返回 True 表示“快拦住它，陷入死循环了！”。"""
        # sort_keys=True：把字典按 key 字母排序后再转字符串！
        # 举例：{"b": 2, "a": 1} 和 {"a": 1, "b": 2} 都会变成 '{"a": 1, "b": 2}'，保证指纹完全一致
        key = f"{tool_name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
        # `dict.get(key, 0)`：如果 key 之前没出现过，就当成 0；出现过就取出旧次数，再 +1
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key] > self.max_identical_calls


class MonotonicDriftGuard:
    """护栏 3：单调性漂移检测器 —— 对比修改前后，找出被意外删丢的实体和动作。"""

    def __init__(self, baseline: Ontology) -> None:
        # 集合推导式 `{表达式 for 元素 in 列表}`：提取本轮开始前已有的全部实体名和动作名
        # 举例：self.baseline_objects 可能是 {"User", "Order"}
        self.baseline_objects = {o.api_name for o in baseline.object_types}
        self.baseline_actions = {a.api_name for a in baseline.action_types}

    def check(self, current: Ontology) -> dict[str, Any]:
        """用集合减法算出少了哪些名字。
        举例：原来是 {"User", "Order"}，改完变成了 {"User"}，
        那么 `{"User", "Order"} - {"User"}` 就等于 `{"Order"}` —— 一眼抓出被误删的 Order！
        """
        cur_objects = {o.api_name for o in current.object_types}
        cur_actions = {a.api_name for a in current.action_types}
        # sorted(...) 把集合转成按字母排好序的列表，方便打印和前端展示
        dropped_objects = sorted(self.baseline_objects - cur_objects)
        dropped_actions = sorted(self.baseline_actions - cur_actions)
        return {
            # `bool(列表)`：非空列表是 True，空列表 [] 是 False
            "driftDetected": bool(dropped_objects or dropped_actions),
            "droppedObjects": dropped_objects,
            "droppedActions": dropped_actions,
        }
