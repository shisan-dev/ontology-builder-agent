"""Deterministic Ontology Quality Evaluator (Lint, Schema Bloat Rate, Ownership Mount Rate)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ontology_builder.core.ir import (
    AllCondition,
    AnyCondition,
    Comparison,
    Condition,
    NotCondition,
    Ontology,
    StructuredParamBinding,
)
from ontology_builder.core.validator import collect_used_properties, lint_ontology


def _has_auth_ownership(cond: Condition) -> bool:
    if isinstance(cond, AllCondition):
        return any(_has_auth_ownership(c) for c in cond.all)
    if isinstance(cond, AnyCondition):
        return any(_has_auth_ownership(c) for c in cond.any)
    if isinstance(cond, NotCondition):
        return False
    if isinstance(cond, Comparison) and cond.op == "eq":
        l_s = cond.left if isinstance(cond.left, str) else ""
        r_s = cond.right if isinstance(cond.right, str) else ""
        return (l_s == "session.authenticatedUserId" and r_s.startswith("param.") and len(r_s.split(".")) >= 3) or (
            r_s == "session.authenticatedUserId" and l_s.startswith("param.") and len(l_s.split(".")) >= 3
        )
    return False


def evaluate_ontology_quality(ont: Ontology) -> dict[str, Any]:
    """Compute core engineering quality metrics for any compiled executable Ontology."""
    lint = lint_ontology(ont)
    all_props = {(o.api_name, p) for o in ont.object_types for p in o.properties}
    used_props = collect_used_properties(ont)

    mounted_actions = 0
    unformalized_count = 0
    structured_binding_count = 0
    for at in ont.action_types:
        if any(_has_auth_ownership(sc.condition) for sc in at.submission_criteria):
            mounted_actions += 1
        unformalized_count += len(at.unformalized_criteria)
        if at.tool_binding:
            structured_binding_count += sum(
                1 for bval in at.tool_binding.parameter_bindings.values() if isinstance(bval, StructuredParamBinding)
            )

    zombie_props = sorted(f"{ot}.{p}" for ot, p in (all_props - used_props))
    bloat_rate = round(len(zombie_props) / len(all_props), 4) if all_props else 0.0
    total_actions = len(ont.action_types)
    ownership_mount_rate = round(mounted_actions / total_actions, 4) if total_actions else 0.0

    return {
        "valid": lint["valid"],
        "errorCount": lint["errorCount"],
        "warningCount": lint["warningCount"],
        "errors": lint["errors"],
        "warnings": lint["warnings"],
        "objectTypeCount": len(ont.object_types),
        "linkTypeCount": len(ont.link_types),
        "actionTypeCount": total_actions,
        "totalProperties": len(all_props),
        "schemaBloatRate": bloat_rate,
        "zombieProperties": zombie_props,
        "ownershipMountRate": ownership_mount_rate,
        "unformalizedCriteriaCount": unformalized_count,
        "structuredBindingCount": structured_binding_count,
        "readOnlyAnchorCount": len(ont.read_only_anchors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an executable ontology JSON file")
    parser.add_argument("ontology_json", type=Path, help="Path to ontology.json")
    args = parser.parse_args()
    ont = Ontology.model_validate(json.loads(args.ontology_json.read_text(encoding="utf-8")))
    print(json.dumps(evaluate_ontology_quality(ont), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
