"""Official FastMCP Server exposing OntologyBuilder's fine-grained tools over stdio."""
from __future__ import annotations

import argparse
from typing import Any, Literal

from ontology_builder.memory.store import ProjectMemoryStore
from ontology_builder.retrieval.hybrid import HybridSegmentRetriever
from ontology_builder.retrieval.ingest import split_sop_segments
from ontology_builder.tools.registry import OntologyToolSuite


def create_builder_mcp_server(suite: OntologyToolSuite, *, name: str = "ontology-builder-mcp"):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP(name)

    @mcp.tool()
    def ingest_sop_text(text: str, source_name: str = "sop.md") -> dict[str, Any]:
        """Ingest raw SOP text into numbered segments and rebuild the workspace retriever."""
        segs = split_sop_segments(text, source_name=source_name, start_index=len(suite.ws.segments) + 1)
        suite.ws.segments.extend(segs)
        if source_name not in suite.ws.uploaded_files:
            suite.ws.uploaded_files.append(source_name)
        suite.store.save_project(suite.ws)
        suite.retriever = HybridSegmentRetriever(suite.ws.segments)
        return {"ok": True, "addedSegments": len(segs), "totalSegments": len(suite.ws.segments)}

    @mcp.tool()
    def search_sop_segments(query: str, top_k: int = 6) -> dict[str, Any]:
        """Hybrid BM25 + Embedding RRF search over uploaded SOP segments."""
        return suite.search_sop_segments(query, top_k=top_k)

    @mcp.tool()
    def get_tool_signatures() -> dict[str, Any]:
        """Return AST-parsed .py or uploaded .json tool signatures."""
        return suite.get_tool_signatures()

    @mcp.tool()
    def set_tool_kind(tool_name: str, kind: Literal["write", "read", "unknown"]) -> dict[str, Any]:
        """Override a parsed tool signature's kind ('write' | 'read' | 'unknown') with kindSource='user'."""
        return suite.set_tool_kind(tool_name, kind)

    @mcp.tool()
    def plan_actions_from_verbs(refresh: bool = False) -> dict[str, Any]:
        """Generate deterministic verb-plan skeleton from write tools (preconditions require manual update via update_verb_plan_item)."""
        return suite.plan_actions_from_verbs(refresh=refresh)

    @mcp.tool()
    def induce_schema_from_verbs(refresh: bool = False) -> dict[str, Any]:
        """Schema induction requires an async LLM runtime; returns guidance to use manual upsert_* tools in MCP mode."""
        return suite.induce_schema_from_verbs(refresh=refresh)

    @mcp.tool()
    def get_verb_plan_item(action_api_name: str) -> dict[str, Any]:
        """Inspect a single item in the verb action plan by kebab-case action_api_name."""
        return suite.get_verb_plan_item(action_api_name)

    @mcp.tool()
    def update_verb_plan_item(
        action_api_name: str,
        formal_preconditions: list[dict[str, Any]] | None = None,
        unformalized_preconditions: list[dict[str, Any]] | None = None,
        state_effects: list[dict[str, Any]] | None = None,
        evidence_ids: list[str] | None = None,
        status: Literal["pending", "done", "failed", "orphaned", "needs_review", "skipped"] | None = None,
    ) -> dict[str, Any]:
        """Manually update a single verb-plan item with validated SOP evidence IDs."""
        return suite.update_verb_plan_item(
            action_api_name=action_api_name,
            formal_preconditions=formal_preconditions,
            unformalized_preconditions=unformalized_preconditions,
            state_effects=state_effects,
            evidence_ids=evidence_ids,
            status=status,
        )

    @mcp.tool()
    def get_current_ontology(compact: bool = True) -> dict[str, Any]:
        """Return compact catalog summary or full executable ontology JSON."""
        return suite.get_current_ontology(compact=compact)

    @mcp.tool()
    def set_ontology_metadata(api_name: str, display_name: str, description: str = "") -> dict[str, Any]:
        """Set ontology api_name (kebab-case), display_name, and description."""
        return suite.set_ontology_metadata(api_name, display_name, description)

    @mcp.tool()
    def upsert_object_type(
        api_name: str,
        display_name: str,
        primary_key: str,
        properties: dict[str, dict[str, Any]],
        description: str = "",
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create or update an ObjectType in the current ontology."""
        return suite.upsert_object_type(api_name, display_name, primary_key, properties, description, evidence_ids)

    @mcp.tool()
    def upsert_link_type(
        api_name: str,
        display_name: str,
        source_object_type: str,
        target_object_type: str,
        cardinality: str = "ONE_TO_MANY",
        forward_name: str = "items",
        reverse_name: str = "owner",
        foreign_key_property: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create or update a LinkType in the current ontology."""
        return suite.upsert_link_type(
            api_name, display_name, source_object_type, target_object_type,
            cardinality, forward_name, reverse_name, foreign_key_property, evidence_ids,
        )

    @mcp.tool()
    def upsert_action_type(
        api_name: str,
        display_name: str,
        parameters: dict[str, dict[str, Any]],
        submission_criteria: list[dict[str, Any]],
        tool_binding: dict[str, Any] | None = None,
        description: str = "",
        evidence_ids: list[str] | None = None,
        unformalized_criteria: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create or update an ActionType with zero-eval SubmissionCriteria and optional unformalized_criteria."""
        return suite.upsert_action_type(
            api_name, display_name, parameters, submission_criteria, tool_binding, description, evidence_ids, unformalized_criteria,
        )

    @mcp.tool()
    def delete_object_type(api_name: str) -> dict[str, Any]:
        """Delete an ObjectType by api_name."""
        return suite.delete_object_type(api_name)

    @mcp.tool()
    def delete_link_type(api_name: str) -> dict[str, Any]:
        """Delete a LinkType by api_name."""
        return suite.delete_link_type(api_name)

    @mcp.tool()
    def delete_action_type(api_name: str) -> dict[str, Any]:
        """Delete an ActionType by api_name."""
        return suite.delete_action_type(api_name)

    @mcp.tool()
    def upsert_read_only_anchor(
        tool_name: str,
        object_type: str,
        lookup_properties: list[str] | None = None,
        returned_properties: list[str] | None = None,
        evidence_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create or update a ReadOnlyAnchorDef mapping a read/unknown tool to an ObjectType and its lookup/returned properties."""
        return suite.upsert_read_only_anchor(
            tool_name=tool_name,
            object_type=object_type,
            lookup_properties=lookup_properties,
            returned_properties=returned_properties,
            evidence_ids=evidence_ids,
        )

    @mcp.tool()
    def delete_read_only_anchor(tool_name: str, object_type: str) -> dict[str, Any]:
        """Delete a ReadOnlyAnchorDef by (tool_name, object_type)."""
        return suite.delete_read_only_anchor(tool_name=tool_name, object_type=object_type)

    @mcp.tool()
    def run_ontology_lint() -> dict[str, Any]:
        """Run deterministic IR path validator & Entity-Authoritative Binding Lint."""
        return suite.run_ontology_lint()

    @mcp.tool()
    def calibrate_ownership(principal_object_type: str, require_write_confirmation: bool = True) -> dict[str, Any]:
        """Run zero-LLM Ownership Graph & inject cross-entity isolation rules."""
        return suite.calibrate_ownership(principal_object_type, require_write_confirmation)

    @mcp.tool()
    def test_in_sandbox(
        seed_objects: dict[str, list[dict[str, Any]]],
        action_api_name: str,
        parameters: dict[str, Any],
        session: dict[str, Any],
    ) -> dict[str, Any]:
        """Load current ontology and seed objects into an in-memory SQLite sandbox to test an action call."""
        return suite.test_in_sandbox(seed_objects, action_api_name, parameters, session)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OntologyBuilder FastMCP Server (stdio)")
    parser.add_argument("--db", default=":memory:", help="SQLite workspace DB path")
    args = parser.parse_args()
    store = ProjectMemoryStore(db_path=args.db)
    ws = store.create_project("MCP Workspace")
    suite = OntologyToolSuite(ws, store, HybridSegmentRetriever(ws.segments))
    mcp = create_builder_mcp_server(suite)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
