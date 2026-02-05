"""Agent tool definitions and handlers.

=== CUSTOMIZATION POINT ===
This is where you define the tools your agent can use.
Each tool needs:
  1. A ToolDefinition with name, description, parameters (OpenAI function schema)
  2. An async handler method that executes the tool
  3. Registration in _register_tools()

The default tools wrap a cybertron-memory API. Replace or extend them
for your domain. The framework (llm_client, agent, ui) doesn't care
what the tools do — it just calls them and feeds results back to the LLM.
"""

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Awaitable

import httpx

logger = logging.getLogger("agent.tools")


class ToolCategory(Enum):
    """Tool risk categories for confirmation flow."""
    READ_ONLY = "read_only"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


@dataclass
class ToolDefinition:
    """Definition of a tool the LLM can call."""
    name: str
    description: str
    parameters: dict[str, Any]
    category: ToolCategory
    handler: Callable[..., Awaitable[Any]] | None = None


class ToolRegistry:
    """Registry of tools backed by a REST API.

    To customize for your domain:
      1. Change __init__ to accept your backend client(s)
      2. Replace the tools in _register_tools()
      3. Add handler methods that call your API
    """

    def __init__(self, api_url: str, timeout: int = 120):
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout
        self.client = httpx.AsyncClient(base_url=self.api_url, timeout=timeout)
        self.tools: dict[str, ToolDefinition] = {}
        self._register_tools()

    # ------------------------------------------------------------------
    # Tool Registration — EDIT THIS SECTION
    # ------------------------------------------------------------------

    def _register_tools(self) -> None:
        """Register all available tools.

        Default: cybertron-memory knowledge base tools.
        Replace with your domain tools.
        """

        # === Search & Query ===

        self.tools["search"] = ToolDefinition(
            name="search",
            description=(
                "Search the knowledge base using hybrid retrieval (vector + graph + "
                "full-text). Primary search tool for any question about stored content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default 10)",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._search,
        )

        self.tools["deep_reasoning"] = ToolDefinition(
            name="deep_reasoning",
            description=(
                "Deep multi-hop reasoning over the knowledge graph. For complex "
                "questions requiring connections across multiple documents. Takes "
                "30-60s but provides thorough analysis with citations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Complex question to reason about",
                    },
                    "entity_hints": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional entity names to anchor the search",
                    },
                    "budget_tokens": {
                        "type": "integer",
                        "description": "Token budget for context (default 4000)",
                        "default": 4000,
                    },
                },
                "required": ["query"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._deep_reasoning,
        )

        # === Entity & Graph ===

        self.tools["find_entity"] = ToolDefinition(
            name="find_entity",
            description=(
                "Find entities (people, orgs, technologies, concepts) in the "
                "knowledge graph by name."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Entity name or partial name",
                    },
                    "node_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter by type (Person, Technology, etc.)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results (default 10)",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._find_entity,
        )

        self.tools["explore_neighbors"] = ToolDefinition(
            name="explore_neighbors",
            description=(
                "Explore relationships around an entity. Returns neighbors "
                "and how they connect."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "entity_name": {
                        "type": "string",
                        "description": "Entity to explore",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Hops to traverse (1-5, default 1)",
                        "default": 1,
                    },
                    "direction": {
                        "type": "string",
                        "description": "Relationship direction: in, out, both",
                        "default": "both",
                    },
                },
                "required": ["entity_name"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._explore_neighbors,
        )

        self.tools["find_path"] = ToolDefinition(
            name="find_path",
            description=(
                "Find shortest path between two entities in the knowledge graph."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Source entity"},
                    "target": {"type": "string", "description": "Target entity"},
                    "max_hops": {
                        "type": "integer",
                        "description": "Max path length (default 5)",
                        "default": 5,
                    },
                },
                "required": ["source", "target"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._find_path,
        )

        self.tools["get_context"] = ToolDefinition(
            name="get_context",
            description=(
                "Get a budget-aware context pack for an entity — the most "
                "relevant document chunks within a token limit."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "entity_name": {
                        "type": "string",
                        "description": "Entity to get context for",
                    },
                    "budget_tokens": {
                        "type": "integer",
                        "description": "Max tokens of context (default 2000)",
                        "default": 2000,
                    },
                },
                "required": ["entity_name"],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._get_context,
        )

        # === Document Management ===

        self.tools["list_documents"] = ToolDefinition(
            name="list_documents",
            description="List documents ingested into the knowledge base.",
            parameters={
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "default": 1},
                    "page_size": {"type": "integer", "default": 20},
                },
                "required": [],
            },
            category=ToolCategory.READ_ONLY,
            handler=self._list_documents,
        )

        self.tools["ingest_text"] = ToolDefinition(
            name="ingest_text",
            description=(
                "Ingest text into the knowledge base. Content gets chunked, "
                "embedded, and entities extracted into the graph."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Text to ingest"},
                    "name": {"type": "string", "description": "Document name"},
                    "source": {
                        "type": "string",
                        "description": "Source identifier",
                        "default": "manual",
                    },
                },
                "required": ["content", "name"],
            },
            category=ToolCategory.WRITE,
            handler=self._ingest_text,
        )

        # === System ===

        self.tools["health_check"] = ToolDefinition(
            name="health_check",
            description="Check health of the backend system.",
            parameters={"type": "object", "properties": {}, "required": []},
            category=ToolCategory.READ_ONLY,
            handler=self._health_check,
        )

    # ------------------------------------------------------------------
    # Tool Handlers — EDIT THIS SECTION
    # ------------------------------------------------------------------

    async def _search(self, query: str, top_k: int = 10) -> dict[str, Any]:
        r = await self.client.post("/api/v1/query", json={"query": query, "top_k": top_k})
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        trimmed = []
        for item in results[:top_k]:
            trimmed.append({
                "content": item.get("content", "")[:1500],
                "score": item.get("score"),
                "document": item.get("document_name") or item.get("metadata", {}).get("document_name"),
                "entities": item.get("entities", [])[:10],
            })
        return {
            "query": query,
            "total_results": data.get("total_results", len(results)),
            "results": trimmed,
            "entities_found": data.get("entities_found", []),
        }

    async def _deep_reasoning(
        self, query: str, entity_hints: list[str] | None = None, budget_tokens: int = 4000
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "budget_tokens": budget_tokens}
        if entity_hints:
            payload["entity_hints"] = entity_hints
        r = await self.client.post("/api/v1/reasoning/deep-query", json=payload)
        r.raise_for_status()
        data = r.json()
        return {
            "answer": data.get("answer", ""),
            "entities_used": data.get("entities_used", []),
            "iterations": data.get("iterations"),
        }

    async def _find_entity(
        self, query: str, node_types: list[str] | None = None, limit: int = 10
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "limit": limit}
        if node_types:
            payload["node_types"] = node_types
        r = await self.client.post("/api/v1/graph/find-node", json=payload)
        r.raise_for_status()
        return r.json()

    async def _explore_neighbors(
        self, entity_name: str, depth: int = 1, direction: str = "both"
    ) -> dict[str, Any]:
        r = await self.client.get(
            f"/api/v1/graph/neighbors/{entity_name}",
            params={"depth": depth, "direction": direction},
        )
        r.raise_for_status()
        return r.json()

    async def _find_path(
        self, source: str, target: str, max_hops: int = 5
    ) -> dict[str, Any]:
        r = await self.client.get(
            "/api/v1/graph/path",
            params={"source": source, "target": target, "max_hops": max_hops},
        )
        r.raise_for_status()
        return r.json()

    async def _get_context(
        self, entity_name: str, budget_tokens: int = 2000
    ) -> dict[str, Any]:
        r = await self.client.post(
            "/api/v1/graph/expand-context",
            json={"entity_name": entity_name, "budget_tokens": budget_tokens},
        )
        r.raise_for_status()
        return r.json()

    async def _list_documents(self, page: int = 1, page_size: int = 20) -> dict[str, Any]:
        r = await self.client.get(
            "/api/v1/documents", params={"page": page, "page_size": page_size}
        )
        r.raise_for_status()
        return r.json()

    async def _ingest_text(
        self, content: str, name: str, source: str = "manual"
    ) -> dict[str, Any]:
        r = await self.client.post(
            "/api/v1/ingest",
            data={"content": content, "source": source, "name": name},
        )
        r.raise_for_status()
        return r.json()

    async def _health_check(self) -> dict[str, Any]:
        try:
            r = await self.client.get("/health")
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ------------------------------------------------------------------
    # Framework API — DO NOT MODIFY
    # ------------------------------------------------------------------

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Get tool definitions in OpenAI function calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]

    def get_tool(self, name: str) -> ToolDefinition | None:
        return self.tools.get(name)

    async def execute_tool(self, name: str, arguments: str) -> dict[str, Any]:
        """Execute a tool by name with JSON arguments."""
        tool = self.get_tool(name)
        if not tool:
            return {"error": f"Unknown tool: {name}"}
        if not tool.handler:
            return {"error": f"Tool {name} has no handler"}

        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError as e:
            return {"error": f"Invalid JSON arguments: {e}"}

        try:
            logger.info(f"Executing tool: {name}")
            result = await tool.handler(**args)
            return result
        except httpx.HTTPStatusError as e:
            return {"error": f"API error {e.response.status_code}: {e.response.text[:500]}"}
        except Exception as e:
            return {"error": str(e)}

    async def close(self):
        await self.client.aclose()
