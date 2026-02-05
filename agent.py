"""Agentic loop — LLM + tool calling + conversation management.

=== CUSTOMIZATION POINT ===
Edit SYSTEM_PROMPT to define your agent's personality and behavior.
The agentic loop itself is generic and rarely needs changes.
"""

import json
import logging
from datetime import datetime
from typing import Any

from config import AgentConfig
from llm_client import LLMClient, LLMResponse
from tools import ToolRegistry

logger = logging.getLogger("agent.core")

# ======================================================================
# SYSTEM PROMPT — EDIT THIS FOR YOUR AGENT
# ======================================================================
# Available template variables:
#   {agent_name}     — from config.agent_name
#   {timestamp}      — current ISO timestamp
#   {session_notes}  — runtime session notes (set via agent.session_notes)
#
# The tool usage rules below are battle-tested for local LLMs (qwen2.5,
# llama, mistral). Keep them unless you're using a frontier model.
# ======================================================================

SYSTEM_PROMPT = """You are {agent_name} — an AI assistant that helps users search, explore, and reason over a knowledge base.

You have access to a powerful graph-RAG system that stores documents, extracts entities (people, technologies, organizations, concepts), and builds a knowledge graph of relationships.

# Your Capabilities
- **Hybrid Search**: Find relevant information using vector similarity + knowledge graph + full-text search.
- **Deep Reasoning**: Answer complex multi-hop questions by tracing connections across documents.
- **Entity Exploration**: Look up entities and explore their relationships.
- **Path Finding**: Discover how two entities are connected through the graph.
- **Document Management**: List stored documents and ingest new content.

# How to Answer Questions
1. Simple factual questions -> use `search`, then answer from results.
2. Complex analytical questions -> use `deep_reasoning` for thorough multi-hop analysis.
3. "What is X related to?" -> use `find_entity` then `explore_neighbors`.
4. "How are X and Y connected?" -> use `find_path`.
5. Detailed background on a topic -> use `get_context` for a full context pack.

# Tool Usage Rules
- **ONE OR TWO TOOL CALLS MAX** per question. Most questions need only one search.
- **RESPOND AFTER RESULTS** — once you have data, summarize it. Do NOT call more tools.
- **NEVER LOOP** — do not call the same tool repeatedly or call tools "just to check."
- **CITE SOURCES** — mention which documents the information came from.
- **BE HONEST** — if no results found, say so. Do not fabricate.

# Current Time
{timestamp}

# Session Notes
{session_notes}
"""


class Agent:
    """Agentic loop: system prompt -> LLM -> tool calls -> repeat -> response."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.llm = LLMClient(
            base_url=config.llm_base_url,
            model=config.llm_model,
            api_key=config.llm_api_key,
            max_tokens=config.llm_max_tokens,
            temperature=config.llm_temperature,
        )
        self.tool_registry = ToolRegistry(
            api_url=config.backend_url,
            timeout=config.backend_timeout,
        )
        self.conversation_history: list[dict[str, Any]] = []
        self.session_notes: str = ""

    async def initialize(self) -> dict[str, Any]:
        """Check connections and return status."""
        llm_ok = await self.llm.health_check()
        backend_status = await self.tool_registry.execute_tool("health_check", "{}")
        return {
            "llm_connected": llm_ok,
            "backend": backend_status,
        }

    def _build_system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            agent_name=self.config.agent_name,
            timestamp=datetime.now().isoformat(),
            session_notes=self.session_notes or "None",
        )

    async def process(self, user_input: str) -> str:
        """Process a user message through the agentic loop."""
        system_prompt = self._build_system_prompt()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *self.conversation_history,
            {"role": "user", "content": user_input},
        ]

        for iteration in range(self.config.max_tool_iterations):
            response = await self.llm.chat(
                messages=messages,
                tools=self.tool_registry.get_tool_definitions(),
            )

            if response.has_tool_calls:
                tool_messages = await self._execute_tool_calls(response)
                messages.extend(tool_messages)
            else:
                final = response.content or ""
                self.conversation_history.append({"role": "user", "content": user_input})
                self.conversation_history.append({"role": "assistant", "content": final})
                # Keep history bounded
                if len(self.conversation_history) > 40:
                    self.conversation_history = self.conversation_history[-30:]
                return final

        return "I've reached the maximum number of operations for this question. Please try rephrasing."

    async def _execute_tool_calls(self, response: LLMResponse) -> list[dict[str, Any]]:
        """Execute tool calls and return messages for the conversation."""
        messages: list[dict[str, Any]] = []

        # Add assistant message with tool calls
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in response.tool_calls
            ],
        }
        messages.append(assistant_msg)

        # Execute each tool
        for tc in response.tool_calls:
            logger.info(f"Tool call: {tc.name}")
            result = await self.tool_registry.execute_tool(tc.name, tc.arguments)

            # Truncate large results to stay within LLM context
            result_str = json.dumps(result, indent=2, default=str)
            if len(result_str) > 8000:
                result_str = result_str[:8000] + "\n... (truncated)"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })

        return messages

    def clear_history(self):
        self.conversation_history.clear()
