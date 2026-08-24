import json

import requests

from rag_pipeline.config import AgentConfig
from rag_pipeline.indexing.retriever import Retriever

CLEAN_QUERY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "clean_query",
        "description": (
            "Provide a cleaned-up English version of the query for searching policy documents. "
            "Call this ONLY when the query has typos, grammar errors, or is not in English. "
            "If the query is already clear English, do not call this tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A clear English search query. Translate to English if the original "
                        "query was in another language, and fix any typos or grammar. Preserve "
                        "exact identifiers, policy IDs, and numbers unchanged."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}


class RetrievalAgent:
    """
    Cleans user queries using an LLM tool call before retrieval.

    The model decides whether cleanup is necessary. If the cleanup tool is
    called, the cleaned query is used for retrieval; otherwise, the original
    query is used unchanged.
    """

    def __init__(
        self,
        retriever: Retriever,
        config: AgentConfig,
        cleanup_system_prompt: str,
    ):
        """
        Initialize the retrieval agent.

        Args:
            retriever: Retriever used to search the document index.
            config: Configuration containing the model, endpoint URL,
                and temperature.
            cleanup_system_prompt: System prompt controlling the cleanup
                decision and tool usage.
        """
        self.config = config
        self.retriever = retriever
        self.cleanup_system_prompt = cleanup_system_prompt

    def _maybe_clean_query(self, user_query: str) -> tuple:
        """
        Determine whether a query requires cleanup and optionally clean it.

        The model is given access to the `clean_query` tool and decides
        whether to invoke it. If invoked, the cleaned query is returned;
        otherwise, the original query is returned unchanged.

        Args:
            user_query: Original user query.

        Returns:
            A tuple containing:
                search_query: Query to use for retrieval.
                needed_cleanup: Whether the model determined cleanup
                    was necessary.
                used_tool_call: Whether the cleanup tool was invoked.
        """
        resp = requests.post(
            self.config.url,
            json={
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": self.cleanup_system_prompt},
                    {"role": "user", "content": user_query},
                ],
                "tools": [CLEAN_QUERY_TOOL_SCHEMA],
                "stream": False,
                "options": {"temperature": self.config.temperature},
            },
        )
        resp.raise_for_status()
        message = resp.json().get("message", {})
        tool_calls = message.get("tool_calls") or []

        if tool_calls:
            args = tool_calls[0].get("function", {}).get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            cleaned = args.get("query") or user_query
            return cleaned, True, True

        # No tool call -> model judged the query fine as-is.
        return user_query, False, False

    def clean(self, user_query: str) -> dict:
        """
        Determine whether a user query requires cleanup.

        This method performs query cleanup only and does not retrieve
        documents.

        Args:
            user_query: Original user query.

        Returns:
            A dictionary containing the original query, search query,
            cleanup decision, and tool-call status.
        """
        search_query, needed_cleanup, used_tool_call = self._maybe_clean_query(user_query)
        return {
            "original_query": user_query,
            "search_query": search_query,
            "needed_cleanup": needed_cleanup,
            "used_tool_call": used_tool_call,
        }

    def run(self, user_query, top_k=3) -> dict:
        """
        Clean a user query and retrieve relevant document chunks.

        Args:
            user_query: Original user query.
            top_k: Maximum number of chunks to retrieve.

        Returns:
            A dictionary containing the query-cleanup result, retrieved
            chunks, and retrieval usage information.
        """
        result = self.clean(user_query)
        retrieved, usage = self.retriever.search(result["search_query"], top_k)
        result["retrieved_chunks"] = retrieved
        result["usage"] = usage
        return result
