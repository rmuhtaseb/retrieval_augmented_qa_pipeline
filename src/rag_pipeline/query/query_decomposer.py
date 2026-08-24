import json
import re

import requests

from rag_pipeline.config import QueryDecomposerConfig


class QueryDecomposer:
    """Decomposes complex queries into standalone sub-questions using an LLM."""

    def __init__(self, config: QueryDecomposerConfig, system_prompt: str):
        """
        Initialize the query decomposer.

        Args:
            config: Configuration containing the model, endpoint URL,
                temperature, and maximum number of sub-questions.
            system_prompt: System prompt controlling query decomposition.
        """
        self.config = config
        self.system_prompt = system_prompt

    def decompose(self, query: str) -> list:
        """
        Decompose a query into standalone sub-questions.

        If decomposition fails, produces no valid sub-questions, or exceeds
        the configured maximum, the original query is returned unchanged.

        Args:
            query: Query to decompose.

        Returns:
            A list of standalone sub-question strings. Always contains at
            least the original query.
        """
        resp = requests.post(
            self.config.url,
            json={
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": query},
                ],
                "stream": False,
                "options": {"temperature": self.config.temperature},
            },
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "").strip()

        subquestions = self._parse(content)

        # Fallbacks: empty, unparseable, or over-split -> just use the original query.
        if not subquestions:
            return [query]
        if len(subquestions) > self.config.max_subquestions:
            return [query]
        return subquestions

    def _parse(self, content: str) -> list:
        """
        Parse a JSON array of sub-questions from model output.

        Attempts a direct JSON parse first, then falls back to extracting
        the first JSON array from the response.

        Args:
            content: Raw text returned by the model.

        Returns:
            A list of non-empty sub-question strings, or an empty list if
            the response cannot be parsed.
        """
        # Try direct JSON parse first.
        try:
            parsed = json.loads(content)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass

        # Fallback: try to extract the first [...] block (model may have added stray text).
        match = re.search(r"\[.*\]", content, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass

        return []
