import requests

from rag_pipeline.config import QueryRewriterConfig


class QueryRewriter:
    """Rewrites user queries to correct typos and grammar using an LLM."""

    def __init__(
        self,
        config: QueryRewriterConfig,
        system_prompt: str,
    ):
        """
        Initialize the query rewriter.

        Args:
            config: Configuration containing the model, endpoint URL,
                temperature, and maximum rewrite length ratio.
            system_prompt: System prompt controlling query rewriting.
        """
        self.config = config
        self.system_prompt = system_prompt

    def rewrite(self, query: str) -> str:
        """
        Rewrite a query to correct typos and grammar.

        If the model returns an empty response or a rewrite that exceeds
        the configured length ratio, the original query is returned.

        Args:
            query: Query to rewrite.

        Returns:
            The rewritten query, or the original query when the rewrite
            is considered unreliable.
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
        rewritten = resp.json()["message"]["content"].strip()

        if not rewritten:
            return query
        if len(rewritten) > len(query) * self.config.max_length_ratio:
            # Safety net: a correctly-scoped typo fix shouldn't balloon in length — this usually
            # means the model added an explanation or rephrased instead of just correcting.
            return query
        return rewritten
