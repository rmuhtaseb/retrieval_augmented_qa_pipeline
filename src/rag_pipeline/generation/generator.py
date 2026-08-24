import requests

from rag_pipeline.config import GeneratorConfig


class Generator:
    """Generates answers from a user query and retrieved context."""

    def __init__(
        self,
        config: GeneratorConfig,
        system_prompt: str,
    ):
        """
        Initialize the answer generator.

        Args:
            config: Generator configuration containing the model, endpoint URL,
                and temperature.
            system_prompt: System prompt that controls how answers are generated.
        """
        self.config = config
        self.system_prompt = system_prompt

    def _build_context(self, retrieved_chunks: list) -> str:
        """
        Format retrieved document chunks into a single context string for the LLM.

        Each chunk includes its source file, chunk ID, and text.

        Args:
            retrieved_chunks: List of retrieved chunk dictionaries.

        Returns:
            A formatted context string containing all retrieved chunks.
        """
        return "\n\n---\n\n".join(
            f"[{r['source_file']} | chunk {r['chunk_id']}]\n{r['text']}" for r in retrieved_chunks
        )

    def generate(self, query: str, retrieved_chunks: list) -> str:
        """
        Generate an answer using the retrieved chunks as context.

        Args:
            query: The user's question.
            retrieved_chunks: Retrieved document chunks used as context
                for generating the answer.

        Returns:
            The generated answer text.
        """
        context = self._build_context(retrieved_chunks)
        user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

        resp = requests.post(
            self.config.url,
            json={
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": self.config.temperature},
            },
        )
        resp.raise_for_status()
        # return resp.json()["message"]["content"].strip()

        data = resp.json()
        answer = data["message"]["content"].strip()

        # OpenAI-compatible APIs (Core42 Compass) return usage; Ollama returns prompt_eval_count/eval_count.
        usage = data.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or data.get("prompt_eval_count")
        completion_tokens = usage.get("completion_tokens") or data.get("eval_count")

        self.last_usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}

        return answer
