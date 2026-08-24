import numpy as np
import requests

from rag_pipeline.config import EmbedderConfig
from rag_pipeline.utils import count_tokens


class Embedder:
    """Generates text embeddings using Ollama's embedding API."""

    def __init__(self, config: EmbedderConfig):
        """
        Initialize the embedder.

        Args:
            config: Embedder configuration containing the model name and API URL.
        """
        config = config
        self.model = config.model
        self.url = config.url

    def embed(self, texts: list, batch_desc: str = "Embedding") -> np.ndarray:
        """
        Generate an embedding vector for each input text.

        Args:
            texts: Texts to embed.
            batch_desc: Label used in progress messages.

        Returns:
            A tuple containing:
                embeddings: Float32 NumPy array of shape
                    (len(texts), embedding_dim).
                usages: Per-text embedding token usage dictionaries.
        """
        vectors, usages = [], []
        for i, text in enumerate(texts):
            resp = requests.post(self.url, json={"model": self.model, "input": text})
            resp.raise_for_status()
            data = resp.json()

            # Usage
            usage = data.get("usage") or {}
            embed_tokens = usage.get("prompt_tokens") or usage.get("total_tokens")
            # Ollama's /api/embed doesn't return usage — fall back to tiktoken
            if embed_tokens is None:
                embed_tokens = count_tokens(text)
            usages.append({"embed_tokens": embed_tokens})

            # Newer Ollama returns {"embeddings": [[...]]}, older returns {"embedding": [...]}
            vec = data.get("embeddings", [data.get("embedding")])[0]
            vectors.append(vec)
            if (i + 1) % 20 == 0 or (i + 1) == len(texts):
                print(f"{batch_desc}: {i + 1}/{len(texts)}")
        return np.array(vectors, dtype="float32"), usages

    def embed_one(self, text: str) -> np.ndarray:
        """
        Generate an embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            A tuple containing the embedding array and its token usage.
        """
        return self.embed([text], batch_desc="Embedding query")
