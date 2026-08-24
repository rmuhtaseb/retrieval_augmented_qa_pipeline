import json

import cohere
import faiss
from rank_bm25 import BM25Okapi

from rag_pipeline.config import RetrieverConfig
from rag_pipeline.enums import ChunkingStrategy, SearchMode
from rag_pipeline.indexing.chunking import Chunker
from rag_pipeline.indexing.embedder import Embedder
from rag_pipeline.indexing.utils import tokenize


class Retriever:
    """Builds, persists, and searches a dense or hybrid document index."""

    def __init__(
        self,
        embedder: Embedder,
        config: RetrieverConfig,
        cohere_client: cohere.Client,
        rerank: bool = False,
    ):
        """
        Initialize the retriever.

        Args:
            embedder: Embedder used to generate dense query vectors.
            config: Retriever configuration containing search and reranking settings.
            cohere_client: Cohere client used for reranking.
            rerank: Whether to apply Cohere reranking after initial retrieval.

        Raises:
            ValueError: If the configured search mode is unsupported.
        """
        self.config = config
        if self.config.mode not in (SearchMode.DENSE, SearchMode.HYBRID):
            raise ValueError(
                f"mode must be 'SearchMode.DENSE' or 'SearchMode.HYBRID', got { self.config.mode!r}"
            )

        self.cohere_client = cohere_client
        self.embedder = embedder
        self.rerank = rerank
        self.index = None
        self.records = None
        self.bm25 = None

    def build_from_folder(self, folder: str, chunking_strategy: str = ChunkingStrategy.FIXED_SIZE):
        """
        Build an in-memory search index from documents in a folder.

        Documents are chunked, embedded, and added to a FAISS flat-L2 index.
        BM25 is initialized lazily when hybrid search is first used.

        Args:
            folder: Path to the folder containing `.txt` documents.
            chunking_strategy: Strategy used to split documents into chunks.

        Returns:
            This retriever instance with the index and chunk records loaded.

        Raises:
            ValueError: If no chunks are produced.
        """
        print(f"Reading and chunking files from {folder} (strategy={chunking_strategy})...")
        records = Chunker(chunking_strategy).chunk_folder(folder)
        print(f"Created {len(records)} chunks from files in {folder}")
        if not records:
            raise ValueError(
                "No chunks created — check that the folder has .txt files with content."
            )

        texts = [r["text"] for r in records]
        print(f"Embedding chunks via {self.embedder.model}...")
        embeddings, _ = self.embedder.embed(texts, batch_desc="Embedding chunks")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

        self.index = index
        self.records = records
        self.bm25 = None
        return self

    def save(self, index_path: str, meta_path: str):
        """
        Save the FAISS index and chunk metadata to disk.

        Args:
            index_path: Path where the FAISS index will be saved.
            meta_path: Path where chunk metadata will be saved as JSON.

        Raises:
            ValueError: If no index has been built or loaded.
        """
        if self.index is None or self.records is None:
            raise ValueError("Nothing to save — call build_from_folder() or load() first.")
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
        print(f"Saved FAISS index to {index_path}")
        print(f"Saved metadata for {len(self.records)} chunks to {meta_path}")

    def load(self, index_path: str, meta_path: str):
        """
        Load a previously saved FAISS index and chunk metadata.

        Args:
            index_path: Path to the saved FAISS index.
            meta_path: Path to the saved chunk metadata JSON.

        Returns:
            This retriever instance with the index and records loaded.
        """
        self.index = faiss.read_index(index_path)
        with open(meta_path, encoding="utf-8") as f:
            self.records = json.load(f)
        self.bm25 = None
        return self

    def _ensure_bm25(self):
        """
        Build the BM25 index on first use.

        Raises:
            ValueError: If no index or chunk records have been loaded.
        """
        if self.bm25 is not None:
            return
        if self.records is None:
            raise ValueError("Index not loaded — call load() or build_from_folder() first.")
        tokenized_corpus = [tokenize(r["text"]) for r in self.records]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 3) -> list:
        """
        Retrieve the most relevant chunks for a query.

        The configured search mode is used for initial retrieval. When
        reranking is enabled, a larger candidate set is retrieved first
        and then reranked using the Cohere Rerank API.

        Args:
            query: Search query text.
            top_k: Maximum number of chunks to return.

        Returns:
            A tuple containing:
                results: Retrieved chunk dictionaries.
                usage: Embedding usage information.

        Raises:
            ValueError: If no index has been built or loaded.
        """
        if self.index is None or self.records is None:
            raise ValueError("Index not loaded — call load() or build_from_folder() first.")

        fetch_k = max(self.config.rerank_candidate_k, top_k) if self.rerank else top_k
        fetch_k = min(fetch_k, len(self.records))

        if self.config.mode == SearchMode.HYBRID:
            candidates, usage = self._search_hybrid(query, fetch_k)
        else:
            candidates, usage = self._search_dense(query, fetch_k)

        if self.rerank:
            return self._rerank(query, candidates, top_k), usage
        return candidates, usage

    def _search_dense(self, query: str, k: int) -> list:
        """
        Retrieve chunks using FAISS dense vector similarity.

        Args:
            query: Search query text.
            k: Maximum number of results to retrieve.

        Returns:
            A tuple containing the retrieved chunks and embedding usage.
            Each result includes its L2 distance.
        """
        query_vec, usage = self.embedder.embed_one(query)
        distances, indices = self.index.search(query_vec, k)

        results = []
        for idx, dist in zip(indices[0], distances[0], strict=True):
            if idx == -1:
                continue
            r = self.records[idx]
            results.append({**r, "distance": float(dist)})
        return results, usage

    def _search_hybrid(self, query: str, k: int) -> list:
        """
        Retrieve chunks using dense and BM25 search combined with RRF.

        Args:
            query: Search query text.
            k: Maximum number of results to return.

        Returns:
            A tuple containing the retrieved chunks and embedding usage.
            Each result includes the RRF score and, when available, its
            dense and BM25 ranks.
        """
        self._ensure_bm25()
        n = len(self.records)
        candidate_k = min(n, max(k * self.config.candidate_multiplier, 10))

        query_vec, usage = self.embedder.embed_one(query)
        distances, indices = self.index.search(query_vec, candidate_k)
        dense_rank = {}
        for rank, idx in enumerate(indices[0], start=1):
            if idx != -1:
                dense_rank[int(idx)] = rank

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)[:candidate_k]
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        all_candidates = set(dense_rank) | set(bm25_rank)
        rrf_scores = {}
        for idx in all_candidates:
            score = 0.0
            if idx in dense_rank:
                score += 1.0 / (self.config.rrf_k + dense_rank[idx])
            if idx in bm25_rank:
                score += 1.0 / (self.config.rrf_k + bm25_rank[idx])
            rrf_scores[idx] = score

        top_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            r = self.records[idx]
            results.append(
                {
                    **r,
                    "rrf_score": rrf_scores[
                        idx
                    ],  # RRF score here, not L2 distance — see module docstring
                    "dense_rank": dense_rank.get(idx),
                    "bm25_rank": bm25_rank.get(idx),
                }
            )
        return results, usage

    def _rerank(self, query: str, candidates: list, top_k: int) -> list:
        """Reranks candidates using the Cohere Rerank API. Higher relevance_score = more relevant."""
        if not candidates:
            return []
        documents = [c["text"] for c in candidates]

        response = self.cohere_client.rerank(
            model=self.config.cohere_rerank_model,
            query=query,
            documents=documents,
            top_n=min(top_k, len(documents)),
        )

        results = []
        for item in response.results:
            c = candidates[item.index]
            results.append({**c, "rerank_score": float(item.relevance_score)})
        return results
