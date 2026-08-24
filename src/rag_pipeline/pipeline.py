import time

from rag_pipeline.enums import ChunkingStrategy
from rag_pipeline.generation.generator import Generator
from rag_pipeline.indexing.retriever import Retriever
from rag_pipeline.query.query_decomposer import QueryDecomposer
from rag_pipeline.query.query_rewriter import QueryRewriter
from rag_pipeline.query.search_agent import RetrievalAgent
from rag_pipeline.utils import calculate_cost


class RagQaPipeline:
    """
    High-level RAG pipeline that composes query cleanup, optional query
    decomposition, retrieval, and answer generation.

    Pipeline components are injected as dependencies so individual
    components can be swapped or disabled independently for experiments
    and A/B testing.

    Query cleanup is controlled by either `query_rewriter` or `agent`,
    which are mutually exclusive:

        - `query_rewriter`: Always rewrites the user's query before retrieval.
        - `agent`: Lets the model decide whether cleanup is needed. If the
          cleanup tool is not called, the original query is used unchanged.

    Retrieval is always performed. The query used for retrieval is the
    rewritten/cleaned query when cleanup is enabled, otherwise the original
    query.

    Optionally, `query_decomposer` can split a multi-part query into
    standalone sub-questions. Retrieval is then performed separately for
    each sub-question, and the resulting chunks are merged and deduplicated
    by `(source_file, chunk_id)` while preserving first-seen order.

    Args:
        retriever: Retriever responsible for document search.
        generator: Generator responsible for producing the final answer
            from the query and retrieved chunks.
        query_rewriter: Optional query rewriter that always rewrites the
            query before retrieval.
        agent: Optional retrieval agent that decides whether query cleanup
            is necessary. Mutually exclusive with `query_rewriter`.
        query_decomposer: Optional query decomposer used to split complex
            queries into standalone sub-questions.
    """

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        query_rewriter: QueryRewriter,
        agent: RetrievalAgent,
        query_decomposer: QueryDecomposer,
    ):
        """
        Initializes the RAG pipeline and its components.

        Args:
            retriever: Component used to retrieve relevant document chunks.
            generator: Component used to generate answers from retrieved chunks.
            query_rewriter: Optional component used to rewrite user queries.
            agent: Optional component used to decide whether query cleanup is needed.
            query_decomposer: Optional component used to split complex queries into sub-questions.
        """
        self.retriever = retriever
        self.generator = generator

        if query_rewriter is not None and agent is not None:
            raise ValueError(
                "Provide either query_rewriter or agent, not both — they are alternative "
                "ways to clean up the query before retrieval."
            )
        self.query_rewriter = query_rewriter
        self.agent = agent
        self.query_decomposer = query_decomposer

    def build_index(
        self,
        folder: str,
        index_path: str = "index.faiss",
        meta_path: str = "meta.json",
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE,
    ):
        """
        Builds the retriever index from documents in a folder and persists it
        to disk.

        Args:
            folder: Path to the folder containing `.txt` documents to index.
            index_path: Path where the FAISS index will be saved.
            meta_path: Path where chunk metadata will be saved as JSON.
            chunking_strategy: Strategy used to split documents into chunks.
                Supported values are `"ChunkingStrategy.FIXED_SIZE"` and `"ChunkingStrategy.SENTENCE"`.

        Returns:
            This pipeline instance, allowing method chaining.
        """
        self.retriever.build_from_folder(folder, chunking_strategy=chunking_strategy)
        self.retriever.save(index_path, meta_path)
        return self

    def load_index(self, index_path: str = "index.faiss", meta_path: str = "meta.json"):
        """
        Loads a previously built retriever index and its chunk metadata.

        Args:
            index_path: Path to the saved FAISS index.
            meta_path: Path to the saved chunk metadata JSON file.

        Returns:
            This pipeline instance, allowing method chaining.
        """
        self.retriever.load(index_path, meta_path)
        return self

    def _retrieve_decomposed(
        self,
        search_query: str,
        top_k: int,
    ) -> tuple[list, list[str], dict]:
        """
        Decompose a query into sub-questions, retrieve documents for each
        sub-question, and merge duplicate chunks.

        Args:
            search_query: Query to decompose into standalone sub-questions.
            top_k: Number of chunks to retrieve for each sub-question.

        Returns:
            A tuple containing:
                merged_chunks: Deduplicated retrieved chunks.
                sub_questions: Generated sub-questions.
                usage: Dictionary containing decomposition latency, retrieval
                    latency, and accumulated embedding token usage.
        """
        t0 = time.perf_counter()
        sub_questions = self.query_decomposer.decompose(search_query)
        decompose_latency = time.perf_counter() - t0

        t0 = time.perf_counter()

        merged = []
        seen = set()
        total_embed_tokens = 0

        for sub_question in sub_questions:
            chunks, usage = self.retriever.search(
                sub_question,
                top_k,
            )

            total_embed_tokens += self._embed_tokens_from(usage)

            for chunk in chunks:
                key = (
                    chunk["source_file"],
                    chunk["chunk_id"],
                )

                if key not in seen:
                    seen.add(key)
                    merged.append(chunk)

        retrieval_latency = time.perf_counter() - t0

        return (
            merged,
            sub_questions,
            {
                "decompose_latency_sec": decompose_latency,
                "retrieval_latency_sec": retrieval_latency,
                "embed_tokens": total_embed_tokens,
            },
        )

    def _embed_tokens_from(self, usage) -> int:
        """
        Extracts the embedding token count from a retrieval usage value.

        The usage value may be represented as a dictionary, a single-item
        list/tuple containing a dictionary, or `None`.

        Args:
            usage: Retrieval usage information.

        Returns:
            The number of embedding tokens, or 0 when unavailable.
        """
        if usage is None:
            return 0
        if isinstance(usage, list | tuple):
            usage = usage[0] if usage else {}
        if isinstance(usage, dict):
            return usage.get("embed_tokens") or 0
        return 0

    def answer(self, query: str, top_k: int = 3, do_generate: bool = True) -> dict:
        """
        Executes the RAG pipeline for a user query.

        The pipeline optionally performs query cleanup using either the
        configured query rewriter or retrieval agent. It may then decompose
        the resulting query into sub-questions before retrieving documents.
        Retrieval is always performed, while answer generation is optional.

        Args:
            query: The original user query.
            top_k: Number of chunks to retrieve for each query or sub-question.
            do_generate: Whether to generate an answer from the retrieved
                context. If False, only query processing and retrieval are run.

        Returns:
            A dictionary containing:
                query: The original user query.
                rewritten_query: The cleaned/rewritten query, or None if
                    unchanged.
                sub_questions: Decomposed sub-questions when decomposition
                    produces more than one question, otherwise None.
                used_tool_call: Whether the cleanup agent invoked its tool,
                    or None when no agent is configured.
                agent_cleanup_latency_sec: Time spent cleaning the query with the retrieval agent.
                decompose_latency_sec: Time spent decomposing the query.
                retrieval_latency_sec: Time spent retrieving documents and generating embeddings.
                needed_cleanup: Whether the cleanup agent determined that
                    cleanup was required, or None when no agent is configured.
                retrieved_chunks: Retrieved document chunks.
                rewrite_latency_sec: Time spent rewriting the query.
                embed_tokens: Number of embedding tokens used during retrieval.
                answer: Generated answer, or None when `do_generate=False`.
                generation_latency_sec: Time spent generating the answer, or
                    None when generation is disabled.
                total_latency_sec: Total pipeline latency.
                prompt_tokens: Generator prompt token usage when available.
                completion_tokens: Generator completion token usage when available.
                total_cost: Estimated total API cost in USD.
        """
        original_query = query
        used_tool_call, needed_cleanup = None, None  # only meaningful when self.agent is set
        sub_questions = None  # only meaningful when self.query_decomposer is set
        cleanup_latency, rewrite_latency, decompose_latency = 0.0, 0.0, 0.0
        embed_tokens = 0

        if self.agent is not None:
            t0 = time.perf_counter()
            if self.query_decomposer is not None:
                agent_result = self.agent.clean(query)
                cleanup_latency = time.perf_counter() - t0
                search_query = agent_result["search_query"]
                retrieved, sub_questions, usage = self._retrieve_decomposed(
                    search_query,
                    top_k,
                )
                embed_tokens = usage["embed_tokens"]
                decompose_latency = usage["decompose_latency_sec"]
                retrieval_latency = usage["retrieval_latency_sec"]
            else:
                t0 = time.perf_counter()
                agent_result = self.agent.clean(query)
                cleanup_latency = time.perf_counter() - t0

                search_query = agent_result["search_query"]

                t0 = time.perf_counter()
                retrieved, usage = self.retriever.search(
                    search_query,
                    top_k,
                )
                retrieval_latency = time.perf_counter() - t0
                embed_tokens = self._embed_tokens_from(usage)

            print("--- Agent Cleaned Query:", search_query)

            used_tool_call = agent_result["used_tool_call"]
            needed_cleanup = agent_result["needed_cleanup"]
        else:
            if self.query_rewriter is not None:
                t0 = time.perf_counter()
                search_query = self.query_rewriter.rewrite(query)
                print("--- Rewritten Query:", search_query)
                rewrite_latency = time.perf_counter() - t0
            else:
                search_query = query
                rewrite_latency = 0.0

            if self.query_decomposer is not None:
                retrieved, sub_questions, usage = self._retrieve_decomposed(
                    search_query,
                    top_k,
                )
                embed_tokens = usage["embed_tokens"]
                decompose_latency = usage["decompose_latency_sec"]
                retrieval_latency = usage["retrieval_latency_sec"]
            else:
                t0 = time.perf_counter()
                retrieved, usage = self.retriever.search(
                    search_query,
                    top_k,
                )
                retrieval_latency = time.perf_counter() - t0
                embed_tokens = self._embed_tokens_from(usage)

        result = {
            "query": original_query,
            "rewritten_query": search_query if search_query != original_query else None,
            "sub_questions": sub_questions if (sub_questions and len(sub_questions) > 1) else None,
            "used_tool_call": used_tool_call,
            "agent_cleanup_latency_sec": cleanup_latency,
            "needed_cleanup": needed_cleanup,
            "retrieved_chunks": retrieved,
            "rewrite_latency_sec": rewrite_latency,
            "decompose_latency_sec": decompose_latency,
            "retrieval_latency_sec": retrieval_latency,
            "embed_tokens": embed_tokens,
        }

        if do_generate:
            t0 = time.perf_counter()
            answer_text = self.generator.generate(search_query, retrieved)
            generation_latency = time.perf_counter() - t0
            usage = getattr(self.generator, "last_usage", {}) or {}
            result["answer"] = answer_text
            result["generation_latency_sec"] = generation_latency
            result["total_latency_sec"] = (
                rewrite_latency
                + decompose_latency
                + cleanup_latency
                + retrieval_latency
                + generation_latency
            )
            result["prompt_tokens"] = usage.get("prompt_tokens")
            result["completion_tokens"] = usage.get("completion_tokens")
            result["total_cost"] = calculate_cost(
                result["embed_tokens"], result["prompt_tokens"], result["completion_tokens"]
            )
        else:
            result["answer"] = None
            result["generation_latency_sec"] = None
            result["prompt_tokens"] = None
            result["completion_tokens"] = None
            result["total_latency_sec"] = (
                rewrite_latency + decompose_latency + cleanup_latency + retrieval_latency
            )
            result["total_cost"] = calculate_cost(
                result["embed_tokens"],
                0,
                0,
            )

        return result
