"""
CLI entrypoint for the RAG pipeline.

Supports:
    - Index building
    - Retrieval and answer generation
    - Retrieval-only queries
    - Query rewriting
    - Agentic query cleanup
    - Query decomposition
    - RAG evaluation

Retrieval mode, reranking, query rewriting, agentic cleanup, and query
decomposition are search-time options and can be changed without rebuilding
the index. Query rewriting and agentic cleanup are mutually exclusive.

Examples:
    python main.py build --folder /path/to/txt_files --index_dir myindex
    python main.py query --question "your question" --mode hybrid
    python main.py retrieve --question "your question" --agent
    python main.py answer --qa_pairs qa_pairs.json --agent
    python main.py evaluate --answers answers.json --eval_mode ragas
"""

import argparse
import json
import os
import time
from dataclasses import replace

import cohere

from rag_pipeline.config import Config
from rag_pipeline.enums import EvaluationMode
from rag_pipeline.evaluation.evaluator import Evaluator
from rag_pipeline.generation.generator import Generator
from rag_pipeline.indexing.embedder import Embedder
from rag_pipeline.indexing.retriever import Retriever
from rag_pipeline.pipeline import RagQaPipeline
from rag_pipeline.prompt_store import PromptStore
from rag_pipeline.query.query_decomposer import QueryDecomposer
from rag_pipeline.query.query_rewriter import QueryRewriter
from rag_pipeline.query.search_agent import RetrievalAgent

TOP_K = 3
INDEX_FILENAME = "index.faiss"
META_FILENAME = "meta.json"
DEFAULT_INDEX_DIR = "index"

GENERATOR_SYSTEM_PROMPT = "generator_system"
QUERY_REWRITER_SYSTEM_PROMPT = "query_rewriter_system"
AGENT_CLEANUP_SYSTEM_PROMPT = "agent_cleanup_system"
QUERY_DECOMPOSER_SYSTEM_PROMPT = "query_decomposer_system"
JUDGE_GROUNDEDNESS_SYSTEM = "judge_groundedness_system"
JUDGE_CORRECTNESS_SYSTEM_PROMPT = "judge_correctness_system"


def index_paths(index_dir: str) -> tuple:
    """
    Returns the index and metadata file paths for a given directory.

    Args:
        index_dir: Directory containing the saved index files.

    Returns:
        A tuple containing the FAISS index path and metadata JSON path.
    """
    return os.path.join(index_dir, INDEX_FILENAME), os.path.join(index_dir, META_FILENAME)


def print_retrieved(
    query: str,
    top_k: int,
    mode: str,
    rerank: bool,
    retrieved: list,
    rewritten_query: str = None,
    used_tool_call: bool = None,
    sub_questions: list = None,
):
    """
    Prints retrieved chunks and query-processing information.

    Args:
        query: The original user query.
        top_k: Number of retrieved chunks to display.
        mode: Retrieval strategy used, such as "dense" or "hybrid".
        rerank: Whether the results were reranked.
        retrieved: Retrieved chunks to display.
        rewritten_query: Rewritten query, if one was produced.
        used_tool_call: Whether the agent used the cleanup tool.
        sub_questions: Decomposed sub-questions, if applicable.
    """
    if rewritten_query is not None and rewritten_query != query:
        via = " (via agent tool call)" if used_tool_call else ""
        print(f"Query rewritten{via}: {query!r} -> {rewritten_query!r}")
    if sub_questions:
        print(f"Decomposed into {len(sub_questions)} sub-questions:")
        for i, sq in enumerate(sub_questions, 1):
            print(f"  {i}. {sq}")
    label = f"mode={mode}" + (", reranked" if rerank else "")
    print(f"\nTop {top_k} retrieved chunks for: {query!r} ({label})\n")
    for rank, r in enumerate(retrieved, start=1):
        if rerank:
            print(f"--- Rank {rank} (rerank_score={r['rerank_score']:.4f}) ---")
        elif mode == "hybrid":
            print(
                f"--- Rank {rank} (RRF score={r['rrf_score']:.4f}, "
                f"dense_rank={r.get('dense_rank')}, bm25_rank={r.get('bm25_rank')}) ---"
            )
        else:
            print(f"--- Rank {rank} (distance={r['distance']:.4f}) ---")
        print(f"Source: {r['source_file']} | chunk {r['chunk_id']} | header: {r['header']}")
        print(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))
        print()


def build_pipeline(
    mode: str = None,
    rerank: bool = False,
    cohere_api_key: str = None,
    rerank_candidate_k: int = None,
    rewrite_query: bool = False,
    use_agent: bool = False,
    decompose: bool = False,
    config: Config = None,
) -> RagQaPipeline:
    """
    Constructs and configures the RAG pipeline.

    CLI arguments take precedence over values from the configuration
    file. Query rewriting and agentic cleanup are mutually exclusive.

    Args:
        mode: Retrieval strategy override.
        rerank: Whether to enable Cohere reranking.
        cohere_api_key: Cohere API key used for reranking.
        rerank_candidate_k: Number of candidates retrieved before reranking.
        rewrite_query: Whether to enable query rewriting.
        use_agent: Whether to enable agentic query cleanup.
        decompose: Whether to enable query decomposition.
        config: Optional configuration object. Defaults to the project config.

    Returns:
        A configured RagQaPipeline instance.
    """
    cfg = config or Config()
    prompts = PromptStore()

    embedder = Embedder(config=cfg.component_config("embedder"))

    ret_config = cfg.component_config("retriever")
    if mode is not None:
        ret_config = replace(ret_config, mode=mode)
    if rerank_candidate_k is not None:
        ret_config = replace(ret_config, rerank_candidate_k=rerank_candidate_k)
    if cohere_api_key is not None:
        ret_config = replace(ret_config, cohere_api_key=cohere_api_key)
    retriever = Retriever(
        embedder,
        config=ret_config,
        cohere_client=cohere.Client(ret_config.cohere_api_key),
        rerank=rerank,
    )

    generator = Generator(
        config=cfg.component_config("generator"), system_prompt=prompts.get(GENERATOR_SYSTEM_PROMPT)
    )

    query_rewriter = (
        QueryRewriter(
            config=cfg.component_config("query_rewriter"),
            system_prompt=prompts.get(QUERY_REWRITER_SYSTEM_PROMPT),
        )
        if rewrite_query
        else None
    )
    agent = (
        RetrievalAgent(
            retriever,
            config=cfg.component_config("agent"),
            cleanup_system_prompt=prompts.get(AGENT_CLEANUP_SYSTEM_PROMPT),
        )
        if use_agent
        else None
    )
    query_decomposer = (
        QueryDecomposer(
            config=cfg.component_config("query_decomposer"),
            system_prompt=prompts.get(QUERY_DECOMPOSER_SYSTEM_PROMPT),
        )
        if decompose
        else None
    )

    return RagQaPipeline(
        retriever=retriever,
        generator=generator,
        query_rewriter=query_rewriter,
        agent=agent,
        query_decomposer=query_decomposer,
    )


def cmd_build(args):
    """
    Builds and saves the document index using the configured chunking strategy.

    The resulting index can be reused with different retrieval, reranking,
    query rewriting, agent, and decomposition settings.
    """
    os.makedirs(args.index_dir, exist_ok=True)
    index_path, meta_path = index_paths(args.index_dir)
    pipeline = build_pipeline()
    pipeline.build_index(
        args.folder, index_path, meta_path, chunking_strategy=args.chunking_strategy
    )
    print(f"\n--- Index written to {args.index_dir}/ ({INDEX_FILENAME}, {META_FILENAME})")


def _load_or_exit(pipeline, index_dir: str):
    """
    Loads a saved index into the pipeline or exits with an error if it
    does not exist.

    Args:
        pipeline: RAG pipeline whose retriever should load the index.
        index_dir: Directory containing the saved index and metadata.
    """
    index_path, meta_path = index_paths(index_dir)
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise SystemExit(
            f"No index found in {index_dir!r} (expected {INDEX_FILENAME} and {META_FILENAME}). "
            f"Run 'build --index_dir {index_dir}' first."
        )
    pipeline.load_index(index_path, meta_path)


def cmd_query(args):
    """
    Runs a single query through the RAG pipeline and prints the retrieved
    chunks, generated answer, usage statistics, and latency.
    """
    pipeline = build_pipeline(
        args.mode,
        args.rerank,
        args.cohere_api_key,
        args.rerank_candidate_k,
        args.rewrite_query,
        args.agent,
        args.decompose,
    )
    _load_or_exit(pipeline, args.index_dir)
    result = pipeline.answer(args.question, top_k=args.top_k, do_generate=True)
    print_retrieved(
        args.question,
        args.top_k,
        pipeline.retriever.config.mode,
        args.rerank,
        result["retrieved_chunks"],
        result["rewritten_query"],
        result["used_tool_call"],
        result["sub_questions"],
    )
    print("=== Answer ===")
    print(result["answer"])
    print("\n=== Usage ===")
    print(f"embed_tokens: {result.get('embed_tokens')}")
    print(f"prompt_tokens: {result.get('prompt_tokens')}")
    print(f"completion_tokens: {result.get('completion_tokens')}")
    print(f"retrieval_latency_sec: {result.get('retrieval_latency_sec')}")
    print(f"rewrite_latency_sec: {result.get('rewrite_latency_sec')}")
    print(f"agent_cleanup_latency_sec: {result.get('agent_cleanup_latency_sec')}")
    print(f"decompose_latency_sec: {result.get('decompose_latency_sec')}")
    print(f"generation_latency_sec: {result.get('generation_latency_sec')}")
    print(f"total_latency_sec: {result.get('total_latency_sec')}")
    print(f"total_cost: {result.get('total_cost')}")
    print("=============\n")


def cmd_retrieve(args):
    """
    Runs a query through the retrieval stage only and prints the retrieved
    chunks and retrieval statistics without generating an answer.
    """
    pipeline = build_pipeline(
        args.mode,
        args.rerank,
        args.cohere_api_key,
        args.rerank_candidate_k,
        args.rewrite_query,
        args.agent,
        args.decompose,
    )
    _load_or_exit(pipeline, args.index_dir)
    result = pipeline.answer(args.question, top_k=args.top_k, do_generate=False)
    print_retrieved(
        args.question,
        args.top_k,
        pipeline.retriever.config.mode,
        args.rerank,
        result["retrieved_chunks"],
        result["rewritten_query"],
        result["used_tool_call"],
        result["sub_questions"],
    )

    print("\n=== Usage ===")
    print(f"embed_tokens: {result.get('embed_tokens')}")
    print(f"prompt_tokens: {result.get('prompt_tokens')}")
    print(f"completion_tokens: {result.get('completion_tokens')}")
    print(f"retrieval_latency_sec: {result.get('retrieval_latency_sec')}")
    print(f"rewrite_latency_sec: {result.get('rewrite_latency_sec')}")
    print(f"agent_cleanup_latency_sec: {result.get('agent_cleanup_latency_sec')}")
    print(f"decompose_latency_sec: {result.get('decompose_latency_sec')}")
    print(f"generation_latency_sec: {result.get('generation_latency_sec')}")
    print(f"total_latency_sec: {result.get('total_latency_sec')}")
    print(f"total_cost: {result.get('total_cost')}")
    print("=============\n")


def cmd_answer(args):
    """
    Runs a QA dataset through the RAG pipeline and saves the generated answers,
    retrieved chunks, token usage, and latency information to a JSON file.

    The resulting file is consumed by the separate `evaluate` command.
    """
    pipeline = build_pipeline(
        args.mode,
        args.rerank,
        args.cohere_api_key,
        args.rerank_candidate_k,
        args.rewrite_query,
        args.agent,
        args.decompose,
    )
    _load_or_exit(pipeline, args.index_dir)

    with open(args.qa_pairs, encoding="utf-8") as f:
        qa_pairs = json.load(f)

    answers = []
    for i, qa in enumerate(qa_pairs, start=1):
        print(f"[{i}/{len(qa_pairs)}] {qa['question']}")
        result = pipeline.answer(qa["question"], top_k=args.top_k, do_generate=True)
        answers.append(
            {
                "question": qa["question"],
                "answer": qa["answer"],
                "expected_chunks": qa.get("expected_chunks"),
                "source_file": qa.get("source_file"),
                "chunk_id": qa.get("chunk_id"),
                "generated_answer": result["answer"],
                "embed_tokens": result.get("embed_tokens"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "retrieved": [
                    {
                        "source_file": r["source_file"],
                        "chunk_id": r["chunk_id"],
                        "text": r["text"],
                    }
                    for r in result["retrieved_chunks"]
                ],
                "rewrite_latency_sec": result.get("rewrite_latency_sec", 0.0),
                "retrieval_latency_sec": result.get("retrieval_latency_sec", 0.0),
                "generation_latency_sec": result.get("generation_latency_sec", 0.0),
                "agent_cleanup_latency_sec": result.get("agent_cleanup_latency_sec", 0.0),
                "decompose_latency_sec": result.get("decompose_latency_sec", 0.0),
                "total_latency_sec": result.get("total_latency_sec", 0.0),
                "total_cost": result.get("total_cost", 0.0),
            }
        )
        print("=== Answer ===")
        print(result["answer"])
        print("\n=== Usage ===")
        print(f"embed_tokens: {result.get('embed_tokens')}")
        print(f"prompt_tokens: {result.get('prompt_tokens')}")
        print(f"completion_tokens: {result.get('completion_tokens')}")
        print(f"retrieval_latency_sec: {result.get('retrieval_latency_sec')}")
        print(f"rewrite_latency_sec: {result.get('rewrite_latency_sec')}")
        print(f"agent_cleanup_latency_sec: {result.get('agent_cleanup_latency_sec')}")
        print(f"decompose_latency_sec: {result.get('decompose_latency_sec')}")
        print(f"generation_latency_sec: {result.get('generation_latency_sec')}")
        print(f"total_latency_sec: {result.get('total_latency_sec')}")
        print(f"total_cost: {result.get('total_cost')}")
        print("=============\n")
        time.sleep(2)

    with open(args.answers_out, "w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {len(answers)} answers to {args.answers_out}")


def cmd_evaluate(args):
    """
    Evaluates a previously generated answers file using the selected
    evaluation backend.

    The RAG pipeline is not executed by this command.
    """
    cfg = Config()
    prompts = PromptStore()
    eval_config = cfg.component_config("evaluation")
    evaluator = Evaluator(
        mode=args.eval_mode,
        top_k=args.top_k,
        eval_config=eval_config,
        groundedness_prompt=prompts.get(JUDGE_GROUNDEDNESS_SYSTEM),
        correctness_prompt=prompts.get(JUDGE_CORRECTNESS_SYSTEM_PROMPT),
    )
    per_question_results, summary = evaluator.run(args.answers)
    evaluator.print_report(per_question_results, summary)
    evaluator.save_results(per_question_results, summary, args.out_prefix)


def add_retrieval_args(subparser):
    subparser.add_argument(
        "--index_dir",
        default=DEFAULT_INDEX_DIR,
        help=f"Directory holding {INDEX_FILENAME} and {META_FILENAME}",
    )
    subparser.add_argument("--top_k", type=int, default=TOP_K)
    subparser.add_argument(
        "--mode",
        choices=["dense", "hybrid"],
        default=None,
        help="Retrieval strategy (overrides config.yaml; defaults to the config value if omitted)",
    )
    subparser.add_argument(
        "--rerank",
        action="store_true",
        help="Apply Cohere reranking after initial retrieval (needs COHERE_API_KEY)",
    )
    subparser.add_argument(
        "--rerank_candidate_k",
        type=int,
        default=None,
        help="Candidates to fetch before reranking down to top_k (overrides config.yaml; only used if --rerank)",
    )
    subparser.add_argument(
        "--cohere_api_key",
        default=None,
        help="Cohere API key (only used if --rerank); falls back to COHERE_API_KEY env var",
    )
    subparser.add_argument(
        "--rewrite_query",
        action="store_true",
        help="Apply typo/grammar correction to the query before retrieval and generation (fixed prompt, mutually exclusive with --agent)",
    )
    subparser.add_argument(
        "--agent",
        action="store_true",
        help="Use an LLM tool-calling agent to translate/clean the query and decide the search query itself (mutually exclusive with --rewrite_query)",
    )
    subparser.add_argument(
        "--decompose",
        action="store_true",
        help="Split multi-part questions into sub-questions, retrieve for each, and merge results before generation",
    )


def main():
    parser = argparse.ArgumentParser(description="RAG pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build", help="Build the FAISS index from a folder of .txt files"
    )
    p_build.add_argument("--folder", required=True, help="Folder of .txt files to index")
    p_build.add_argument(
        "--index_dir",
        default=DEFAULT_INDEX_DIR,
        help=f"Directory to write {INDEX_FILENAME} and {META_FILENAME} into (created if missing)",
    )
    p_build.add_argument(
        "--chunking_strategy",
        choices=["fixed_size", "sentence"],
        default="fixed_size",
        help="How to split document bodies into chunks",
    )
    p_build.set_defaults(func=cmd_build)

    p_query = subparsers.add_parser(
        "query", help="Retrieve top-k chunks and generate a grounded answer"
    )
    p_query.add_argument("--question", required=True, help="Question to ask")
    add_retrieval_args(p_query)
    p_query.set_defaults(func=cmd_query)

    p_retrieve = subparsers.add_parser(
        "retrieve", help="Retrieve top-k chunks only, skip generation"
    )
    p_retrieve.add_argument("--question", required=True, help="Question to search for")
    add_retrieval_args(p_retrieve)
    p_retrieve.set_defaults(func=cmd_retrieve)

    # answer: run the pipeline over a QA set and write answers JSON (this is the pipeline step)
    p_answer = subparsers.add_parser(
        "answer", help="Run a QA set through the pipeline and write answers to JSON (for evaluate)"
    )
    p_answer.add_argument("--qa_pairs", required=True, help="Path to a QA pairs JSON file")
    add_retrieval_args(p_answer)
    p_answer.add_argument(
        "--answers_out", default="answers.json", help="Where to write the produced answers JSON"
    )
    p_answer.set_defaults(func=cmd_answer)

    # evaluate: score an already-produced answers file (no pipeline)
    p_evaluate = subparsers.add_parser(
        "evaluate", help="Score an answers JSON file (from `answer`) — does not run the pipeline"
    )
    p_evaluate.add_argument(
        "--answers", required=True, help="Path to an answers JSON file produced by `answer`"
    )
    p_evaluate.add_argument("--top_k", type=int, default=TOP_K, help="k for retrieval metrics")
    p_evaluate.add_argument(
        "--eval_mode",
        choices=[EvaluationMode.RAGAS.value, EvaluationMode.CUSTOM.value],
        default=EvaluationMode.CUSTOM.value,
        help="Answer-quality backend: ragas or custom (default custom)",
    )
    p_evaluate.add_argument("--out_prefix", default="results")
    p_evaluate.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
