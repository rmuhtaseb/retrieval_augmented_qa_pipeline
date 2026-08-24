import csv
import json
import statistics
from abc import ABC, abstractmethod

import pandas as pd
import requests
from sklearn.metrics import ndcg_score

from rag_pipeline.config import EvaluationConfig
from rag_pipeline.enums import EvaluationMode

REFUSAL_SIGNALS = [
    "don't have enough information",
    "do not have enough information",
    "not contained in the",
    "not covered in the",
    "cannot answer",
    "can't answer",
    "no information",
    "not provided in the",
    "isn't mentioned",
    "is not mentioned",
    "does not specify",
    "do not specify",
    "not specified in the",
    "not address",
    "does not address",
    "not covered by",
    "no policy",
    "not part of the provided",
]


class AnswerQualityScorer(ABC):
    """
    Base interface for answer-quality scorers.

    Scorers receive already-produced RAG results and add groundedness and
    correctness scores without interacting with the RAG pipeline.

    Subclasses must implement `score_answers()`.
    """

    @abstractmethod
    def score_answers(self, qa_results: list[dict]) -> list[dict]:
        """
        Score the generated answers and annotate each result with
        groundedness and correctness metrics.

        Args:
            qa_results: Per-question results containing the question,
                generated answer, reference answer, and retrieved contexts.

        Returns:
            The same results with answer-quality scores added.
        """
        raise NotImplementedError


class RagasScorer(AnswerQualityScorer):
    """
    Scores answer quality using Ragas.

    Uses:
        - Faithfulness for groundedness.
        - AnswerCorrectness for correctness.
    """

    def __init__(self, config: EvaluationConfig = None):
        """
        Initialize the Ragas scorer.

        Args:
            config: Evaluation configuration containing the Ollama model,
                base URL, temperature, worker count, and timeout.
        """
        self.config = config or EvaluationConfig()
        self._ready = False
        self._faithfulness = None
        self._answer_correctness = None

    def _ensure_ragas(self):
        """
        Lazily initialize the Ollama LLM, embeddings, and Ragas metrics.

        Initialization is deferred until scoring is requested so importing the
        evaluator does not immediately initialize the Ragas dependencies.
        """
        if self._ready:
            return
        from langchain_ollama import ChatOllama, OllamaEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import AnswerCorrectness, Faithfulness

        judge_llm = LangchainLLMWrapper(
            ChatOllama(
                model=self.config.model,
                base_url=self.config.base_url,
                temperature=self.config.temperature,
            )
        )
        judge_embeddings = LangchainEmbeddingsWrapper(
            OllamaEmbeddings(model="nomic-embed-text", base_url=self.config.base_url)
        )
        self._faithfulness = Faithfulness(llm=judge_llm)
        self._answer_correctness = AnswerCorrectness(llm=judge_llm, embeddings=judge_embeddings)
        self._ready = True

    @staticmethod
    def _find_col(df, prefix):
        """
        Find the first DataFrame column matching a name or prefix.

        Args:
            df: DataFrame returned by Ragas.
            prefix: Exact column name or prefix to search for.

        Returns:
            The matching column name, or None if no match is found.
        """
        for col in df.columns:
            if col == prefix or col.startswith(prefix):
                return col
        return None

    def score_answers(self, qa_results: list[dict]) -> list[dict]:
        """
        Score generated answers using Ragas Faithfulness and AnswerCorrectness.

        The Ragas evaluation is performed over the complete set of answer
        records in a single batch. Each record must contain the question,
        reference answer, generated answer, and retrieved contexts.

        Args:
            qa_results: Per-question results containing:
                - question
                - answer
                - generated_answer
                - retrieved_contexts

        Returns:
            The input results with the following fields populated:
                - groundedness_faithfulness: Faithfulness score in [0, 1].
                - correctness_factual: AnswerCorrectness score in [0, 1].
        """
        self._ensure_ragas()
        from ragas import EvaluationDataset, evaluate
        from ragas.run_config import RunConfig

        rows = [
            {
                "user_input": r["question"],
                "retrieved_contexts": r["retrieved_contexts"],
                "response": r["generated_answer"],
                "reference": r["answer"],
            }
            for r in qa_results
        ]
        dataset = EvaluationDataset.from_list(rows)

        result = evaluate(
            dataset=dataset,
            metrics=[self._faithfulness, self._answer_correctness],
            run_config=RunConfig(max_workers=self.config.max_workers, timeout=self.config.timeout),
            raise_exceptions=False,
        )
        df = result.to_pandas()

        faith_col = self._find_col(df, "faithfulness")
        correct_col = self._find_col(df, "answer_correctness")

        for index, row in enumerate(qa_results):
            if faith_col is not None:
                value = df.iloc[index][faith_col]
                if value is not None and not pd.isna(value):
                    row["groundedness_faithfulness"] = round(float(value), 3)
            if correct_col is not None:
                value = df.iloc[index][correct_col]
                if value is not None and not pd.isna(value):
                    row["correctness_factual"] = round(float(value), 3)

        return qa_results


class CustomJudgeScorer(AnswerQualityScorer):
    """
    Scores answer quality using two lightweight Ollama LLM judges.

    One judge evaluates groundedness against the retrieved context, while
    the other evaluates correctness against the reference answer.
    """

    def __init__(
        self,
        config: EvaluationConfig,
        groundedness_prompt: str,
        correctness_prompt: str,
    ):
        """
        Initialize the custom answer-quality scorer.

        Args:
            config: Evaluation configuration for the Ollama evaluator.
            groundedness_prompt: System prompt used to evaluate groundedness.
            correctness_prompt: System prompt used to evaluate correctness.
        """
        self.config = config
        self.groundedness_prompt = groundedness_prompt
        self.correctness_prompt = correctness_prompt

    def _judge(self, system_prompt: str, user_prompt: str):
        """
        Send a single evaluation request to the Ollama model.

        Args:
            system_prompt: System prompt defining the evaluation criteria.
            user_prompt: Evaluation input containing the answer and relevant
                context or reference answer.

        Returns:
            A score between 0 and 1, or None if the response cannot be parsed.
        """
        resp = requests.post(
            f"{self.config.base_url}/api/chat",
            json={
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": self.config.temperature},
            },
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"].strip()
        return self._parse_score(raw)

    @staticmethod
    def _parse_score(raw: str):
        """
        Extract a normalized score from the judge model's response.

        Args:
            raw: Raw text returned by the judge model.

        Returns:
            A score in the range [0, 1], rounded to three decimal places,
            or None if no valid numeric score can be extracted.
        """
        import re

        match = re.search(r"[01](?:\.\d+)?|0?\.\d+", raw)
        if not match:
            return None
        try:
            score = float(match.group())
        except ValueError:
            return None
        return round(max(0.0, min(1.0, score)), 3)

    def score_answers(self, qa_results: list[dict]) -> list[dict]:
        """
        Score generated answers using separate LLM judges for groundedness
        and correctness.

        The groundedness judge evaluates the generated answer against the
        retrieved context. The correctness judge evaluates it against the
        reference answer.

        Args:
            qa_results: Per-question results containing the question,
                reference answer, generated answer, and retrieved contexts.

        Returns:
            The input results with:
                - groundedness_faithfulness: Groundedness score in [0, 1].
                - correctness_factual: Correctness score in [0, 1].
        """
        for row in qa_results:
            context = "\n\n".join(row["retrieved_contexts"]) or "(no context retrieved)"

            grounded_user = (
                f"Context:\n{context}\n\n"
                f"Generated answer:\n{row['generated_answer']}\n\n"
                "Groundedness score (0.0-1.0):"
            )
            row["groundedness_faithfulness"] = self._judge(self.groundedness_prompt, grounded_user)

            correct_user = (
                f"Question: {row['question']}\n\n"
                f"Reference answer:\n{row['expected_answer']}\n\n"
                f"Generated answer:\n{row['generated_answer']}\n\n"
                "Correctness score (0.0-1.0):"
            )
            row["correctness_factual"] = self._judge(self.correctness_prompt, correct_user)

        return qa_results


_SCORERS = {
    EvaluationMode.RAGAS: RagasScorer,
    EvaluationMode.CUSTOM: CustomJudgeScorer,
}


class Evaluator:
    """
    Evaluates an existing answers file using retrieval and answer-quality metrics.

    The evaluator does not run the RAG pipeline. It computes retrieval metrics
    from the stored retrieved chunks and delegates groundedness/correctness
    scoring to the configured answer-quality scorer.
    """

    def __init__(
        self,
        eval_config: EvaluationConfig,
        mode: EvaluationMode = EvaluationMode.CUSTOM,
        top_k: int = 3,
        scorer: AnswerQualityScorer = None,
        **mode_kwargs,
    ):
        """
        Initialize the evaluator.

        Args:
            eval_config: Configuration for the answer-quality evaluator.
            mode: Answer-quality backend to use.
            top_k: Retrieval cutoff used for Hit Rate, Recall, and NDCG.
            scorer: Optional scorer instance. When provided, it overrides the
                scorer selected by `mode`.
            **mode_kwargs: Additional arguments passed to the selected scorer.
        """
        self.eval_config = eval_config
        self.mode = EvaluationMode(mode)
        self.top_k = top_k
        self.scorer = scorer or _SCORERS[self.mode](config=self.eval_config, **mode_kwargs)

    @staticmethod
    def _normalize_expected(qa: dict) -> list[tuple[str, str]]:
        """
        Normalize the expected relevant chunks into (source_file, chunk_id) tuples.

        Supports both the multi-chunk `expected_chunks` format and the legacy
        `source_file`/`chunk_id` format.

        Args:
            qa: QA record containing the expected chunk information.

        Returns:
            A list of (source_file, chunk_id) tuples, or an empty list for
            unanswerable questions.
        """
        if qa.get("expected_chunks"):
            # expected_chunks may be dicts {source_file, chunk_id} or "file#id" strings.
            out = []
            for chunk in qa["expected_chunks"]:
                if isinstance(chunk, dict):
                    out.append((chunk["source_file"], chunk["chunk_id"]))
                else:
                    sf, _, cid = str(chunk).rpartition("#")
                    out.append((sf, int(cid) if cid.isdigit() else cid))
            return out
        if qa.get("source_file") is not None and qa.get("chunk_id") is not None:
            return [(qa["source_file"], qa["chunk_id"])]
        return []

    @staticmethod
    def _retrieved_keys(retrieved: list) -> set:
        """
        Extract unique (source_file, chunk_id) keys from retrieved chunks.

        Args:
            retrieved: Retrieved chunks represented as dictionaries or
                "source_file#chunk_id" strings.

        Returns:
            A set of (source_file, chunk_id) tuples.
        """
        keys = set()
        for item in retrieved:
            if isinstance(item, dict):
                keys.add((item["source_file"], item["chunk_id"]))
            else:
                sf, _, cid = str(item).rpartition("#")
                keys.add((sf, int(cid) if cid.isdigit() else cid))
        return keys

    @classmethod
    def compute_hit(cls, retrieved: list, expected: list):
        """
        Compute Hit@k for a question.

        Hit@k is true when at least one expected relevant chunk appears in
        the retrieved results.

        Args:
            retrieved: Retrieved chunks.
            expected: Expected relevant chunks.

        Returns:
            True if at least one expected chunk was retrieved, False otherwise,
            or None when no expected chunks are defined.
        """
        if not expected:
            return None
        rk = cls._retrieved_keys(retrieved)
        return any(exp in rk for exp in expected)

    @classmethod
    def compute_recall(cls, retrieved: list, expected: list):
        """
        Compute Recall@k for a question.

        Recall@k is the fraction of expected relevant chunks that were retrieved.

        Args:
            retrieved: Retrieved chunks.
            expected: Expected relevant chunks.

        Returns:
            Recall in [0, 1], or None when no expected chunks are defined.
        """
        if not expected:
            return None
        rk = cls._retrieved_keys(retrieved)
        return sum(1 for exp in expected if exp in rk) / len(expected)

    @classmethod
    def compute_ndcg(cls, retrieved: list, expected: list, top_k: int):
        """
        Compute NDCG@k using binary relevance labels.

        Args:
            retrieved: Retrieved chunks in ranked order.
            expected: Expected relevant chunks.
            top_k: Retrieval cutoff.

        Returns:
            NDCG@k in [0, 1], or None when no expected chunks are defined.
        """
        if not expected:
            return None

        expected_set = set(expected)
        retrieved = retrieved[:top_k]

        relevance = [
            int(
                (
                    item["source_file"],
                    item["chunk_id"],
                )
                in expected_set
            )
            for item in retrieved
        ]

        # Higher scores represent better retrieval ranks.
        ranking_scores = list(range(len(retrieved), 0, -1))

        return round(
            float(
                ndcg_score(
                    [relevance],
                    [ranking_scores],
                    k=top_k,
                )
            ),
            3,
        )

    @staticmethod
    def is_refusal(generated: str) -> bool:
        """
        Determine whether a generated answer appears to be a refusal.

        Args:
            generated: Generated answer text.

        Returns:
            True if the answer contains a known refusal signal, otherwise False.
        """
        answer = generated.lower()
        return any(signal in answer for signal in REFUSAL_SIGNALS)

    def _metric_row(self, ans: dict) -> dict:
        """
        Build the evaluation metrics for a single stored answer record.

        Computes retrieval, refusal, latency, and token metrics. Answer-quality
        metrics are initialized to None and populated by the configured scorer.

        Args:
            ans: Answer record containing the gold answer, generated answer,
                retrieved chunks, and optional latency information.

        Returns:
            A dictionary containing the per-question evaluation metrics.
        """
        question = ans["question"]
        expected_answer = ans["answer"]
        expected = self._normalize_expected(ans)
        is_unanswerable = not expected

        retrieved = ans.get("retrieved", [])
        generated = ans["generated_answer"]

        # retrieved may be chunk dicts (preferred) or "file#id" strings.
        retrieved_contexts = [
            item["text"] for item in retrieved if isinstance(item, dict) and item.get("text")
        ]
        retrieved_display = [
            f"{item['source_file']}#{item['chunk_id']}" if isinstance(item, dict) else str(item)
            for item in retrieved
        ]

        hit = self.compute_hit(retrieved, expected)
        recall = self.compute_recall(retrieved, expected)
        ndcg = self.compute_ndcg(retrieved, expected, self.top_k)
        refused = self.is_refusal(generated)

        rewrite_latency = ans.get("rewrite_latency_sec", 0.0) or 0.0
        decompose_latency = ans.get("decompose_latency_sec", 0.0) or 0.0
        agent_cleanup_latency = ans.get("agent_cleanup_latency_sec", 0.0) or 0.0
        retrieval_latency = ans.get("retrieval_latency_sec", 0.0) or 0.0
        generation_latency = ans.get("generation_latency_sec", 0.0) or 0.0

        embed_tokens = ans.get("embed_tokens", 0.0) or 0.0
        prompt_tokens = ans.get("prompt_tokens", 0.0) or 0.0
        completion_tokens = ans.get("completion_tokens", 0.0) or 0.0

        return {
            "question": question,
            "expected_answer": expected_answer,
            "expected_chunks": [f"{sf}#{cid}" for sf, cid in expected],
            "is_unanswerable": is_unanswerable,
            "retrieved_chunks": retrieved_display,
            "retrieved_contexts": retrieved_contexts,  # for scorer; popped before output
            "hit_at_k": hit,
            "recall_at_k": round(recall, 3) if recall is not None else None,
            "ndcg_at_k": round(ndcg, 3) if ndcg is not None else None,
            "generated_answer": generated,
            "groundedness_faithfulness": None,
            "correctness_factual": None,
            "correctly_refused": refused if is_unanswerable else None,
            "rewrite_latency_sec": round(rewrite_latency, 3),
            "decompose_latency_sec": round(decompose_latency, 3),
            "agent_cleanup_latency_sec": round(agent_cleanup_latency, 3),
            "retrieval_latency_sec": round(retrieval_latency, 3),
            "generation_latency_sec": round(generation_latency, 3),
            "total_latency_sec": round(
                rewrite_latency
                + decompose_latency
                + agent_cleanup_latency
                + retrieval_latency
                + generation_latency,
                3,
            ),
            "embed_tokens": embed_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def run(self, answers_path: str):
        """
        Evaluate all answer records in a JSON file.

        Computes retrieval and operational metrics, then applies the configured
        answer-quality scorer to calculate groundedness and correctness.

        Args:
            answers_path: Path to a JSON file containing generated answers and
                their retrieved contexts.

        Returns:
            A tuple containing the per-question results and aggregate summary.
        """
        with open(answers_path, encoding="utf-8") as file:
            answers = json.load(file)

        per_question_results = [self._metric_row(ans) for ans in answers]

        print(f"\nScoring answer quality ({self.mode.value})...")
        per_question_results = self.scorer.score_answers(per_question_results)

        for row in per_question_results:
            row.pop("retrieved_contexts", None)

        summary = self._aggregate(per_question_results)
        return per_question_results, summary

    def _aggregate(self, per_question_results: list[dict]) -> dict:
        """
        Aggregate per-question metrics into dataset-level statistics.

        Retrieval metrics are calculated on answerable questions, while refusal
        accuracy is calculated on unanswerable questions. Answer-quality,
        latency, and token metrics are averaged across evaluated questions.

        Args:
            per_question_results: Per-question evaluation results.

        Returns:
            A dictionary containing aggregate evaluation metrics.
        """
        if not per_question_results:
            return {}

        answerable = [r for r in per_question_results if not r["is_unanswerable"]]
        unanswerable = [r for r in per_question_results if r["is_unanswerable"]]

        hit_rate = (
            sum(1 for r in answerable if r["hit_at_k"]) / len(answerable) if answerable else None
        )
        recall_values = [r["recall_at_k"] for r in answerable if r["recall_at_k"] is not None]
        mean_recall = statistics.mean(recall_values) if recall_values else None
        ndcg_values = [r["ndcg_at_k"] for r in answerable if r["ndcg_at_k"] is not None]
        mean_ndcg = statistics.mean(ndcg_values) if ndcg_values else None
        refusal_accuracy = (
            sum(1 for r in unanswerable if r["correctly_refused"]) / len(unanswerable)
            if unanswerable
            else None
        )

        groundedness_values = [
            r["groundedness_faithfulness"]
            for r in per_question_results
            if r["groundedness_faithfulness"] is not None
        ]
        mean_groundedness = statistics.mean(groundedness_values) if groundedness_values else None
        correctness_values = [
            r["correctness_factual"]
            for r in per_question_results
            if r["correctness_factual"] is not None
        ]
        mean_correctness = statistics.mean(correctness_values) if correctness_values else None

        mean_rewrite_latency = statistics.mean(
            (r.get("rewrite_latency_sec", 0.0) or 0.0) for r in per_question_results
        )
        mean_decompose_latency = statistics.mean(
            (r.get("decompose_latency_sec", 0.0) or 0.0) for r in per_question_results
        )
        mean_agent_cleanup_latency = statistics.mean(
            (r.get("agent_cleanup_latency_sec", 0.0) or 0.0) for r in per_question_results
        )
        mean_retrieval_latency = statistics.mean(
            r["retrieval_latency_sec"] for r in per_question_results
        )
        mean_generation_latency = statistics.mean(
            r["generation_latency_sec"] for r in per_question_results
        )
        mean_total_latency = statistics.mean(r["total_latency_sec"] for r in per_question_results)
        mean_embed_tokens = statistics.mean(r["embed_tokens"] for r in per_question_results)
        mean_prompt_tokens = statistics.mean(r["prompt_tokens"] for r in per_question_results)
        mean_completion_tokens = statistics.mean(
            r["completion_tokens"] for r in per_question_results
        )

        return {
            "num_questions": len(per_question_results),
            "num_answerable": len(answerable),
            "num_unanswerable": len(unanswerable),
            f"hit_rate_at_{self.top_k}": round(hit_rate, 3) if hit_rate is not None else None,
            f"recall_at_{self.top_k}": round(mean_recall, 3) if mean_recall is not None else None,
            f"ndcg_at_{self.top_k}": round(mean_ndcg, 3) if mean_ndcg is not None else None,
            "refusal_accuracy_on_unanswerable": (
                round(refusal_accuracy, 3) if refusal_accuracy is not None else None
            ),
            "mean_groundedness_faithfulness": (
                round(mean_groundedness, 3) if mean_groundedness is not None else None
            ),
            "mean_correctness_factual": (
                round(mean_correctness, 3) if mean_correctness is not None else None
            ),
            "mean_rewrite_latency_sec": round(mean_rewrite_latency, 3),
            "mean_decompose_latency_sec": round(mean_decompose_latency, 3),
            "mean_agent_cleanup_latency_sec": round(mean_agent_cleanup_latency, 3),
            "mean_retrieval_latency_sec": round(mean_retrieval_latency, 3),
            "mean_generation_latency_sec": round(mean_generation_latency, 3),
            "mean_total_latency_sec": round(mean_total_latency, 3),
            "mean_embed_tokens_per_query": round(mean_embed_tokens, 1),
            "mean_prompt_tokens": round(mean_prompt_tokens, 1),
            "mean_completion_tokens": round(mean_completion_tokens, 1),
        }

    @staticmethod
    def save_results(per_question_results: list[dict], summary: dict, out_prefix: str = "results"):
        """
        Save evaluation results in JSON and CSV formats.

        Args:
            per_question_results: Per-question evaluation metrics.
            summary: Aggregate evaluation metrics.
            out_prefix: Prefix used for the output filenames.
        """
        with open(f"{out_prefix}_per_question.json", "w", encoding="utf-8") as file:
            json.dump(per_question_results, file, ensure_ascii=False, indent=2)
        with open(f"{out_prefix}_summary.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        if per_question_results:
            fieldnames = list(per_question_results[0].keys())
            with open(f"{out_prefix}_per_question.csv", "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                for row in per_question_results:
                    row_copy = dict(row)
                    row_copy["retrieved_chunks"] = "; ".join(row_copy["retrieved_chunks"])
                    writer.writerow(row_copy)

        print(
            f"\nSaved: {out_prefix}_per_question.json, "
            f"{out_prefix}_per_question.csv, {out_prefix}_summary.json"
        )

    @staticmethod
    def print_report(per_question_results: list[dict], summary: dict):
        """
        Print per-question metrics followed by the aggregate evaluation summary.

        Args:
            per_question_results: Per-question evaluation metrics.
            summary: Aggregate evaluation metrics.
        """
        print("\n" + "=" * 80)
        print("PER-QUESTION RESULTS")
        print("=" * 80)
        for row in per_question_results:
            if row["is_unanswerable"]:
                retrieval_status = "N/A (unanswerable)"
            else:
                retrieval_status = "HIT" if row["hit_at_k"] else "MISS"
            ndcg = row["ndcg_at_k"] if row["ndcg_at_k"] is not None else "N/A"
            groundedness = (
                row["groundedness_faithfulness"]
                if row["groundedness_faithfulness"] is not None
                else "N/A"
            )
            correctness = (
                row["correctness_factual"] if row["correctness_factual"] is not None else "N/A"
            )
            print(f"- {row['question']}")
            print(
                f"    retrieval: {retrieval_status} | NDCG: {ndcg}"
                f" | groundedness: {groundedness} | correctness: {correctness}"
                f" | latency: {row['total_latency_sec']}s | ~{row['embed_tokens']} embed tokens | ~{row['prompt_tokens']} prompt tokens | ~{row['completion_tokens']} generation tokens"
            )

        print("\n" + "=" * 80)
        print("AGGREGATE SUMMARY")
        print("=" * 80)
        for key, value in summary.items():
            print(f"{key}: {value}")
