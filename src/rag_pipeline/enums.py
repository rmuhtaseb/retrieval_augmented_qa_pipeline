from enum import Enum


class ChunkingStrategy(str, Enum):
    """Strategy used to split document bodies into chunks."""

    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"


class SearchMode(str, Enum):
    """Retrieval strategy used by the Retriever."""

    DENSE = "dense"
    HYBRID = "hybrid"


class EvaluationMode(str, Enum):
    """Backend used to evaluate generated answers."""

    RAGAS = "ragas"  # Ragas Faithfulness + FactualCorrectness
    CUSTOM = "custom"  # Custom LLM-based evaluation
