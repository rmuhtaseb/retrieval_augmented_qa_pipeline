import re
from abc import ABC, abstractmethod
from pathlib import Path

from rag_pipeline.enums import ChunkingStrategy

CHUNK_SIZE_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class ChunkingStrategyBase(ABC):
    """Base interface for document chunking strategies."""

    @abstractmethod
    def chunk(self, body: str) -> list:
        """
        Split a document body into chunks.

        Args:
            body: Document body text to split.

        Returns:
            A list of chunk strings.
        """
        raise NotImplementedError


class FixedSizeChunking(ChunkingStrategyBase):
    """
    Split text into fixed-size chunks with configurable overlap.

    Chunk size and overlap are approximated using whitespace-separated words.
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE_TOKENS, overlap: int = CHUNK_OVERLAP_TOKENS):
        """
        Initialize the fixed-size chunking strategy.

        Args:
            chunk_size: Target number of words per chunk.
            overlap: Number of words shared between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, body: str) -> list:
        """
        Split the document body into overlapping fixed-size chunks.

        Args:
            body: Document body text to split.

        Returns:
            A list of chunk strings.
        """
        words = body.split()
        if not words:
            return []

        chunks = []
        start = 0
        step = max(self.chunk_size - self.overlap, 1)
        while start < len(words):
            chunk_words = words[start : start + self.chunk_size]
            chunks.append(" ".join(chunk_words))
            start += step
        return chunks


class SentenceChunking(ChunkingStrategyBase):
    """
    Split text into sentence-based chunks with a safety limit for
    unusually long or unpunctuated text.
    """

    def __init__(self, max_chunk_chars: int = 1500):
        """
        Initialize the sentence-based chunking strategy.

        Args:
            max_chunk_chars: Maximum number of characters allowed in a
                single chunk before it is hard-split.
        """
        self.max_chunk_chars = max_chunk_chars

    def chunk(self, body: str) -> list:
        """
        Split the document body into sentence-based chunks.

        Wrapped lines are joined before sentence splitting so that sentences
        spanning multiple physical lines remain intact.

        Args:
            body: Document body text to split.

        Returns:
            A list of chunk strings.
        """
        joined = re.sub(r"\s*\n\s*", " ", body.strip())
        joined = re.sub(r"\s+", " ", joined).strip()
        if not joined:
            return []

        sentences = SENTENCE_SPLIT_RE.split(joined)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        for s in sentences:
            if len(s) <= self.max_chunk_chars:
                chunks.append(s)
            else:
                start = 0
                while start < len(s):
                    chunks.append(s[start : start + self.max_chunk_chars])
                    start += self.max_chunk_chars
        return chunks


class Chunker:
    """
    Selects a chunking strategy and applies it to document bodies or folders.
    """

    def __init__(self, strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE, **strategy_kwargs):
        """
        Initialize the chunker.

        Args:
            strategy: Chunking strategy to use. Accepts a
                ChunkingStrategy member or its string value.
            **strategy_kwargs: Arguments passed to the selected strategy.
        """
        self.strategy = ChunkingStrategy(strategy)
        self.chunking_strategies = {
            ChunkingStrategy.FIXED_SIZE: FixedSizeChunking,
            ChunkingStrategy.SENTENCE: SentenceChunking,
        }
        self._strategy = self.make_strategy(**strategy_kwargs)

    def chunk_body(self, body: str) -> list:
        """
        Chunk a single document body using the configured strategy.

        Args:
            body: Document body text to split.

        Returns:
            A list of chunk strings.
        """
        return self._strategy.chunk(body)

    def chunk_folder(self, folder: str) -> list:
        """
        Chunk a single document body using the configured strategy.

        Args:
            body: Document body text to split.

        Returns:
            A list of chunk strings.
        """
        records = []
        for path in sorted(Path(folder).glob("*.txt")):
            raw = path.read_text(encoding="utf-8", errors="ignore")
            header, body = Chunker.parse_header_body(raw)
            chunks = self.chunk_body(body)
            for i, chunk in enumerate(chunks):
                chunk_with_context = f"{header}\n\n{chunk}" if header else chunk
                records.append(
                    {
                        "text": chunk_with_context,
                        "header": header,
                        "source_file": path.name,
                        "chunk_id": i,
                    }
                )
        return records

    def make_strategy(self, **strategy_kwargs) -> ChunkingStrategyBase:
        """
        Create the configured chunking strategy.

        Args:
            **strategy_kwargs: Arguments passed to the strategy constructor.

        Returns:
            An initialized chunking strategy.

        Raises:
            ValueError: If the configured strategy is unknown.
        """
        strategy = ChunkingStrategy(
            self.strategy
        )  # coerce string -> enum (raises ValueError if unknown)
        if strategy not in self.chunking_strategies:
            raise ValueError(
                f"strategy must be one of {list(self.chunking_strategies)}, " f"got {strategy!r}"
            )
        return self.chunking_strategies[strategy](**strategy_kwargs)

    @staticmethod
    def parse_header_body(text: str):
        """
        Split raw document text into its header and body.

        The first line is treated as the header and all remaining text as
        the document body.

        Args:
            text: Full raw document text.

        Returns:
            A tuple containing the header and body.
        """
        lines = text.strip().split("\n", 1)
        header = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        return header, body
