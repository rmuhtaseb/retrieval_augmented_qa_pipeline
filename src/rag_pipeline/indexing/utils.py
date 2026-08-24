import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
DEFAULT_COHERE_MODEL = "rerank-english-v3.0"


def tokenize(text: str) -> list:
    """
    Tokenize text into lowercase alphanumeric terms for BM25 retrieval.

    Args:
        text: Text to tokenize.

    Returns:
        A list of lowercase alphanumeric tokens. For example,
        `"POL-003"` becomes `["pol", "003"]`.
    """
    return TOKEN_RE.findall(text.lower())
