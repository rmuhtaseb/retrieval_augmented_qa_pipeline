import os
from dataclasses import dataclass, fields

import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
CONFIG_PATH = os.path.join(_PROJECT_ROOT, "config.yaml")


@dataclass(frozen=True)
class EmbedderConfig:
    model: str
    url: str


@dataclass(frozen=True)
class GeneratorConfig:
    model: str
    url: str
    temperature: float


@dataclass(frozen=True)
class RetrieverConfig:
    mode: str
    rrf_k: int
    candidate_multiplier: int
    rerank_candidate_k: int
    cohere_api_key: str
    cohere_rerank_model: str


@dataclass(frozen=True)
class QueryRewriterConfig:
    model: str
    url: str
    temperature: float
    max_length_ratio: float


@dataclass(frozen=True)
class AgentConfig:
    model: str
    url: str
    temperature: float


@dataclass(frozen=True)
class QueryDecomposerConfig:
    model: str
    url: str
    temperature: float
    max_subquestions: int


@dataclass(frozen=True)
class EvaluationConfig:
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_workers: int = 4
    timeout: int = 600


_SECTION_CONFIGS = {
    "embedder": EmbedderConfig,
    "generator": GeneratorConfig,
    "retriever": RetrieverConfig,
    "query_rewriter": QueryRewriterConfig,
    "agent": AgentConfig,
    "query_decomposer": QueryDecomposerConfig,
    "evaluation": EvaluationConfig,
}


class Config:
    """Loads component configuration from a YAML file."""

    def __init__(self, path: str = CONFIG_PATH):
        """
        Initialize the configuration loader.

        Args:
            path: Path to the YAML configuration file.
        """
        self.path = path
        self._cache = None

    def get_config(self) -> dict:
        """
        Load and cache the full YAML configuration.

        Returns:
            The complete configuration as a dictionary.
        """
        if self._cache is None:
            with open(self.path, encoding="utf-8") as f:
                self._cache = yaml.safe_load(f) or {}
        return self._cache

    def get_section(self, name: str) -> dict:
        """
        Return a top-level configuration section.

        Args:
            name: Name of the configuration section.

        Returns:
            The section as a dictionary, or an empty dictionary if it does not exist.
        """
        return self.get_config().get(name, {})

    def component_config(self, name: str):
        """
        Build the typed configuration object for a component.

        Only fields defined by the component's dataclass are loaded from
        the YAML section. Missing fields use their dataclass defaults, and
        unknown YAML keys are ignored.

        Args:
            name: Component configuration section name.

        Returns:
            A frozen dataclass containing the component configuration.

        Raises:
            KeyError: If the component name is not registered.
        """
        if name not in _SECTION_CONFIGS:
            raise KeyError(f"No config dataclass for {name!r}. Known: {sorted(_SECTION_CONFIGS)}")
        config_cls = _SECTION_CONFIGS[name]
        section = self.get_section(name)
        valid_fields = {f.name for f in fields(config_cls)}
        kwargs = {k: v for k, v in section.items() if k in valid_fields}
        return config_cls(**kwargs)
