import os

import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
PROMPTS_PATH = os.path.join(_PROJECT_ROOT, "prompts", "prompts.yaml")


class PromptStore:
    """Loads and caches prompts from a YAML file. The cache is per-instance."""

    def __init__(self, path: str = PROMPTS_PATH):
        """
        Args:
            path: Path to the prompts YAML file (defaults to the resolved project prompts.yaml).
        """
        self.path = path
        self._cache = None

    def load(self) -> dict:
        """Load and cache the full prompts dict from the YAML file.

        Returns:
            A dict mapping prompt keys to their text. Returns {} if the file is empty. Cached
            after the first call.
        """
        if self._cache is None:
            with open(self.path, encoding="utf-8") as f:
                self._cache = yaml.safe_load(f) or {}
        return self._cache

    def reload(self) -> dict:
        """Force a re-read from disk.

        Returns:
            The freshly-loaded prompts dict (also refreshes the instance cache).
        """
        self._cache = None
        return self.load()

    def get(self, key: str) -> str:
        """Return the prompt text for `key`.

        Args:
            key: The prompt key to look up (e.g. "generator_system").

        Returns:
            The prompt text string for the given key.

        Raises:
            KeyError: If key is not present, with a message listing the available keys.
        """
        prompts = self.load()
        if key not in prompts:
            available = ", ".join(sorted(prompts)) or "(none)"
            raise KeyError(f"Prompt {key!r} not found in {self.path}. Available keys: {available}")
        return prompts[key]
