import os
from dataclasses import dataclass
from typing import Set


def _as_bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool
    domains: Set[str]
    top_k: int
    min_similarity: float
    max_examples_chars: int
    max_injected_examples: int

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        enabled = _as_bool(os.getenv("AGENT_MEMORY_ENABLED"), True)
        raw_domains = os.getenv("AGENT_MEMORY_DOMAINS", "mathematics,physics")
        domains = {item.strip().lower() for item in raw_domains.split(",") if item.strip()}
        top_k = max(1, int(os.getenv("AGENT_MEMORY_TOP_K", "3")))
        min_similarity = float(os.getenv("AGENT_MEMORY_MIN_SIMILARITY", "0.33"))
        max_examples_chars = max(200, int(os.getenv("AGENT_MEMORY_MAX_EXAMPLES_CHARS", "2200")))
        max_injected_examples = max(1, int(os.getenv("AGENT_MEMORY_MAX_INJECTED_EXAMPLES", "2")))

        return cls(
            enabled=enabled,
            domains=domains,
            top_k=top_k,
            min_similarity=min_similarity,
            max_examples_chars=max_examples_chars,
            max_injected_examples=max_injected_examples,
        )

    def allows_domain(self, domain: str) -> bool:
        return domain.lower() in self.domains
