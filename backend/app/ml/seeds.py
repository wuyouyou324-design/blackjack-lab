"""Deterministic, isolated random seed management for reproducible Blackjack ML experiments.

Uses SHA-256 domain-separated derivation so seeds are invariant across Python processes
and never rely on PYTHONHASHSEED or the global `random` module state.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Literal

from app.ml.types import ENV_SCHEMA_VERSION, EnvConfig

SeedNamespace = Literal["env", "dataset", "train", "eval", "agent", "batch", "validation"]
_VALID_SEED_BITS = 63
_MAX_SEED = (1 << _VALID_SEED_BITS) - 1
DEFAULT_MASTER_SEED = 2026


def normalize_seed(seed: int | None) -> int:
    """Validate and normalize a seed integer, drawing an explicit OS seed if None."""
    if seed is None:
        return random.SystemRandom().randrange(1, _MAX_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}.")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")
    return seed & _MAX_SEED


def derive_seed(master_seed: int, *labels: object) -> int:
    """Derive a deterministic 63-bit child seed using SHA-256 domain separation."""
    normalized = normalize_seed(master_seed)
    payload = "|".join([str(normalized), *(str(label) for label in labels)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & _MAX_SEED


@dataclass(frozen=True, slots=True)
class SeedSpec:
    """Explicit seed specification for an environment, dataset job, or evaluation run."""

    master_seed: int
    namespace: str
    index: int
    derived_seed: int

    def to_dict(self) -> dict[str, object]:
        return {
            "master_seed": self.master_seed,
            "namespace": self.namespace,
            "index": self.index,
            "derived_seed": self.derived_seed,
        }


class SeedManager:
    """Manages independent deterministic RNG streams separated by purpose and index.

    Training, dataset generation, evaluation, agents, and parallel batch environments
    each draw isolated child seeds so no mutable RNG state is ever shared across components.
    """

    def __init__(self, master_seed: int | None = DEFAULT_MASTER_SEED) -> None:
        self._master_seed: int = normalize_seed(master_seed)

    @property
    def master_seed(self) -> int:
        """Return the resolved root seed."""
        return self._master_seed

    def derive_spec(self, namespace: str, index: int = 0) -> SeedSpec:
        """Create an auditable SeedSpec for a namespace and stream index."""
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string.")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"index must be a non-negative integer, got {index!r}.")
        child = derive_seed(self._master_seed, namespace.strip(), index)
        return SeedSpec(
            master_seed=self._master_seed,
            namespace=namespace.strip(),
            index=index,
            derived_seed=child,
        )

    def derive(self, namespace: str, index: int = 0) -> int:
        """Return a deterministic integer child seed for `namespace` and `index`."""
        return self.derive_spec(namespace, index).derived_seed

    def spawn_rng(self, namespace: str, index: int = 0) -> random.Random:
        """Instantiate a fresh, independent `random.Random` for the given stream."""
        return random.Random(self.derive(namespace, index))

    def spawn_child_seeds(self, count: int, namespace: str = "batch") -> tuple[int, ...]:
        """Generate `count` independent child seeds for batch environments or trials."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}.")
        return tuple(self.derive(namespace, idx) for idx in range(count))

    def build_record(
        self,
        *,
        namespace: str,
        index: int = 0,
        env_config: EnvConfig | None = None,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Build a JSON-serializable reproducibility metadata record."""
        spec = self.derive_spec(namespace, index)
        record: dict[str, object] = {
            "env_schema_version": ENV_SCHEMA_VERSION,
            "seed": spec.to_dict(),
        }
        if env_config is not None:
            record["env_config"] = env_config.to_dict()
        if extra:
            record["extra"] = dict(extra)
        return record
