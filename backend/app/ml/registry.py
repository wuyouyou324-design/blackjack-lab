"""Lightweight JSON-backed experiment & model registry for Blackjack Lab (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

REGISTRY_SCHEMA_VERSION: str = "registry_v1.0"


@dataclass(frozen=True, slots=True)
class RegistryEntry:
    """Immutable metadata record for one trained model or formal experiment run."""

    run_id: str
    created_at_utc: str
    model_family: str
    model_version: str
    seed: int
    env_config: dict[str, object]
    artifact_paths: dict[str, str]
    metrics: dict[str, object]
    training_time_sec: float | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "seed": self.seed,
            "env_config": self.env_config,
            "artifact_paths": self.artifact_paths,
            "metrics": self.metrics,
            "training_time_sec": (
                round(self.training_time_sec, 4) if self.training_time_sec is not None else None
            ),
            "notes": self.notes,
        }


class ModelRegistry:
    """Persistent file-based registry tracking trained checkpoints and evaluation metrics."""

    def __init__(self, registry_path: str | Path = "ml_artifacts/registry.json") -> None:
        self.path = Path(registry_path)

    def _load_raw(self) -> dict[str, object]:
        if not self.path.exists():
            return {"schema_version": REGISTRY_SCHEMA_VERSION, "entries": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save_raw(self, payload: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def register(
        self,
        *,
        model_family: str,
        model_version: str,
        seed: int,
        env_config: dict[str, object],
        artifact_paths: dict[str, str],
        metrics: dict[str, object],
        training_time_sec: float | None = None,
        run_id: str | None = None,
        notes: str | None = None,
    ) -> RegistryEntry:
        """Append a new versioned run record without overwriting existing entries."""
        ts = datetime.now(timezone.utc)
        resolved_id = (
            run_id
            if run_id
            else f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{model_family}_s{seed}"
        )
        raw = self._load_raw()
        entries: list[dict[str, object]] = list(raw.get("entries", []))  # type: ignore[arg-type]

        existing_ids = {str(e.get("run_id")) for e in entries}
        if resolved_id in existing_ids:
            suffix = 1
            while f"{resolved_id}_{suffix}" in existing_ids:
                suffix += 1
            resolved_id = f"{resolved_id}_{suffix}"

        entry = RegistryEntry(
            run_id=resolved_id,
            created_at_utc=ts.isoformat(),
            model_family=model_family,
            model_version=model_version,
            seed=seed,
            env_config=env_config,
            artifact_paths=artifact_paths,
            metrics=metrics,
            training_time_sec=training_time_sec,
            notes=notes,
        )
        entries.append(entry.to_dict())
        raw["schema_version"] = REGISTRY_SCHEMA_VERSION
        raw["entries"] = entries
        self._save_raw(raw)
        return entry

    def list_entries(self, *, model_family: str | None = None) -> list[dict[str, object]]:
        raw = self._load_raw()
        entries = list(raw.get("entries", []))  # type: ignore[arg-type]
        if model_family is not None:
            entries = [e for e in entries if e.get("model_family") == model_family]
        return entries

    def get_entry(self, run_id: str) -> dict[str, object] | None:
        for entry in self.list_entries():
            if entry.get("run_id") == run_id:
                return entry
        return None
