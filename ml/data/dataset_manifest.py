from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    site_id: str
    num_samples: int
    label_distribution: dict[str, int]
    preprocessing_version: str
    config_hash: str
    created_at: datetime
    code_version: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def compute_config_hash(config: dict[str, Any]) -> str:
    """
    Create a stable hash for a dataset/preprocessing config.
    This helps prove which config produced a dataset partition.
    """
    serialized_config = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(serialized_config.encode()).hexdigest()

def build_dataset_manifest(
        dataset_name: str,
        site_id: str,
        labels: list[str],
        preprocessing_version: str,
        config: dict[str, Any],
        code_version: str = "unknown",
        metadata: dict[str, Any] | None = None,
) -> DatasetManifest:
    label_counts = Counter(labels)

    return DatasetManifest(
        dataset_name=dataset_name,
        site_id=site_id,
        num_samples=len(labels),
        label_distribution=dict(sorted(label_counts.items())),
        preprocessing_version=preprocessing_version,
        config_hash=compute_config_hash(config),
        created_at=datetime.now(timezone.utc).isoformat(),
        code_version=code_version,
        metadata=metadata or {},
    )

def write_manifest(manifest: DatasetManifest, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest.to_dict(), file, indent=2)

    return output_path

def read_manifest(input_path: str | Path) -> DatasetManifest:
    input_path = Path(input_path)

    with input_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    return DatasetManifest(**payload)