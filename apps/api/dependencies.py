from __future__ import annotations

import os
from pathlib import Path

from apps.api.artifact_store import ArtifactStore


def get_project_root() -> Path:
    return Path(os.environ.get("NEUROFLOPS_PROJECT_ROOT", Path.cwd()))


def get_artifact_store() -> ArtifactStore:
    return ArtifactStore(project_root=get_project_root())

