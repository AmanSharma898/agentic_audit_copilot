"""Upload the generated CSV files into the Unity Catalog volume (bronze input)."""

from __future__ import annotations

import contextlib
from pathlib import Path

from audit_copilot.databricks.settings import BRONZE, DatabricksSettings


def upload_dataset(folder: str | Path, settings: DatabricksSettings | None = None,
                   client=None) -> list[str]:
    """Create the schema and volume if needed, then upload ``<table>.csv`` for every bronze
    table. Uses the Databricks SDK, configured by ``DATABRICKS_HOST`` and ``DATABRICKS_TOKEN``
    (or a ``~/.databrickscfg`` profile)."""
    s = settings or DatabricksSettings.from_env()
    folder = Path(folder)
    missing = [n for n in BRONZE if not (folder / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {', '.join(missing)}.csv in {folder}; run `audit-copilot generate` first"
        )
    if client is None:
        try:
            from databricks.sdk import WorkspaceClient
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError('databricks-sdk is missing; pip install -e ".[databricks]"') from e
        client = WorkspaceClient()
    _ensure_schema_and_volume(client, s)
    paths = []
    for name in BRONZE:
        target = f"{s.volume_path}/{name}.csv"
        with open(folder / f"{name}.csv", "rb") as fh:
            client.files.upload(target, fh, overwrite=True)
        paths.append(target)
    return paths


def _ensure_schema_and_volume(client, s: DatabricksSettings) -> None:
    from databricks.sdk.errors import ResourceAlreadyExists
    from databricks.sdk.service.catalog import VolumeType

    with contextlib.suppress(ResourceAlreadyExists):
        client.schemas.create(name=s.schema, catalog_name=s.catalog)
    with contextlib.suppress(ResourceAlreadyExists):
        client.volumes.create(catalog_name=s.catalog, schema_name=s.schema, name=s.volume,
                              volume_type=VolumeType.MANAGED)
