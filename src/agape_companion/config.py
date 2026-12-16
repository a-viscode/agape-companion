"""Per-install paths. Construction never touches the filesystem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Config:
    """Paths for one Agape Companion installation.

    ``budget_path`` is optional and defaults to ``None`` for directly built
    configs; :meth:`for_install` fills it with ``<root>/budget.sqlite3``.
    """

    vault_dir: Path
    db_path: Path
    budget_path: Path | None = None
    read_only_vaults: tuple[Path, ...] = ()
    allow_external_memory_to_cloud: bool = False

    def __post_init__(self) -> None:
        own_vault = Path(self.vault_dir).expanduser().resolve()
        object.__setattr__(self, "vault_dir", own_vault)
        object.__setattr__(self, "db_path", Path(self.db_path).expanduser().resolve())
        if self.budget_path is not None:
            object.__setattr__(self, "budget_path", Path(self.budget_path).expanduser().resolve())
        external: list[Path] = []
        for raw in self.read_only_vaults or ():
            if isinstance(raw, str) and not raw.strip():
                raise ValueError("read_only_vaults entries must be non-empty paths")
            resolved = Path(raw).expanduser().resolve()
            if resolved == own_vault or resolved in external:
                continue
            external.append(resolved)
        object.__setattr__(self, "read_only_vaults", tuple(external))
        object.__setattr__(
            self, "allow_external_memory_to_cloud", bool(self.allow_external_memory_to_cloud)
        )

    @classmethod
    def for_install(
        cls,
        data_dir: str | Path | None = None,
        *,
        vault_dir: str | Path | None = None,
        read_only_vaults: Sequence[str | Path] | None = None,
        allow_external_memory_to_cloud: bool = False,
    ) -> "Config":
        root = Path(data_dir) if data_dir is not None else Path.home() / ".agape-companion"
        root = root.expanduser().resolve()
        vault = root / "vault" if vault_dir is None else Path(vault_dir)
        return cls(
            vault_dir=vault,
            db_path=root / "memory.sqlite3",
            budget_path=root / "budget.sqlite3",
            read_only_vaults=tuple(read_only_vaults or ()),
            allow_external_memory_to_cloud=allow_external_memory_to_cloud,
        )
