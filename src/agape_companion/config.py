"""Per-install paths. Construction never touches the filesystem."""

from __future__ import annotations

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "vault_dir", Path(self.vault_dir).expanduser().resolve())
        object.__setattr__(self, "db_path", Path(self.db_path).expanduser().resolve())
        if self.budget_path is not None:
            object.__setattr__(self, "budget_path", Path(self.budget_path).expanduser().resolve())

    @classmethod
    def for_install(
        cls,
        data_dir: str | Path | None = None,
        *,
        vault_dir: str | Path | None = None,
    ) -> "Config":
        root = Path(data_dir) if data_dir is not None else Path.home() / ".agape-companion"
        root = root.expanduser().resolve()
        vault = root / "vault" if vault_dir is None else Path(vault_dir)
        return cls(vault, root / "memory.sqlite3", root / "budget.sqlite3")
