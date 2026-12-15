"""Fresh companion vaults and a read-only Agape anchor."""

from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath


class VaultError(Exception):
    """Base error for vault operations."""


class VaultNotEmptyError(VaultError):
    """Raised rather than merging into an existing non-empty target."""


class VaultPathError(VaultError):
    """Raised when a vault-relative path escapes its allowed location."""


ANCHOR_PATH = "anchors/agape.md"
# The template ships inside the package (see [tool.setuptools.package-data]),
# so an installed wheel/sdist keeps a working vault even without the repo tree.
DEFAULT_TEMPLATE = Path(__file__).resolve().parent / "vault_template"


class Vault:
    """A companion vault with confined note reads/writes and a read-only anchor."""

    def __init__(self, root: str | Path) -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise VaultError(f"Vault directory does not exist: {resolved}")
        self.root = resolved
        self._anchors_dir = (resolved / "anchors").resolve()

    @classmethod
    def init(cls, target: str | Path, template: str | Path | None = None) -> "Vault":
        """Create a fresh vault by copying the shipped template into an empty target."""
        target_path = Path(target).expanduser()
        template_path = (
            Path(template).expanduser() if template is not None else DEFAULT_TEMPLATE
        )
        if not template_path.is_dir():
            raise VaultError(f"Vault template not found: {template_path}")
        if not (template_path / ANCHOR_PATH).is_file():
            raise VaultError(f"Vault template is missing {ANCHOR_PATH}")
        if target_path.exists() or target_path.is_symlink():
            if not target_path.is_dir():
                raise VaultError(f"Vault target is not a directory: {target_path}")
            if any(target_path.iterdir()):
                raise VaultNotEmptyError(f"Vault target is not empty: {target_path}")
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(template_path, target_path, dirs_exist_ok=True)
        except OSError as exc:
            raise VaultError(f"Could not initialise vault at {target_path}: {exc}") from exc
        return cls(target_path)

    def read_anchor(self) -> str:
        """Read the Agape anchor; no write API accepts the anchors folder."""
        return self.read_text(ANCHOR_PATH)

    def read_text(self, relative: str | Path) -> str:
        """Read a UTF-8 file inside the vault."""
        path = self._confine(relative)
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise VaultError(f"Could not read vault file {relative!r}: {exc}") from exc

    def list_notes(self, directory: str | Path = "") -> list[str]:
        """List Markdown files under a vault directory as vault-relative POSIX paths."""
        text = str(directory).replace("\\", "/")
        base = self.root if text in ("", ".") else self._confine(directory)
        if not base.is_dir():
            raise VaultError(f"Vault directory not found: {directory!r}")
        notes: list[str] = []
        for path in base.rglob("*.md"):
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                continue
            if resolved.is_relative_to(self.root) and resolved.is_file():
                notes.append(path.relative_to(self.root).as_posix())
        return sorted(notes)

    def write_note(self, relative: str | Path, content: str) -> Path:
        """Write a note or plan inside the vault, never into the anchors folder."""
        target = self._confine(relative)
        if target.is_relative_to(self._anchors_dir):
            raise VaultPathError(f"Cannot write inside the anchors folder: {relative!r}")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target = self._confine(relative)
            if target.is_relative_to(self._anchors_dir):
                raise VaultPathError(
                    f"Cannot write inside the anchors folder: {relative!r}"
                )
            target.write_text(content, encoding="utf-8", newline="\n")
        except VaultPathError:
            raise
        except OSError as exc:
            raise VaultError(f"Could not write vault note {relative!r}: {exc}") from exc
        return target

    def _confine(self, relative: str | Path) -> Path:
        text = str(relative).replace("\\", "/")
        if not text or "\x00" in text:
            raise VaultPathError(f"Invalid vault-relative path: {relative!r}")
        windows = PureWindowsPath(text)
        if windows.drive or windows.root or text.startswith("/"):
            raise VaultPathError(f"Vault path must be relative: {relative!r}")
        parts = [p for p in PurePosixPath(text).parts if p not in ("", ".")]
        if not parts or any(part == ".." for part in parts):
            raise VaultPathError(f"Vault path escapes or is empty: {relative!r}")
        try:
            resolved = self.root.joinpath(*parts).resolve()
        except (OSError, RuntimeError) as exc:
            raise VaultPathError(f"Cannot resolve vault path {relative!r}: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            raise VaultPathError(f"Vault path escapes the vault: {relative!r}")
        if resolved == self.root:
            raise VaultPathError(f"Vault path must name a file: {relative!r}")
        return resolved
