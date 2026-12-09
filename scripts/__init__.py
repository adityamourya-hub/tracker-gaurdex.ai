"""CLI script package with automatic src-layout import path resolution."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    """Ensure the repository's ``src`` directory is present on ``sys.path``.

    Allows all CLI modules to run directly via ``python -m scripts.<name>``
    from the repository root even if the package was not editable-installed.

    Returns:
        None. Inserts ``<repo_root>/src`` at index 0 of ``sys.path`` if absent.
    """
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


_ensure_src_on_path()
