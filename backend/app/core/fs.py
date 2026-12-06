"""Filesystem helpers shared by clone cleanup and hard delete."""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path


def _make_writable_and_retry(func, path, _exc) -> None:  # type: ignore[no-untyped-def]
    """rmtree onexc hook: git writes pack/idx files read-only, which Windows refuses to unlink."""
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


def remove_tree(path: Path, *, ignore_errors: bool = False) -> None:
    """Delete a directory tree, including read-only files (git objects on Windows).

    Symlinks are not followed (shutil.rmtree semantics). With ignore_errors=True, failures
    that remain after the read-only retry are swallowed.
    """
    try:
        shutil.rmtree(path, onexc=_make_writable_and_retry)
    except OSError:
        if not ignore_errors:
            raise
