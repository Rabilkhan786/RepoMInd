"""Debounced workspace file watcher for LSP document synchronization."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from watchfiles import awatch

logger = logging.getLogger(__name__)

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__", "node_modules"})

ChangeCallback = Callable[[list[Path]], Awaitable[None]]


class WorkspaceWatcher:
    """Monitors a workspace directory using ``watchfiles`` and notifies callbacks."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        on_changes: ChangeCallback,
        debounce_ms: int = 200,
        ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    ) -> None:
        """Initialize the debounced watcher without starting its background task."""
        self.workspace_root = workspace_root.resolve(strict=True)
        self.on_changes = on_changes
        self.debounce_ms = debounce_ms
        self.ignored_dirs = ignored_dirs
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def _is_ignored(self, path: Path) -> bool:
        """Return True if any workspace-relative segment belongs to an ignored directory."""
        resolved = path.resolve(strict=False)
        try:
            rel = resolved.relative_to(self.workspace_root)
        except ValueError:
            return True
        return any(part in self.ignored_dirs for part in rel.parts)

    async def start(self) -> None:
        """Start watching workspace changes in a managed asyncio task."""
        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._watch_loop())

    async def _watch_loop(self) -> None:
        """Yield debounced batches of non-ignored changed file paths."""
        async for changes in awatch(
            self.workspace_root,
            debounce=self.debounce_ms,
            stop_event=self._stop_event,
            step=50,
        ):
            paths = sorted(
                {
                    Path(raw_path).resolve(strict=False)
                    for _change_type, raw_path in changes
                    if not self._is_ignored(Path(raw_path))
                }
            )
            if paths:
                try:
                    await self.on_changes(paths)
                except Exception:
                    logger.exception("WorkspaceWatcher callback failed for %d path(s).", len(paths))

    async def stop(self) -> None:
        """Signal the watcher to stop and await clean task shutdown (idempotent)."""
        if self._task is None:
            return
        self._stop_event.set()
        try:
            await asyncio.wait_for(self._task, timeout=2.0)
        except TimeoutError:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        finally:
            self._task = None
