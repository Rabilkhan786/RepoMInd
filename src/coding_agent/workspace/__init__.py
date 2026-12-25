"""Workspace intelligence: guarded filesystem tools and read-only Git inspection."""

from coding_agent.workspace.changes import GitInspectionError, GitSnapshot, git_diff, git_status
from coding_agent.workspace.tools.filesystem import (
    GuardedWorkspaceBackend,
    build_workspace_backend,
)

__all__ = [
    "GitInspectionError",
    "GitSnapshot",
    "GuardedWorkspaceBackend",
    "build_workspace_backend",
    "git_diff",
    "git_status",
]
