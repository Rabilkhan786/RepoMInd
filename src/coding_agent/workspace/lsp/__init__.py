"""Multi-language LSP client and debounced file watcher."""

from coding_agent.workspace.lsp.client import (
    DEFAULT_LANGUAGE_SERVERS,
    LanguageServerSpec,
    LspClient,
    LspError,
    LspUnavailableError,
    char_offset_to_utf16,
    path_to_uri,
    uri_to_path,
)
from coding_agent.workspace.lsp.watcher import WorkspaceWatcher

__all__ = [
    "DEFAULT_LANGUAGE_SERVERS",
    "LanguageServerSpec",
    "LspClient",
    "LspError",
    "LspUnavailableError",
    "WorkspaceWatcher",
    "char_offset_to_utf16",
    "path_to_uri",
    "uri_to_path",
]
