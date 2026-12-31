"""Deterministic permission policy and canonical tool-argument fingerprinting.

Enforces ``deny`` > ``ask`` > ``allow`` precedence and mode restrictions
outside model prompts. Approving a tool call never bypasses path containment
or hard policy denials.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from coding_agent.config.schema import DEFAULT_DENY_GLOBS, AgentMode, PermissionsConfig

PolicyDecision = Literal["allow", "ask", "deny"]

DEFAULT_IGNORED_DIRS: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules")

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "ls",
        "glob",
        "grep",
        "read_file",
        "read_tool_output",
        "get_workspace_info",
        "get_diagnostics",
        "find_definition",
        "find_references",
        "task",
        "ask_user",
        "web_search",
        "web_fetch",
        "sourcegraph",
    }
)
PLAN_EXTRA_TOOLS: frozenset[str] = frozenset({"write_todos"})
MUTATING_FILE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "apply_patch"})
COMMAND_TOOLS: frozenset[str] = frozenset({"run_command"})
DISALLOWED_SHELL_EXECUTABLES: frozenset[str] = frozenset(
    {"sh", "bash", "zsh", "cmd", "powershell", "pwsh"}
)
DISALLOWED_COMMAND_LAUNCHERS: frozenset[str] = frozenset(
    {"env", "xargs", "nohup", "sudo", "timeout", "stdbuf", "exec", "setsid", "nice"}
)

MODE_ALLOWLISTS: dict[AgentMode, frozenset[str]] = {
    "ask": READ_ONLY_TOOLS,
    "plan": READ_ONLY_TOOLS | PLAN_EXTRA_TOOLS,
    "build": READ_ONLY_TOOLS | PLAN_EXTRA_TOOLS | MUTATING_FILE_TOOLS | COMMAND_TOOLS,
}

_SENSITIVE_ARG_KEYS: frozenset[str] = frozenset(
    {
        "apikey",
        "accesstoken",
        "token",
        "secret",
        "password",
        "authorization",
        "auth",
        "bearer",
        "key",
        "sig",
        "signature",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
        r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----|[\s\S]*)"
    ),
    re.compile(r"(?i)\bbearer\s+(?=[A-Za-z0-9._~+/=-]*[0-9._~+/=-])[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(
        r"(?i)(?:api[_-]?key|secret|password|token)"
        r"(?:[_-]?(?:key|secret|token|id|value|base|access|auth|hash|pass|phrase))*"
        r"['\"]?\s*[:=]\s*['\"]?[^\s'\"]{8,}"
    ),
)


class PermissionError(RuntimeError):
    """Raised when a tool operation violates policy or approval binding."""


@dataclass(frozen=True)
class PolicyEvaluation:
    """Result of evaluating one proposed tool operation against policy."""

    decision: PolicyDecision
    reason: str
    arguments_hash: str


def compute_arguments_hash(arguments: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint of canonical arguments."""
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def contains_secret(text: str) -> bool:
    """Return True if ``text`` matches a common credential or private-key pattern."""
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    """Replace recognized secret-like substrings with ``[REDACTED]``."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def is_restricted_path(
    rel_path: str,
    *,
    deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
) -> str | None:
    """Return a denial reason if a workspace-relative path hits ignored or denied rules.

    Matching is explicitly case-folded so sensitive filenames such as ``.ENV``
    or ``PRIVATE.KEY`` are denied consistently on Linux, macOS, and Windows.
    """
    posix = rel_path.replace("\\", "/").lstrip("/")
    if not posix:
        return None
    parts = PurePosixPath(posix).parts
    ignored_lower = {item.lower() for item in ignored_dirs}
    if any(part.lower() in ignored_lower for part in parts):
        return f"Access to ignored directory denied: '{posix}'."

    posix_lower = posix.lower()
    name_lower = PurePosixPath(posix).name.lower()
    for pattern in deny_globs:
        norm = pattern.replace("\\", "/").lower()
        if fnmatch.fnmatchcase(posix_lower, norm) or fnmatch.fnmatchcase(name_lower, norm):
            return f"Access to sensitive file denied by policy: '{posix}'."
        if norm.startswith("**/") and fnmatch.fnmatchcase(posix_lower, norm[3:]):
            return f"Access to sensitive file denied by policy: '{posix}'."
    return None


def _is_sensitive_key(key: str) -> bool:
    """Return True when a normalized key (ignoring case, '_', '-') looks sensitive."""
    normalized = key.lower().replace("_", "").replace("-", "")
    return normalized in _SENSITIVE_ARG_KEYS


def _redact_url_secrets(value: str) -> str:
    """Redact embedded credentials and sensitive query parameters in HTTP(S) URLs."""
    if not value.lstrip().lower().startswith(("http://", "https://")):
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    netloc = parts.netloc
    if "@" in netloc:
        netloc = f"[REDACTED]@{netloc.rsplit('@', 1)[1]}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        redacted_pairs = [(k, "[REDACTED]" if _is_sensitive_key(k) else v) for k, v in pairs]
        query = urlencode(redacted_pairs, safe="[]")
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def _sanitize_value(value: Any) -> Any:
    """Recursively redact sensitive keys and URL query secrets in nested values."""
    if isinstance(value, str):
        return _redact_url_secrets(value)
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if _is_sensitive_key(str(k)) else _sanitize_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item) for item in value)
    return value


def sanitize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Redact common secret-like keys and URL secrets recursively."""
    result: dict[str, Any] = _sanitize_value(arguments)
    return result


class PermissionPolicy:
    """Authoritative deterministic policy evaluator for agent tool calls."""

    def __init__(
        self,
        config: PermissionsConfig,
        *,
        ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    ) -> None:
        """Bind policy evaluator to validated non-secret ``PermissionsConfig``."""
        self.config = config
        self.ignored_dirs = ignored_dirs

    def evaluate(
        self,
        *,
        mode: AgentMode,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> PolicyEvaluation:
        """Return ``allow``, ``ask``, or ``deny`` with exact argument fingerprint.

        Precedence: hard denials (mode violations, restricted paths, traversal)
        always beat ``ask`` and ``allow``.
        """
        args_hash = compute_arguments_hash(arguments)

        if tool_name not in MODE_ALLOWLISTS[mode]:
            return PolicyEvaluation(
                decision="deny",
                reason=f"Tool '{tool_name}' is not permitted in '{mode}' mode.",
                arguments_hash=args_hash,
            )

        if tool_name in MUTATING_FILE_TOOLS:
            raw_path = arguments.get("relative_path") or arguments.get("path")
            if isinstance(raw_path, str):
                normalized = raw_path.replace("\\", "/").strip()
                if ".." in PurePosixPath(normalized).parts:
                    return PolicyEvaluation(
                        decision="deny",
                        reason=f"Path traversal denied: '{raw_path}'.",
                        arguments_hash=args_hash,
                    )
                restricted = is_restricted_path(
                    normalized,
                    deny_globs=self.config.deny_globs,
                    ignored_dirs=self.ignored_dirs,
                )
                if restricted is not None:
                    return PolicyEvaluation(
                        decision="deny",
                        reason=restricted,
                        arguments_hash=args_hash,
                    )
            return PolicyEvaluation(
                decision=self.config.edit_policy,
                reason=f"File mutation policy is '{self.config.edit_policy}'.",
                arguments_hash=args_hash,
            )

        if tool_name in COMMAND_TOOLS:
            action = str(arguments.get("action") or "run").strip().lower()
            if self.config.command_policy == "deny":
                return PolicyEvaluation(
                    decision="deny",
                    reason="Command execution policy is 'deny'.",
                    arguments_hash=args_hash,
                )
            if action in {"status", "stop"}:
                return PolicyEvaluation(
                    decision="allow",
                    reason=f"Managed process action '{action}' is scoped to session ownership.",
                    arguments_hash=args_hash,
                )
            raw_cmd = arguments.get("command")
            stem = ""
            if isinstance(raw_cmd, (list, tuple)) and raw_cmd:
                exe_name = PurePosixPath(str(raw_cmd[0]).replace("\\", "/")).name.lower()
                stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
            if stem in DISALLOWED_SHELL_EXECUTABLES or stem in DISALLOWED_COMMAND_LAUNCHERS:
                return PolicyEvaluation(
                    decision="deny",
                    reason=(
                        f"Shell executable '{stem}' is disallowed; pass a direct executable array."
                    ),
                    arguments_hash=args_hash,
                )
            if self.config.command_policy == "deny":
                return PolicyEvaluation(
                    decision="deny",
                    reason="Command execution policy is 'deny'.",
                    arguments_hash=args_hash,
                )
            allowed_stems = (
                {
                    (e.lower()[:-4] if e.lower().endswith(".exe") else e.lower())
                    for item in self.config.allowed_executables
                    if item.strip()
                    for e in (PurePosixPath(item.replace("\\", "/")).name,)
                }
                - DISALLOWED_SHELL_EXECUTABLES
                - DISALLOWED_COMMAND_LAUNCHERS
            )
            if stem and stem not in allowed_stems:
                return PolicyEvaluation(
                    decision="ask",
                    reason=(
                        f"Executable '{stem}' is outside the pre-approved allowlist; "
                        "explicit developer approval is required."
                    ),
                    arguments_hash=args_hash,
                )
            return PolicyEvaluation(
                decision=self.config.command_policy,
                reason=f"Command execution policy is '{self.config.command_policy}'.",
                arguments_hash=args_hash,
            )

        return PolicyEvaluation(
            decision="allow",
            reason=f"Tool '{tool_name}' is allowed in '{mode}' mode.",
            arguments_hash=args_hash,
        )

    def revalidate(
        self,
        *,
        mode: AgentMode,
        tool_name: str,
        arguments: dict[str, Any],
        expected_arguments_hash: str,
        developer_decision: str | None,
    ) -> PolicyEvaluation:
        """Revalidate exact argument binding and current policy before execution.

        Raises
        ------
        PermissionError
            If arguments changed, policy now denies the action, or approval is missing.
        """
        current = self.evaluate(mode=mode, tool_name=tool_name, arguments=arguments)
        if current.arguments_hash != expected_arguments_hash:
            raise PermissionError(
                f"Argument fingerprint mismatch for '{tool_name}'; "
                "changed arguments require a fresh proposal and approval."
            )
        if current.decision == "deny":
            raise PermissionError(f"Operation denied by current policy: {current.reason}")
        if current.decision == "ask" and developer_decision != "approve":
            raise PermissionError(f"Operation '{tool_name}' requires explicit developer approval.")
        return current
