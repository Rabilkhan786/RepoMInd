"""Terminal interface components: Rich chat rendering and safe session switching."""

from coding_agent.terminal.chat import (
    render_diff,
    render_recovery_report,
    render_status_panel,
    render_todos,
    render_tool_event,
)
from coding_agent.terminal.session_switcher import (
    RecoveryReport,
    SessionSwitcher,
    SessionSwitchError,
)

__all__ = [
    "RecoveryReport",
    "SessionSwitchError",
    "SessionSwitcher",
    "render_diff",
    "render_recovery_report",
    "render_status_panel",
    "render_todos",
    "render_tool_event",
]
