"""Idempotent runtime installers and uninstallers for Antigravity, Claude Code, and Codex."""

from thin_orch.installers.antigravity import AntigravityInstaller
from thin_orch.installers.claude_code import ClaudeCodeInstaller
from thin_orch.installers.codex import CodexInstaller

INSTALLERS = {
    "antigravity": AntigravityInstaller,
    "claude_code": ClaudeCodeInstaller,
    "claude": ClaudeCodeInstaller,
    "codex": CodexInstaller,
}


def get_installers(targets: list[str] | None = None):
    """Instantiate selected installers (defaults to all three runtimes)."""
    keys = targets or ["antigravity", "claude_code", "codex"]
    out = []
    for raw in keys:
        k = raw.strip().lower().replace("-", "_")
        if k == "all":
            return [AntigravityInstaller(), ClaudeCodeInstaller(), CodexInstaller()]
        cls = INSTALLERS.get(k)
        if cls is None:
            raise ValueError(f"Unknown runtime: {raw}")
        out.append(cls())
    return out
