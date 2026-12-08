"""Runtime hook adapters for Antigravity, Claude Code, and OpenAI Codex."""

from thin_orch.adapters.antigravity import AntigravityAdapter
from thin_orch.adapters.claude_code import ClaudeCodeAdapter
from thin_orch.adapters.codex import CodexAdapter

ADAPTERS = {
    "antigravity": AntigravityAdapter,
    "claude_code": ClaudeCodeAdapter,
    "claude": ClaudeCodeAdapter,
    "codex": CodexAdapter,
}


def get_adapter(runtime: str):
    """Instantiate adapter for runtime ('antigravity' | 'claude_code' | 'claude' | 'codex')."""
    key = (runtime or "").strip().lower().replace("-", "_")
    cls = ADAPTERS.get(key)
    if cls is None:
        raise ValueError(f"Unsupported runtime: {runtime}")
    return cls()
