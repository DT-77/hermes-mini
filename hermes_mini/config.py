"""Settings, read once from environment variables.

The agent talks to any server that uses the OpenAI chat format, such as Ollama,
LM Studio, llama.cpp, OpenRouter or OpenAI. Only the address and the model name change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"

# Tools you may allow once and for all. run_shell is left out on purpose: a command
# always needs a yes.
CAN_SKIP_ASKING = frozenset({"http_get", "memory_write", "write_file"})


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip())
    except ValueError:
        return default


def _api_key(base_url: str) -> str:
    key = os.environ.get("HERMES_MINI_API_KEY", "").strip()
    if key:
        return key
    # An OpenAI key is only sent to OpenAI. Without this check, pointing the agent at
    # another company's server would hand that company your key.
    address = urlsplit(base_url)
    if address.scheme == "https" and address.hostname == "api.openai.com":
        return os.environ.get("OPENAI_API_KEY", "").strip() or "not-needed"
    return "not-needed"  # local servers ignore it, but the client insists on a value


def _dont_ask() -> frozenset[str]:
    names = {n.strip() for n in os.environ.get("HERMES_MINI_DONT_ASK", "").split(",") if n.strip()}
    wrong = names - CAN_SKIP_ASKING
    if wrong:
        raise ValueError(
            f"HERMES_MINI_DONT_ASK cannot contain {', '.join(sorted(wrong))}. "
            f"It may hold: {', '.join(sorted(CAN_SKIP_ASKING))}."
        )
    return frozenset(names)


@dataclass(frozen=True)
class Config:
    """Everything one run of the program needs to know."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str = "not-needed"
    model: str = DEFAULT_MODEL

    # home holds the agent's own database and skills. workspace is the only folder its
    # file tools may touch.
    home: Path = field(default_factory=lambda: Path.cwd() / "mini_home")
    workspace: Path = field(default_factory=lambda: Path.cwd() / "workspace")

    # A model that keeps repeating a failing call would otherwise never stop.
    max_tool_rounds: int = 8
    request_timeout: float = 300.0

    # No answer within this time counts as "no".
    approval_timeout: float = 300.0
    dont_ask: frozenset[str] = frozenset()

    # Running commands is off unless you turn it on, and even then every command asks.
    enable_shell: bool = False
    shell_timeout: float = 60.0

    # One tool result may be this many characters long. It has to leave room for the rest of the
    # chat. A page full of numbers takes one token per character, and small models have about 16,000.
    max_result: int = 12_000

    @property
    def db_path(self) -> Path:
        return self.home / "state.db"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"

    @classmethod
    def from_env(cls) -> "Config":
        home = Path(os.environ.get("HERMES_MINI_HOME") or Path.cwd() / "mini_home")
        workspace = Path(os.environ.get("HERMES_MINI_WORKSPACE") or Path.cwd() / "workspace")
        base_url = os.environ.get("HERMES_MINI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        cfg = cls(
            base_url=base_url,
            api_key=_api_key(base_url),
            model=os.environ.get("HERMES_MINI_MODEL", DEFAULT_MODEL),
            home=home.expanduser().resolve(),
            workspace=workspace.expanduser().resolve(),
            max_tool_rounds=int(_number("HERMES_MINI_MAX_TOOL_ROUNDS", 8)),
            request_timeout=_number("HERMES_MINI_TIMEOUT", 300),
            approval_timeout=_number("HERMES_MINI_APPROVAL_TIMEOUT", 300),
            dont_ask=_dont_ask(),
            enable_shell=_flag("HERMES_MINI_ENABLE_SHELL"),
            shell_timeout=_number("HERMES_MINI_SHELL_TIMEOUT", 60),
            max_result=max(1_000, int(_number("HERMES_MINI_MAX_RESULT", 12_000))),
        )
        cfg.skills_dir.mkdir(parents=True, exist_ok=True)
        cfg.workspace.mkdir(parents=True, exist_ok=True)
        return cfg
