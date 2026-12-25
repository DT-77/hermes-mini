import pytest

from hermes_mini.config import Config


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for name in ("API_KEY", "BASE_URL", "MODEL", "DONT_ASK", "ENABLE_SHELL", "HOME", "WORKSPACE"):
        monkeypatch.delenv(f"HERMES_MINI_{name}", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("base_url,sent", [
    ("https://api.openai.com/v1", True),
    ("https://openrouter.ai/api/v1", False),
    ("https://api.openai.com.example.net/v1", False),
    ("https://example.net/api.openai.com", False),
    ("http://api.openai.com/v1", False),  # not encrypted
    ("http://127.0.0.1:11434/v1", False),
])
def test_an_openai_key_only_goes_to_openai(monkeypatch, base_url, sent):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    monkeypatch.setenv("HERMES_MINI_BASE_URL", base_url)
    assert (Config.from_env().api_key == "test-value") is sent


def test_a_key_meant_for_this_program_is_used(monkeypatch):
    monkeypatch.setenv("HERMES_MINI_API_KEY", "test-value")
    monkeypatch.setenv("HERMES_MINI_BASE_URL", "https://openrouter.ai/api/v1")
    assert Config.from_env().api_key == "test-value"


def test_it_starts_careful():
    cfg = Config.from_env()
    assert not cfg.enable_shell and not cfg.dont_ask
    assert cfg.workspace.is_dir() and cfg.workspace not in cfg.home.parents


def test_commands_can_never_skip_the_question(monkeypatch):
    monkeypatch.setenv("HERMES_MINI_DONT_ASK", "write_file, http_get")
    assert Config.from_env().dont_ask == {"write_file", "http_get"}
    monkeypatch.setenv("HERMES_MINI_DONT_ASK", "write_file,run_shell")
    with pytest.raises(ValueError, match="run_shell"):
        Config.from_env()
