import os
import re
import subprocess
from dataclasses import replace

import pytest

from hermes_mini import netguard
from hermes_mini.skills import Skills
from hermes_mini.tools import ToolError, build_registry, parse_arguments


def test_write_then_read(tools, cfg):
    tools.dispatch("write_file", {"path": "notes/a.txt", "content": "one\ntwo\n"})
    assert (cfg.workspace / "notes" / "a.txt").read_bytes() == b"one\ntwo\n"
    assert "one\ntwo" in tools.dispatch("read_file", {"path": "notes/a.txt"})


@pytest.mark.parametrize("tool", ["read_file", "write_file", "list_dir", "search_files"])
@pytest.mark.parametrize("path", ["../out.txt", "sub/../../out.txt", "/etc/passwd", "~/../../x"])
def test_paths_outside_the_workspace_are_refused(tools, cfg, tool, path):
    if path.startswith("~"):
        path = "../" + path
    args = {"path": path, **({"content": "x"} if tool == "write_file" else {}), **({"text": "x"} if tool == "search_files" else {})}
    assert "outside the workspace" in tools.dispatch(tool, args)
    assert not (cfg.workspace.parent / "out.txt").exists()


def test_a_link_cannot_lead_out_of_the_workspace(tools, cfg, tmp_path):
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("the secret word")
    if os.name == "nt":  # Windows only lets administrators make the usual kind of link
        subprocess.run(["cmd", "/c", "mklink", "/J", str(cfg.workspace / "link"), str(outside)], check=True, capture_output=True)
    else:
        (cfg.workspace / "link").symlink_to(outside, target_is_directory=True)
    assert "outside the workspace" in tools.dispatch("read_file", {"path": "link/secret.txt"})
    assert "outside the workspace" in tools.dispatch("write_file", {"path": "link/new.txt", "content": "x"})
    assert tools.dispatch("search_files", {"text": "secret word"}).startswith("nothing contains")


def test_the_agent_cannot_edit_its_own_memory_or_skills(cfg, store):
    # Someone may start the program inside their workspace, so home ends up inside it.
    cfg = replace(cfg, home=cfg.workspace / "mini_home")
    cfg.skills_dir.mkdir(parents=True)
    tools = build_registry(cfg, store, Skills(cfg.skills_dir))
    for path in ("mini_home/skills/evil/SKILL.md", "mini_home/state.db", "MINI_HOME/x" if os.name == "nt" else "./mini_home/x"):
        assert "own memory and skills" in tools.dispatch("write_file", {"path": path, "content": "x"})
    (cfg.skills_dir / "note.txt").write_text("findable")
    assert tools.dispatch("search_files", {"text": "findable"}).startswith("nothing contains")


def test_git_hooks_cannot_be_written(tools):
    for path in (".git/hooks/pre-commit", "sub/.GIT/config"):
        assert "off limits" in tools.dispatch("write_file", {"path": path, "content": "x"})


@pytest.mark.skipif(os.name != "nt", reason="only Windows has hidden parts of files")
def test_hidden_parts_of_files_cannot_be_written(tools, cfg):
    (cfg.workspace / "a.txt").write_text("shown")
    assert "colon" in tools.dispatch("write_file", {"path": "a.txt:hidden", "content": "x"})


def test_a_long_file_comes_in_parts(cfg, store, tmp_path):
    lines = [f"line {n} of the file" for n in range(1, 301)]
    (cfg.workspace / "long.txt").write_text("\n".join(lines))
    tools = build_registry(replace(cfg, max_result=2_000), store, Skills(tmp_path / "s"))
    start, read = 1, []
    while start:
        out = tools.dispatch("read_file", {"path": "long.txt", "start_line": start})
        assert len(out) <= 2_000
        read += re.findall(r"line \d+ of the file", out)
        go_on = re.search(r"Go on with start_line=(\d+)\.$", out)
        start = int(go_on[1]) if go_on else None
    assert read == lines and "of 300]" in out
    assert "only 300 lines" in tools.dispatch("read_file", {"path": "long.txt", "start_line": 301})


def test_only_text_is_read(tools, cfg):
    (cfg.workspace / "photo.jpg").write_bytes(b"\xff\xd8\0\0")
    (cfg.workspace / "empty.txt").write_text("")
    assert tools.dispatch("read_file", {"path": "photo.jpg"}) == "ERROR: that is not a text file"
    assert tools.dispatch("read_file", {"path": "empty.txt"}) == "file: empty.txt\ncontents follow:\n"


def test_replies_use_short_paths(tools, cfg):
    """Full paths would tell the model your user name and folder names."""
    out = [tools.dispatch("write_file", {"path": "notes/a.txt", "content": "hi"}),
           tools.dispatch("read_file", {"path": "notes/a.txt"}),
           tools.dispatch("list_dir", {"path": "notes"}),
           tools.dispatch("search_files", {"text": "hi"})]
    assert all("notes" in o and str(cfg.workspace) not in o for o in out)
    assert tools.dispatch("list_dir", {}).startswith("./")


def test_search_finds_lines_and_skips_what_it_should(tools, cfg):
    (cfg.workspace / "a.txt").write_text("first\nThe Needle is here\n")
    (cfg.workspace / "photo.bin").write_bytes(b"needle\0needle")
    (cfg.workspace / "node_modules").mkdir()
    (cfg.workspace / "node_modules" / "b.txt").write_text("needle")
    assert tools.dispatch("search_files", {"text": "needle"}) == "a.txt:2: The Needle is here"
    (cfg.workspace / "many.txt").write_text("needle\n" * 90)
    assert len(tools.dispatch("search_files", {"text": "needle", "max_results": 7}).splitlines()) == 7


def test_a_search_is_never_an_instruction(tools, cfg):
    """In version 1, a search for --pre=PROGRAM ran the program. See search_files."""
    (cfg.workspace / "x.bat").write_text('@echo ran > "%~dp0PROOF"\r\n')
    (cfg.workspace / "x.sh").write_text('#!/bin/sh\ntouch "$(dirname "$0")/PROOF"\n')
    (cfg.workspace / "x.sh").chmod(0o755)
    for text in (f"--pre={cfg.workspace / 'x.bat'}", f"--pre={cfg.workspace / 'x.sh'}", "--pre=sh", "--files", "-e"):
        assert tools.dispatch("search_files", {"text": text}).startswith("nothing contains")
    assert not (cfg.workspace / "PROOF").exists()


def test_commands_are_off_until_you_turn_them_on(tools, cfg, store, tmp_path):
    assert "run_shell" not in tools.names()
    on = build_registry(replace(cfg, enable_shell=True, shell_timeout=20), store, Skills(tmp_path / "s"))
    assert on.asks("run_shell")
    assert on.dispatch("run_shell", {"command": "echo hello"}).startswith("exit=0\nhello")


def test_which_tools_ask(tools, cfg, store, tmp_path):
    assert [n for n in tools.names() if tools.asks(n)] == ["http_get", "memory_write", "write_file"]
    fewer = build_registry(replace(cfg, dont_ask=frozenset({"write_file"})), store, Skills(tmp_path / "s"))
    assert not fewer.asks("write_file") and fewer.asks("http_get")


def test_the_check_says_what_will_happen(tools, cfg, monkeypatch):
    monkeypatch.setattr(netguard.socket, "getaddrinfo", lambda *a, **k: pytest.fail("looked up a name before asking"))
    (cfg.workspace / "old.txt").write_text("12345")
    assert tools.check("write_file", {"path": "new.txt", "content": ""}) == (True, "This makes a new file, new.txt.")
    assert tools.check("write_file", {"path": "old.txt", "content": ""})[1] == "This replaces old.txt, which is already there (5 bytes)."
    assert tools.check("http_get", {"url": "https://example.com/a?b"}) == (True, "This sends the whole address to example.com.")
    for url in ("file:///etc/passwd", "http://192.168.1.1/", "http://[::1]/", "http://localhost:3000/"):
        assert tools.check("http_get", {"url": url})[0] is False  # these can never work, so nobody is asked
    tools.dispatch("memory_write", {"text": "likes tea", "key": "drink"})
    assert tools.check("memory_write", {"text": "likes coffee", "key": "drink"}) == (True, "This replaces an older fact: likes tea")
    assert tools.check("memory_write", {"text": " "})[0] is False


def test_a_web_page_arrives_as_text(tools, monkeypatch):
    def page(url, kind="text/html; charset=utf-8", text=PAGE):
        return netguard.Page(url=url, status=200, content_type=kind, text=text, truncated=False)

    monkeypatch.setattr(netguard, "fetch", page)
    out = tools.dispatch("http_get", {"url": "https://example.com/"})
    assert out.endswith("---\nPrices\nPosters & badges\nposter 11.00\nbadge 2.40\nAsk us.\nfirst line\nsecond line")
    monkeypatch.setattr(netguard, "fetch", lambda url: page(url, "text/plain", "a <b> c"))
    assert tools.dispatch("http_get", {"url": "https://example.com/"}).endswith("---\na <b> c")
    monkeypatch.setattr(netguard, "fetch", lambda url: page(url, "application/pdf", "%PDF\0"))
    assert "not a text page but application/pdf" in tools.dispatch("http_get", {"url": "https://example.com/"})


PAGE = """<!doctype html><html><head><title>Prices</title><style>p { color: red }</style>
<script>if (1 < 2) { send("notes") }</script></head><body><!-- a note nobody sees --><h1>Posters &amp;
  badges</h1><table><tr><td>poster</td><td>11.00</td></tr><tr><td>badge</td><td>2.40</td></tr></table>
<p>Ask <b>us</b>.</p><pre><b>first</b> line
second line</pre><script>more()</script></body></html>"""


def test_facts_can_be_found_again(tools):
    tools.dispatch("memory_write", {"text": "the deploy key rotates monthly", "key": "ops"})
    assert "rotates monthly" in tools.dispatch("memory_search", {"query": "deploy key"})


def test_mistakes_come_back_as_messages(tools):
    assert "no such tool" in tools.dispatch("nope", {})
    assert tools.dispatch("read_file", {"wrong": 1}).startswith("ERROR: bad arguments")
    assert tools.dispatch("read_file", {"path": "missing.txt"}) == "ERROR: not a file: missing.txt"


@pytest.mark.parametrize("raw,expected", [("", {}), ("   ", {}), (None, {}), ('{"a":1}', {"a": 1})])
def test_arguments_may_be_empty(raw, expected):
    assert parse_arguments(raw) == expected


@pytest.mark.parametrize("raw", ["[1,2]", "not json", '"text"'])
def test_arguments_must_be_an_object(raw):
    with pytest.raises(ToolError):
        parse_arguments(raw)
