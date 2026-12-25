import pytest

from hermes_mini.skills import Skills, parse_frontmatter


def test_a_saved_chat_comes_back_in_the_format_the_model_expects(store):
    sid = store.create_session("t")
    store.add_message(sid, "user", "hello")
    store.add_message(sid, "assistant", "", tool_calls=[
        {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}])
    store.add_message(sid, "tool", "ok", tool_call_id="c1", name="list_dir")

    history = store.history(sid)
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert history[1]["content"] is None  # a turn with only tool calls must not send ""
    assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == "c1"


def test_search_covers_every_chat(store):
    a, b = store.create_session("a"), store.create_session("b")
    store.add_message(a, "user", "the capybara situation is under control")
    store.add_message(b, "user", "unrelated chatter")
    assert [h["session_id"] for h in store.search_messages("capybara")] == [a]


@pytest.mark.parametrize("query", ["c++", 'quote " mark', "star*", "a:b", "-dash", "()"])
def test_punctuation_in_a_search_is_not_read_as_search_syntax(store, query):
    store.add_message(store.create_session("s"), "user", "harmless content")
    assert store.search_messages(query) == store.search_memories(query) == []


def test_a_fact_with_the_same_key_is_replaced(store):
    first = store.write_memory("prefers tabs", key="style")
    store.write_memory("something else")
    assert store.write_memory("prefers spaces", key="style") == first
    assert store.memory_with_key("style") == "prefers spaces"
    assert len(store.recent_memories()) == 2


def test_deleting_a_chat_removes_its_messages(store):
    sid = store.create_session("doomed")
    store.add_message(sid, "user", "ephemeral")
    store.delete_session(sid)
    assert store.stats()["messages"] == 0
    assert store.search_messages("ephemeral") == []


def test_a_skill_file_is_split_into_details_and_text():
    details, body = parse_frontmatter("---\nname: x\ndescription: y\n---\n# Heading\ntext\n")
    assert details == {"name": "x", "description": "y"}
    assert body.startswith("# Heading")
    assert parse_frontmatter("# just markdown") == ({}, "# just markdown")


def test_skills_are_listed_and_read_on_demand(tmp_path):
    for name, text in {"demo": "---\nname: demo\ndescription: does a thing\n---\nFull text.\n", "bare": "No details."}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "SKILL.md").write_text(text, encoding="utf-8")
    skills = Skills(tmp_path)
    assert [(s["name"], s["description"]) for s in skills.list()] == [("bare", "(no description)"), ("demo", "does a thing")]
    assert "Full text" in skills.body("DEMO")
    assert skills.body("missing") is None


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_a_skill_from_any_editor(tmp_path, encoding):
    (tmp_path / "SKILL.md").write_text("---\nname: menu\ndescription: for the café\n---\nCrème brûlée.\n", encoding=encoding)
    skill, = Skills(tmp_path).list()
    assert skill["name"] == "menu" and skill["description"].startswith("for the caf")
