"""The Streamlit page, run headless with a scripted model."""
import pytest
from conftest import ROOT, ScriptedLLM

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import docpilot.embeddings as embeddings  # noqa: E402
import docpilot.llm as llm  # noqa: E402
from docpilot.ingest import Chunk  # noqa: E402


@pytest.fixture
def page(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "FastEmbedEmbedder", lambda _: embeddings.HashEmbedder())
    monkeypatch.setattr(llm, "get_llm", lambda _: ScriptedLLM())
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.delenv("SHARED_DOCS", raising=False)
    monkeypatch.chdir(tmp_path)

    def open_page():
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        assert not at.exception
        return at
    return open_page


def test_one_visitor_cannot_see_another_visitors_document(page):
    first, second = page(), page()
    first.session_state["pilot"][0].store.add([Chunk("Salary list: Asha 1,000", "private.pdf", 1, 0)])
    first.run()
    second.run()
    assert any("private.pdf" in m.value for m in first.sidebar.markdown)
    assert not any("private.pdf" in m.value for m in second.sidebar.markdown)
    assert "private.pdf" not in second.session_state["pilot"][0].store.sources()


def test_an_example_question_gets_an_answer_and_the_buttons_go_away(page):
    at = page()
    assert len(at.button) == 3
    at.button[0].click().run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    at.run()
    assert not at.button


def test_shared_mode_uses_the_index_on_disk(page, monkeypatch, tmp_path):
    monkeypatch.setenv("SHARED_DOCS", "1")
    at = page()
    assert "pilot" not in at.session_state
    assert (tmp_path / "qdrant").exists()
    assert any("shares these documents" in c.value for c in at.sidebar.caption)
