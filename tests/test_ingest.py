import pytest

from docqa.ingest import chunk_text, load_corpus


def test_markdown_is_split_by_sections():
    text = "# Guide\n\nintro text\n\n## Setup\n\ninstall it\n\n## Usage\n\nrun it\n"
    chunks = chunk_text(text, "guide.md")
    assert [c.title for c in chunks] == ["Guide", "Guide > Setup", "Guide > Usage"]
    assert [c.id for c in chunks] == ["guide.md#0", "guide.md#1", "guide.md#2"]
    assert chunks[1].text == "install it"


def test_plain_text_uses_file_name_as_title():
    chunks = chunk_text("just some notes", "meeting_notes.txt")
    assert chunks[0].title == "Meeting Notes"


def test_long_sections_split_with_overlap():
    paragraphs = [f"paragraph {i} " + "x" * 300 for i in range(6)]
    chunks = chunk_text("## Long\n\n" + "\n\n".join(paragraphs), "long.md", max_chars=700)
    assert len(chunks) > 1
    assert all(len(c.text) <= 700 + 320 for c in chunks)
    # The last paragraph of one chunk is repeated at the start of the next one.
    assert chunks[0].text.split("\n\n")[-1] == chunks[1].text.split("\n\n")[0]


def test_sample_corpus(chunks):
    assert len({c.source for c in chunks}) == 8
    assert any(c.title == "Deployment Process > Rollback" for c in chunks)


def test_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="No .md"):
        load_corpus(tmp_path)


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "nope")
