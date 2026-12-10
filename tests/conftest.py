import pytest

from app import eventlog


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path, monkeypatch):
    """Session logs and recordings go to a temp dir; the Anthropic client needs some key."""
    monkeypatch.setattr(eventlog, "LOG_DIR", tmp_path / "sessions")
    monkeypatch.setattr(eventlog, "REC_DIR", tmp_path / "recordings")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-unused")
