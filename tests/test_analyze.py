import json
import sys

import pytest

from scripts import analyze


def write_session(path, events):
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_analyze_modes_and_missing_session(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(analyze, "LOG_DIR", tmp_path)
    p = tmp_path / "20261210-120000_abc123.jsonl"
    write_session(
        p,
        [
            {"ts": "t", "t_ms": 100.0, "sid": "abc123", "turn": 1, "ev": "user_turn_open"},
            {
                "ts": "t",
                "t_ms": 500.0,
                "sid": "abc123",
                "turn": 1,
                "ev": "turn_summary",
                "outcome": "completed",
                "llm": {"model": "claude-haiku-5-5", "reasoning": "off"},
                "stt": {"id": "deepgram-nova-3"},
                "tts": {"id": "kokoro-82m"},
                "metrics": {"endpoint_ms": 200, "voice_to_voice_ms": 650, "underruns": 0},
            },
            {"ts": "t", "t_ms": 600.0, "sid": "abc123", "turn": 1, "ev": "vad_lag", "lag_ms": 120},
        ],
    )

    monkeypatch.setattr(sys, "argv", ["analyze.py"])
    analyze.main()
    out = capsys.readouterr().out
    assert "abc123" in out and "650" in out

    monkeypatch.setattr(sys, "argv", ["analyze.py", "--by", "stt"])
    analyze.main()
    assert "stt=deepgram-nova-3" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["analyze.py", "--session", "abc123", "--timeline", "1"])
    analyze.main()
    assert "user_turn_open" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["analyze.py", "--errors"])
    analyze.main()
    assert "vad_lag" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["analyze.py", "--session", "does-not-exist"])
    with pytest.raises(SystemExit, match="session not found"):
        analyze.main()


def test_claude_probe_skips_responses_requests(tmp_path, monkeypatch):
    from scripts import probe_ttft

    monkeypatch.setattr(probe_ttft, "LOG_DIR", tmp_path)
    messages = {"messages": [{"role": "user", "content": "say hello"}]}
    write_session(tmp_path / "older.jsonl", [{"ev": "llm_request", "turn": 1, "params": messages}])
    write_session(tmp_path / "recent.jsonl", [{"ev": "llm_request", "turn": 2, "params": {"input": []}}])
    assert probe_ttft.find_request(None, None) == messages
    with pytest.raises(SystemExit, match="Anthropic"):
        probe_ttft.find_request("recent", None)
