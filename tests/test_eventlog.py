import json

import numpy as np
import soundfile as sf

from app.audio import MIC_SR, OUT_SR
from app.eventlog import EventLog


def test_lazy_recordings_dir_and_clean_flush_on_close():
    log = EventLog("evtest")
    assert not log.rec_dir.exists()
    log.log("hello", x=1)
    log.close()

    assert not log.rec_dir.exists()  # no audio was written
    lines = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["ev"] == "hello" and lines[0]["x"] == 1


def test_mic_and_turn_wav_written_and_closed():
    log = EventLog("wavtest")
    pcm = np.arange(160, dtype="<i2")
    log.mic_write(pcm)
    wav_path = log.save_wav("turn_001_tts.wav", np.zeros(240, dtype=np.float32), OUT_SR)
    log.close()

    mic_data, mic_sr = sf.read(log.rec_dir / "mic.wav", dtype="int16")
    assert mic_sr == MIC_SR and np.array_equal(mic_data, pcm)

    tts_data, tts_sr = sf.read(wav_path, dtype="float32")
    assert tts_sr == OUT_SR and len(tts_data) == 240
