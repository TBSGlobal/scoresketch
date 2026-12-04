"""Smoke test: synthesize a short piano-like C major scale and check Basic Pitch hears it.
Run:  python -m pytest -q tests  (needs the server requirements installed)
"""
import os, tempfile
import numpy as np
import soundfile as sf
from server import pipeline


def _scale(path, sr=44100):
    notes = [60, 62, 64, 65, 67, 69, 71, 72]
    out = []
    for m in notes:
        f = 440 * 2 ** ((m - 69) / 12)
        t = np.arange(int(0.45 * sr)) / sr
        env = np.exp(-3 * t)
        out.append(sum(a * np.sin(2 * np.pi * f * k * t) for k, a in [(1, 1), (2, .4), (3, .2)]) * env * .3)
        out.append(np.zeros(int(.05 * sr)))
    sf.write(path, np.concatenate(out).astype(np.float32), sr)
    return notes


def test_melody_scale():
    fd, p = tempfile.mkstemp(suffix=".wav"); os.close(fd)
    try:
        expected = _scale(p)
        r = pipeline.transcribe(p, "melody")
        got = [n[2] for n in r["parts"][0]["notes"]]
        hit = sum(1 for m in expected if m in got)
        assert hit >= 6, got
    finally:
        os.unlink(p)


def test_monophonic_keeps_top():
    line = pipeline.monophonic([[0, 1, 60, .8], [0, 1, 64, .8], [1, 2, 62, .8]])
    assert [n[2] for n in line] == [64, 62]
