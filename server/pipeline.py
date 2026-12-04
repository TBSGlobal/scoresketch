"""ScoreSketch transcription pipeline.

audio file -> (optional) Demucs stem separation -> Basic Pitch note detection per stem
-> per-part clean-up (monophonic lines for voice and bass, hand split for piano)
-> tempo and beats from librosa -> JSON the web editor can quantize and engrave.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

SR = 44100
MAX_SECONDS = int(os.environ.get("SCORESKETCH_MAX_SECONDS", "300"))

_lock = threading.Lock()
_bp_model = None
_demucs_model = None


# ---------------------------------------------------------------- audio io
def load_audio(path: str, seconds: int = MAX_SECONDS) -> np.ndarray:
    """Decode any format ffmpeg understands to float32 stereo at 44.1 kHz, shape (2, n)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-t", str(seconds),
           "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    wav = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    if wav.shape[1] < SR // 4:
        raise ValueError("The audio is too short or could not be decoded.")
    return wav


def _write_wav(mono: np.ndarray, sr: int = SR) -> str:
    import soundfile as sf
    fd, p = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(p, mono.astype(np.float32), sr)
    return p


# ---------------------------------------------------------------- models
def basic_pitch_model():
    global _bp_model
    if _bp_model is None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model
        _bp_model = Model(ICASSP_2022_MODEL_PATH)
    return _bp_model


def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def demucs_model():
    global _demucs_model
    if _demucs_model is None:
        from demucs.pretrained import get_model
        _demucs_model = get_model(os.environ.get("SCORESKETCH_DEMUCS_MODEL", "htdemucs"))
        _demucs_model.eval()
    return _demucs_model


def separate(wav: np.ndarray) -> dict[str, np.ndarray]:
    """Split a stereo mix into drums / bass / other / vocals (mono each)."""
    import torch
    from demucs.apply import apply_model

    model = demucs_model()
    t = torch.from_numpy(wav)
    ref = t.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((t - mean) / std)[None], device="cpu", split=True,
                          overlap=0.25, progress=False, num_workers=0)[0]
    out = out * std + mean
    return {name: out[i].mean(0).numpy() for i, name in enumerate(model.sources)}


# ---------------------------------------------------------------- notes
def detect_notes(mono: np.ndarray, kind: str) -> list[list[float]]:
    """Basic Pitch on one signal. Returns [[t0, t1, midi, velocity], ...]."""
    from basic_pitch.inference import predict

    cfg = {
        "melody": dict(onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=90,
                       minimum_frequency=70, maximum_frequency=1400),
        "bass": dict(onset_threshold=0.45, frame_threshold=0.3, minimum_note_length=90,
                     minimum_frequency=28, maximum_frequency=420),
        "poly": dict(onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=70),
    }[kind]
    path = _write_wav(mono)
    try:
        _, _, events = predict(path, basic_pitch_model(), melodia_trick=True, **cfg)
    finally:
        os.unlink(path)
    notes = [[float(s), float(e), int(p), float(a)] for s, e, p, a, *_ in events]
    notes.sort(key=lambda n: (n[0], n[2]))
    return notes


def monophonic(notes: list[list[float]], prefer: str = "top") -> list[list[float]]:
    """Reduce overlapping notes to one line: keep the highest (melody) or lowest (bass)."""
    groups: list[list[list[float]]] = []
    for n in sorted(notes, key=lambda n: n[0]):
        if groups and n[0] - groups[-1][0][0] < 0.05:
            groups[-1].append(n)
        else:
            groups.append([n])
    line: list[list[float]] = []
    for g in groups:
        pick = max(g, key=lambda n: n[2]) if prefer == "top" else min(g, key=lambda n: n[2])
        if line and line[-1][1] > pick[0]:
            # a weak, short note inside a long louder one is usually an artefact
            if pick[1] <= line[-1][1] and pick[3] < line[-1][3] * 0.6:
                continue
            line[-1][1] = pick[0]
        line.append(list(pick))
    merged: list[list[float]] = []
    for n in line:
        if n[1] - n[0] < 0.06:
            continue
        # Basic Pitch often splits one sung note into same-pitch fragments
        if merged and merged[-1][2] == n[2] and n[0] - merged[-1][1] < 0.07:
            merged[-1][1] = n[1]
            merged[-1][3] = max(merged[-1][3], n[3])
        else:
            merged.append(n)
    return merged


def split_hands(notes: list[list[float]], split: int = 60):
    right = [n for n in notes if n[2] >= split]
    left = [n for n in notes if n[2] < split]
    return right, left


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def tempo_and_beats(mono: np.ndarray, sr: int = SR):
    import librosa
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    tempo, beats = librosa.beat.beat_track(y=y, sr=22050, units="time")
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    while bpm and bpm < 60:
        bpm *= 2
    while bpm > 180:
        bpm /= 2
    return round(bpm, 1), [round(float(b), 3) for b in beats]


def guess_mode(mix: np.ndarray, notes: list[list[float]]) -> str:
    """melody, piano or song, from polyphony and percussive energy."""
    import librosa
    y = librosa.resample(mix[: SR * 60], orig_sr=SR, target_sr=22050)
    harm, perc = librosa.effects.hpss(y)
    perc_ratio = rms(perc) / (rms(harm) + 1e-9)
    if not notes:
        return "melody"
    dur = max(n[1] for n in notes) - min(n[0] for n in notes) + 1e-9
    polyphony = sum(n[1] - n[0] for n in notes) / dur
    if perc_ratio > 0.32 and polyphony > 1.4:
        return "song"
    if polyphony > 1.4:
        return "piano"
    return "melody"


# ---------------------------------------------------------------- main entry
def part(name, clef, inst, notes, group=None):
    return {"name": name, "clef": clef, "inst": inst, "group": group,
            "notes": [[round(a, 4), round(b, 4), p, round(v, 3)] for a, b, p, v in notes]}


def transcribe(path: str, mode: str = "auto", log=lambda s: None) -> dict:
    t_start = time.time()
    wav = load_audio(path)
    mix = wav.mean(0)
    duration = mix.size / SR
    with _lock:  # the models are not re-entrant; one job at a time
        log("detecting notes")
        if mode in ("auto", "piano", "melody"):
            mix_notes = detect_notes(mix, "melody" if mode == "melody" else "poly")
        if mode == "auto":
            mode = guess_mode(mix, mix_notes)
            if mode == "song" and not demucs_available():
                mode = "piano"
            if mode == "melody":
                mix_notes = monophonic(mix_notes)
        parts = []
        stems_used = []
        if mode == "melody":
            parts.append(part("Melody", "auto", "voice", monophonic(mix_notes)))
        elif mode == "piano":
            r, l = split_hands(mix_notes)
            parts += [part("Piano RH", "treble", "piano", r, "piano"),
                      part("Piano LH", "bass", "piano", l, "piano")]
        elif mode == "song":
            if not demucs_available():
                raise RuntimeError("Full-song mode needs Demucs and PyTorch installed on the server.")
            log("separating instruments")
            stems = separate(wav)
            loud = max(rms(s) for s in stems.values()) + 1e-9
            log("detecting notes per instrument")
            if rms(stems["vocals"]) > loud * 0.12:
                parts.append(part("Vocals", "auto", "voice",
                                  monophonic(detect_notes(stems["vocals"], "melody"))))
                stems_used.append("vocals")
            if rms(stems["other"]) > loud * 0.12:
                r, l = split_hands(detect_notes(stems["other"], "poly"))
                parts += [part("Keys/Guitar RH", "treble", "piano", r, "keys"),
                          part("Keys/Guitar LH", "bass", "piano", l, "keys")]
                stems_used.append("other")
            if rms(stems["bass"]) > loud * 0.12:
                parts.append(part("Bass", "bass", "bass",
                                  monophonic(detect_notes(stems["bass"], "bass"), "bottom")))
                stems_used.append("bass")
        else:
            raise ValueError(f"Unknown mode: {mode}")
        log("finding the beat")
        beat_src = mix
        bpm, beats = tempo_and_beats(beat_src)
    parts = [p for p in parts if p["notes"]]
    return {"mode": mode, "duration": round(duration, 2), "bpm": bpm, "beats": beats,
            "parts": parts, "stems": stems_used, "seconds": round(time.time() - t_start, 1)}
