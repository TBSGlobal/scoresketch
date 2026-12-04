# ScoreSketch

Turn a voice note, a piano recording or a whole song into sheet music you can edit and play back.

```
audio ─┬─ in the browser (default, free to host)
       │    ├─ melody (quick) ── YIN pitch tracking ─────────────────────────┐
       │    └─ melody / piano / song ── Basic Pitch (ONNX, onnxruntime-web) ─┤
       └─ optional Python server                                            ├→ quantize → engrave (VexFlow)
            ├─ melody / piano ── Basic Pitch                                │    → edit → play → MusicXML / MIDI
            └─ song ── Demucs stems → Basic Pitch per stem ─────────────────┘
```

| Mode | In the browser (static site) | With the server |
|---|---|---|
| A melody (quick) | YIN pitch tracking | same |
| A melody (AI) | Basic Pitch, top line | Basic Pitch, top line |
| Piano or guitar | Basic Pitch, split into a grand staff | same |
| A full song | Basic Pitch on the whole mix: top line → Melody, lowest line → Bass, the rest → Accompaniment | Demucs separates vocals, bass and other instruments first, then Basic Pitch per stem (much cleaner) |
| Not sure | Picks melody or piano by how many notes sound at once | Also detects songs by percussion |

Audio never leaves the device in the browser modes. Drums are not written down yet.

## Live site (Vercel)

`web/` is a static site with no build step: Basic Pitch runs in the browser through onnxruntime-web
(`web/ort/`, MIT) with Spotify's model (`web/models/nmp.onnx`, Apache-2.0). The Vercel project uses
`web` as its root directory, so every push to `main` redeploys it.

If the page is served by the Python server (same origin), or opened with `?api=https://your-server/`,
the AI modes use the server instead, which adds Demucs separation for full songs.

## Run it

```bash
# needs Python 3.10 or 3.11 and ffmpeg
./setup.sh --song         # leave out --song to skip Demucs and PyTorch (about 1–2 GB)
. .venv/bin/activate
uvicorn server.app:app --port 8000
# open http://localhost:8000
```

Or with Docker:

```bash
docker build -t scoresketch .
docker run -p 8000:8000 scoresketch
```

The server also serves the web app. If the web app is hosted somewhere else, point it at the API with
`?api=https://your-server/`. The API allows any origin by default; set `SCORESKETCH_CORS` to restrict it.

Without the server, serve `web/` with any static file server (`python -m http.server -d web`); every mode works, and full songs are read without separation.

### API

`POST /api/transcribe` takes a multipart form with `file` (any format ffmpeg can read) and `mode` (`auto`, `melody`, `piano` or `song`).

```json
{ "mode": "song", "bpm": 99.4, "beats": [0.46, 1.07, ...], "duration": 20.0, "seconds": 11.5,
  "stems": ["vocals", "other", "bass"],
  "parts": [ { "name": "Vocals", "clef": "auto", "inst": "voice", "group": null,
               "notes": [[t0, t1, midi, velocity], ...] }, ... ] }
```

`GET /api/health` reports which modes are installed.

Environment variables:
- `SCORESKETCH_MAX_SECONDS` (default 300): how much of each file is read.
- `SCORESKETCH_MAX_MB` (default 60): largest upload accepted.
- `SCORESKETCH_DEMUCS_MODEL` (default `htdemucs`; `htdemucs_ft` is better but about 4× slower).

### Speed (4 CPU cores, no GPU)

- Piano clip, 14 seconds: about 1–3 s.
- Full song, 20 seconds: about 11 s. Demucs takes most of that, roughly half real time.

A GPU makes song mode about 10× faster. This version runs Demucs on the CPU (`device="cpu"`), so using a GPU needs a small change in `server/pipeline.py`.

## The editor

- Click a note to select it. ←/→ moves between notes; Alt+↑/↓ moves to the staff above or below.
- ↑/↓ moves the note a semitone (add Ctrl for an octave). 3–7 sets 16th, 8th, quarter, half or whole. `.` adds a dot, `0` makes a rest, `I` inserts a note, Shift+Del removes it.
- A–G sets the pitch by letter. Shift+A–G adds that note to the chord.
- Changing tempo, grid (8th or 16th), time signature, key or clef re-reads the score. Undo and redo cover up to 200 steps.
- Playback has a cursor and a sound per part, and you can mute parts. Optional extras: a chord backing, a click track, or your original recording mixed in.
- Export: a .zip containing MusicXML (all parts, chords, chord symbols) and a multi-channel MIDI file, plus an SVG of the sheet.

## How the server pipeline works

1. ffmpeg decodes the upload to 44.1 kHz stereo (`pipeline.load_audio`).
2. In song mode, Demucs `htdemucs` splits it into drums, bass, other and vocals. Stems quieter than 12% of the loudest stem are skipped.
3. Basic Pitch runs on each signal with settings for that kind of part (frequency range, note length).
4. Clean-up per part: vocals keep only the top note at any moment and bass only the bottom; fragments of the same note are merged; piano and "other" are split into hands at middle C.
5. librosa estimates the tempo and beat positions. The browser uses them to fit notes to the grid, splits notes into measures with ties, works out the key and chords, and draws the score.

## Tests

```bash
python -m pytest -q tests
```

## Limits and next steps

- Tempo is held fixed for the whole piece. Using librosa's beat times to follow a changing tempo is the next step.
- Hands are split at a fixed pitch (middle C). Voice-leading would split them better.
- Notes inside a part are grouped into chords, so independent voices on one staff are merged.
- Drum notation is not written yet; the drum stem is already available.
- Possible upgrades: MT3 for better multi-instrument transcription, and SoundFont samples for more realistic playback.
- The server processes one file at a time. For many users, put a job queue in front of it (for example RQ or Celery).
