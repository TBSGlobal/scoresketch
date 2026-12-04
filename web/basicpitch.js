/* Basic Pitch (Spotify, Apache-2.0) running in the browser with onnxruntime-web.
   A JavaScript port of basic_pitch/inference.py (windowing, unwrapping) and
   basic_pitch/note_creation.py (output_to_notes_polyphonic, model_frames_to_time).
   Exposes window.BasicPitch = { load, toMono22k, infer, toNotes, monophonic, splitHands, transcribe }. */
(function () {
  const SR = 22050, HOP = 256, NS = SR * 2 - HOP, NF = Math.floor(SR / HOP) * 2, FPS = Math.floor(SR / HOP);
  const OLAP = 30, OLAPLEN = OLAP * HOP, WHOP = NS - OLAPLEN, F = 88, MIDI0 = 21;
  let session = null, loading = null;

  function addScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = src; s.onload = res; s.onerror = () => rej(new Error('Could not load the AI engine'));
      document.head.append(s);
    });
  }

  async function load(base) {
    if (session) return session;
    if (!loading) loading = (async () => {
      const root = new URL(base || './', location.href);
      if (!window.ort) await addScript(new URL('ort/ort.wasm.min.js', root).href);
      ort.env.wasm.wasmPaths = new URL('ort/', root).href;
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(new URL('models/nmp.onnx', root).href, { executionProviders: ['wasm'] });
      return session;
    })().catch(e => { loading = null; throw e; });
    return loading;
  }

  /* AudioBuffer -> mono Float32Array at 22050 Hz using the browser's resampler */
  async function toMono22k(buf, maxSeconds) {
    const dur = Math.min(buf.duration, maxSeconds || 600);
    const len = Math.ceil(dur * SR);
    const Ctx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const oc = new Ctx(1, len, SR), src = oc.createBufferSource();
    src.buffer = buf; src.connect(oc.destination); src.start();
    const out = await oc.startRendering();
    return out.getChannelData(0).slice(0, len);
  }

  /* run the network over overlapping 2 s windows; returns note/onset matrices (n x 88) */
  async function infer(audio, onProgress) {
    const s = await load();
    const orig = audio.length, padded = new Float32Array(OLAPLEN / 2 + orig);
    padded.set(audio, OLAPLEN / 2);
    const nW = Math.ceil(padded.length / WHOP), cut = OLAP / 2, keep = NF - 2 * cut;
    const note = new Float32Array(nW * keep * F), onset = new Float32Array(nW * keep * F);
    for (let w = 0; w < nW; w++) {
      const x = new Float32Array(NS);
      x.set(padded.subarray(w * WHOP, Math.min(padded.length, w * WHOP + NS)));
      const out = await s.run({ 'serving_default_input_2:0': new ort.Tensor('float32', x, [1, NS, 1]) });
      note.set(out['StatefulPartitionedCall:1'].data.subarray(cut * F, (NF - cut) * F), w * keep * F);
      onset.set(out['StatefulPartitionedCall:2'].data.subarray(cut * F, (NF - cut) * F), w * keep * F);
      if (onProgress) onProgress((w + 1) / nW);
      if (w % 4 === 3) await new Promise(r => setTimeout(r));
    }
    const n = Math.min(nW * keep, Math.floor(orig * (FPS / SR)));
    return { note: note.subarray(0, n * F), onset: onset.subarray(0, n * F), n };
  }

  const hz2midi = h => 12 * Math.log2(h / 440) + 69;
  const frameTime = i => i * HOP / SR - ((HOP / SR) * (NF - NS / HOP) + 0.0018) * Math.floor(i / NF);

  /* output_to_notes_polyphonic -> [[t0, t1, midi, amplitude], ...] */
  function toNotes(o, opt) {
    opt = Object.assign({ onset: 0.5, frame: 0.3, minMs: 127.7, minHz: null, maxHz: null, melodia: true, energyTol: 11 }, opt || {});
    const n = o.n, frames = Float32Array.from(o.note), on = Float32Array.from(o.onset);
    const minLen = Math.round(opt.minMs / 1000 * (SR / HOP)), tol = opt.energyTol, th = opt.frame;
    if (n < 3) return [];
    if (opt.maxHz) { const k = Math.round(hz2midi(opt.maxHz) - MIDI0); for (let t = 0; t < n; t++) for (let f = Math.max(0, k); f < F; f++) { on[t * F + f] = 0; frames[t * F + f] = 0; } }
    if (opt.minHz) { const k = Math.round(hz2midi(opt.minHz) - MIDI0); for (let t = 0; t < n; t++) for (let f = 0; f < Math.min(F, k); f++) { on[t * F + f] = 0; frames[t * F + f] = 0; } }
    // infer extra onsets from sudden rises in frame activation
    let mo = 0, mfd = 0; const fd = new Float32Array(n * F);
    for (let i = 0; i < on.length; i++) if (on[i] > mo) mo = on[i];
    for (let t = 2; t < n; t++) for (let f = 0; f < F; f++) {
      const v = frames[t * F + f], d = Math.min(v - frames[(t - 1) * F + f], v - frames[(t - 2) * F + f]);
      if (d > 0) { fd[t * F + f] = d; if (d > mfd) mfd = d; }
    }
    if (mfd > 0) for (let i = 0; i < on.length; i++) { const v = mo * fd[i] / mfd; if (v > on[i]) on[i] = v; }
    const rem = Float32Array.from(frames), notes = [];
    const mean = (a, b, f) => { let s = 0; for (let t = a; t < b; t++) s += frames[t * F + f]; return b > a ? s / (b - a) : 0; };
    const clear3 = (t, f) => { rem[t * F + f] = 0; if (f < F - 1) rem[t * F + f + 1] = 0; if (f > 0) rem[t * F + f - 1] = 0; };
    // onset peaks, walked backwards in time (as the Python reference does)
    for (let t = n - 2; t >= 1; t--) for (let f = F - 1; f >= 0; f--) {
      const v = on[t * F + f];
      if (v < opt.onset || !(v > on[(t - 1) * F + f] && v > on[(t + 1) * F + f])) continue;
      if (t >= n - 1) continue;
      let i = t + 1, k = 0;
      while (i < n - 1 && k < tol) { if (rem[i * F + f] < th) k++; else k = 0; i++; }
      i -= k;
      if (i - t <= minLen) continue;
      for (let j = t; j < i; j++) clear3(j, f);
      notes.push([t, i, f + MIDI0, mean(t, i, f)]);
    }
    if (opt.melodia) {
      for (;;) {
        let best = -1, bv = th;
        for (let i = 0; i < rem.length; i++) if (rem[i] > bv) { bv = rem[i]; best = i; }
        if (best < 0) break;
        const im = Math.floor(best / F), f = best % F;
        rem[best] = 0;
        let i = im + 1, k = 0;
        while (i < n - 1 && k < tol) { if (rem[i * F + f] < th) k++; else k = 0; clear3(i, f); i++; }
        const iEnd = i - 1 - k;
        i = im - 1; k = 0;
        while (i > 0 && k < tol) { if (rem[i * F + f] < th) k++; else k = 0; clear3(i, f); i--; }
        const iStart = i + 1 + k;
        if (iEnd - iStart <= minLen) continue;
        notes.push([iStart, iEnd, f + MIDI0, mean(iStart, iEnd, f)]);
      }
    }
    return notes.map(([a, b, p, amp]) => [frameTime(a), frameTime(b), p, amp]).sort((x, y) => x[0] - y[0] || x[2] - y[2]);
  }

  /* one line from overlapping notes: highest (melody) or lowest (bass) */
  function monophonic(notes, prefer) {
    const groups = [];
    notes.slice().sort((a, b) => a[0] - b[0]).forEach(n => {
      const g = groups[groups.length - 1];
      if (g && n[0] - g[0][0] < 0.05) g.push(n); else groups.push([n]);
    });
    const line = [];
    groups.forEach(g => {
      const pick = g.reduce((a, b) => (prefer === 'bottom' ? b[2] < a[2] : b[2] > a[2]) ? b : a);
      const last = line[line.length - 1];
      if (last && last[1] > pick[0]) {
        if (pick[1] <= last[1] && pick[3] < last[3] * 0.6) return;
        last[1] = pick[0];
      }
      line.push(pick.slice());
    });
    const out = [];
    line.forEach(n => {
      if (n[1] - n[0] < 0.06) return;
      const l = out[out.length - 1];
      if (l && l[2] === n[2] && n[0] - l[1] < 0.07) { l[1] = n[1]; l[3] = Math.max(l[3], n[3]); } else out.push(n);
    });
    return out;
  }
  const splitHands = (notes, split) => [notes.filter(n => n[2] >= (split || 60)), notes.filter(n => n[2] < (split || 60))];
  const same = (a, b) => a[2] === b[2] && Math.abs(a[0] - b[0]) < 0.04;

  /* full pipeline for one mode; returns parts like the Python server does */
  async function transcribe(buf, mode, onProgress) {
    const audio = await toMono22k(buf, 600), o = await infer(audio, onProgress);
    let notes;
    if (mode === 'auto') {
      notes = toNotes(o, { minMs: 70 });
      const span = notes.length ? Math.max(...notes.map(n => n[1])) - Math.min(...notes.map(n => n[0])) : 1;
      const poly = notes.reduce((a, n) => a + n[1] - n[0], 0) / Math.max(span, 1e-6);
      mode = poly > 1.4 ? 'piano' : 'melody';
    }
    if (mode === 'melody') {
      notes = toNotes(o, { minMs: 90, minHz: 70, maxHz: 1400 });
      return { mode, parts: [{ name: 'Melody', clef: 'auto', inst: 'voice', notes: monophonic(notes, 'top') }] };
    }
    notes = notes && notes.length ? notes : toNotes(o, { minMs: 70 });
    if (mode === 'piano') {
      const [r, l] = splitHands(notes);
      return { mode, parts: [{ name: 'Piano RH', clef: 'treble', inst: 'piano', group: 'piano', notes: r }, { name: 'Piano LH', clef: 'bass', inst: 'piano', group: 'piano', notes: l }] };
    }
    // song without stem separation: top line = melody, bottom line = bass, the rest = accompaniment
    const mel = monophonic(notes.filter(n => n[2] >= 57), 'top');
    let rest = notes.filter(n => !mel.some(m => same(m, n)));
    const bass = monophonic(rest.filter(n => n[2] < 50), 'bottom');
    rest = rest.filter(n => !bass.some(m => same(m, n)));
    const [r, l] = splitHands(rest);
    return { mode: 'song', parts: [
      { name: 'Melody', clef: 'treble', inst: 'voice', notes: mel },
      { name: 'Accompaniment RH', clef: 'treble', inst: 'piano', group: 'acc', notes: r },
      { name: 'Accompaniment LH', clef: 'bass', inst: 'piano', group: 'acc', notes: l },
      { name: 'Bass', clef: 'bass', inst: 'bass', notes: bass }].filter(p => p.notes.length) };
  }

  window.BasicPitch = { load, toMono22k, infer, toNotes, monophonic, splitHands, transcribe };
})();
